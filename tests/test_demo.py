"""Offline only. Test artifacts live in temporary directories."""
from io import BytesIO
from pathlib import Path
import socket
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
from streamlit.testing.v1 import AppTest
import torch

import model as m
import train


class Demo(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.weights = self.root / "models/retina.pt"
        self.report = self.root / "reports/metrics.json"
        for mod in (train, m):
            self.enterContext(patch.multiple(mod, ROOT=self.root, CHECKPOINT=self.weights,
                                             REPORT=self.report))
        self.connect = self.enterContext(patch.object(socket.socket, "connect",
                                                      side_effect=AssertionError("Offline")))
        torch.manual_seed(5)
        self.photo = Image.fromarray(np.random.default_rng(0).integers(
            0, 256, (170, 310, 3), dtype=np.uint8))

    def tearDown(self):
        self.connect.assert_not_called()

    def app(self):
        app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"),
                                default_timeout=30).run()
        self.assertFalse(app.exception)
        return app

    def test_views_preview_reset(self):
        a = self.app()
        for view in a.radio[0].options:
            a.radio[0].set_value(view).run()
            self.assertFalse(a.exception)
            self.assertEqual(a.title[0].value, view)
            self.assertIn("Academic demonstration only. Not for clinical diagnosis.",
                          [c.value for c in a.caption])
        a.radio[0].set_value("Retinal Analysis").run()
        a.button[0].click().run()
        self.assertTrue(a.button[1].disabled)
        self.assertEqual(len(a.get("imgs")), 1)
        a.button[2].click().run()
        self.assertFalse(a.get("imgs"))
        self.assertNotIn("photo", a.session_state)

    def test_decode(self):
        for fmt in ["PNG", "JPEG"]:
            buf = BytesIO()
            exif = Image.Exif()
            exif[274] = 6
            self.photo.convert("L").save(buf, fmt, exif=exif)
            image = m.decode(buf.getvalue())
            self.assertEqual(image.size, (170, 310))
            self.assertEqual(image.mode, "RGB")
        buf = BytesIO()
        self.photo.save(buf, "GIF")
        for raw in [buf.getvalue(), b"bad", b"x"*(m.LIMIT+1)]:
            with self.assertRaises(ValueError):
                m.decode(raw)

    def test_decisions(self):
        self.assertEqual(m.selection([.5, .1, .8, .9]), "Cataract, Glaucoma")
        self.assertEqual(m.selection([0, 0, .49, .5]), "Normal")
        self.assertEqual(m.selection([.49]*4), "Inconclusive")

    def test_forward_and_cam(self):
        x = m.preprocess(Image.new("RGB", (17, 23), "white"))
        self.assertEqual(tuple(x.shape), (3, 224, 224))
        np.testing.assert_allclose(x[:, 0, 0], (1-np.array(m.MEAN))/m.STD, rtol=1e-6)
        net = m.network()
        self.assertEqual(m.predict(net, self.photo).shape, (4,))
        with torch.no_grad():
            net.classifier[1].weight[0].fill_(1)
            net.classifier[1].weight[1].zero_()
        cam = m.gradcam(net, self.photo, 0)
        self.assertEqual(cam.shape, (224, 224))
        self.assertTrue(np.isfinite(cam).all())
        self.assertEqual(m.overlay(self.photo, cam).shape, (224, 224, 3))
        self.assertIsNone(m.gradcam(net, self.photo, 1))
        self.assertTrue(all(p.grad is None for p in net.parameters()))

    def test_metrics(self):
        result = m.metrics([[1,0,0,0], [0,0,0,1], [1,0,0,0]],
                           [[.9,0,0,.8], [.6,0,0,.8], [.1,0,0,0]])
        self.assertAlmostEqual(result["exact_match"], 1/3)
        self.assertEqual(result["labels"]["cataract"],
                         dict(matrix=[[0,1],[1,1]], precision=.5, recall=.5, f1=.5, support=2))
        self.assertIsNone(result["labels"]["glaucoma"]["f1"])

    def test_split(self):
        rows = [(i, str(i//2), [i%2]*3+[1-i%2]) for i in range(40)]
        parts = train.split(rows)
        self.assertEqual(parts, train.split(rows))
        self.assertEqual([len(p) for p in parts.values()], [28, 6, 6])
        self.assertEqual(sum(len({r[1] for r in p}) for p in parts.values()), 20)
        with self.assertRaises(ValueError):
            train.split(rows[:4])
        with self.assertRaises(ValueError):
            train.split(rows[::2])

    def test_csv_errors(self):
        self.photo.save(self.root / "x.png")
        (self.root / "bad.jpg").write_bytes(b"bad")
        header = "image,patient_id," + ",".join(m.LABELS) + "\n"
        valid = "x.png,A,0,0,0,1\n"
        for row in ["x.png,A,0,1,0,1", "x.png,A,0,0,0,0", "x.png,A,0,,0,1",
                    "bad.jpg,A,1,0,0,0", "missing.jpg,A,1,0,0,0", valid*2]:
            (self.root / "labels.csv").write_text(header+row)
            with self.assertRaisesRegex(ValueError, "CSV row"):
                train.read_data(self.root)

    def test_invalid_files(self):
        self.weights.parent.mkdir()
        self.weights.write_bytes(b"bad")
        a = self.app()
        self.assertTrue(any("Invalid models" in t.value for t in a.markdown))
        self.assertIsNone(m.read_report(self.report, None, None)[0])
        self.report.parent.mkdir()
        self.report.write_text("bad")
        self.assertIsNone(m.read_report(self.report, None, None)[0])
        meta = dict(m.SPEC, run_id="test", dataset="test", splits=dict(train=8, validation=1, test=1))
        for change in [dict(labels=[]), dict(model="other"), dict(preprocessing={}), {}]:
            buf = BytesIO()
            torch.save(dict(metadata=dict(meta, **change), state_dict={}), buf)
            with self.assertRaises(ValueError):
                m.load_model(buf.getvalue())

    def test_isolated_training_and_ui(self):
        data = self.root / "data"
        data.mkdir()
        with (data / "labels.csv").open("w") as csv:
            print("image,patient_id," + ",".join(m.LABELS), file=csv)
            for i in range(12):
                Image.new("RGB", (50, 50), (i*20, 40, 60)).save(data / f"{i}.png")
                print(f"{i}.png,P{i}," + ",".join(str(int(j == i%4)) for j in range(4)), file=csv)
        with patch.object(train, "network", side_effect=lambda weights: m.network()):
            train.run(1, "Temporary test")
        raw = self.weights.read_bytes()
        _, meta = m.load_model(raw)
        self.assertIsNone(m.read_report(self.report, meta, "other")[0])
        self.assertIsNone(m.read_report(self.report, dict(meta, run_id="older"), m.digest(raw))[0])
        a = self.app()
        a.radio[0].set_value("Model Evaluation").run()
        self.assertEqual(len(a.table), 2)
        a.selectbox[0].set_value("Normal").run()
        self.assertFalse(a.exception)
        self.report.unlink()
        a.radio[0].set_value("Retinal Analysis").run()
        a.button[0].click().run()
        self.assertTrue(a.button[1].disabled)
        a.session_state["photo"] = self.photo
        a.session_state["pattern"] = False
        a.run()
        a.button[1].click().run()
        self.assertEqual(len(a.get("progress")), 4)
        a.radio[0].set_value("Explainable AI").run()
        a.selectbox[0].set_value("Glaucoma").run()
        self.assertFalse(a.exception)
        self.weights.unlink()
        a.run()
        self.assertNotIn("scores", a.session_state)
        self.assertFalse(a.get("imgs"))
