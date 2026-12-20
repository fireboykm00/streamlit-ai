"""Shared CPU model, image pipeline and artifact checks."""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps, ImageDraw
import torch
from torchvision import models, transforms

ROOT = Path(__file__).resolve().parent
CHECKPOINT = ROOT / "models/retina.pt"
REPORT = ROOT / "reports/metrics.json"
LABELS = ["cataract", "diabetic_retinopathy", "glaucoma", "normal"]
NAMES = [label.replace("_", " ").title() for label in LABELS]
LIMIT = 10 * 1024**2
MEAN, STD = [.485, .456, .406], [.229, .224, .225]
SPEC = dict(model="mobilenet_v2", labels=LABELS, thresholds=[.5]*4,
            preprocessing=dict(size=[224, 224], mode="RGB", resize="bilinear",
                               mean=MEAN, std=STD),
            definitions=dict(exact_match="All four decisions match the image labels",
                             precision="TP/(TP+FP)", recall="TP/(TP+FN)",
                             f1="2TP/(2TP+FP+FN)", support="TP+FN",
                             matrix="Rows true, columns predicted, negative first",
                             decision="Suppress Normal if any disease reaches threshold"))
normalize = transforms.Compose([transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
torch.set_num_threads(min(4, torch.get_num_threads()))


def pattern():
    image = Image.new("RGB", (480, 320), "#e6f4f1")
    draw = ImageDraw.Draw(image)
    for x in range(0, 480, 20):
        for y in range(0, 320, 20):
            if (x+y) % 40:
                draw.rectangle((x, y, x+19, y+19), fill="#cee6e3")
    for r, color in zip(range(132, 0, -24),
                        ["#163944", "#f9fbfa", "#087f79", "#fff", "#eda85f", "#14383e"]):
        draw.ellipse((240-r, 160-r, 240+r, 160+r), fill=color)
    return image


def decode(raw):
    if len(raw) > LIMIT:
        raise ValueError("Choose an image of 10 MiB or less.")
    try:
        with Image.open(BytesIO(raw), formats=["JPEG", "PNG"]) as source:
            if source.width * source.height > 20000000 or getattr(source, 'is_animated', False):
                raise ValueError()
            image = ImageOps.exif_transpose(source).convert("RGB")
            image.info.clear()
            return image
    except Exception as exc:
        raise ValueError("Choose a readable, still JPEG or PNG up to 20 megapixels.") from exc


def resized(image):
    return image.convert("RGB").resize((224, 224), Image.Resampling.BILINEAR)


def preprocess(image):
    return normalize(resized(image))


def network(weights=None):
    net = models.mobilenet_v2(weights=weights)
    net.requires_grad_(False)
    net.classifier[1] = torch.nn.Linear(net.last_channel, 4)
    return net.eval()


def decisions(scores):
    selected = np.asarray(scores) >= SPEC["thresholds"]
    selected[..., 3] &= ~selected[..., :3].any(axis=-1)
    return selected


def selection(scores):
    return ", ".join(n for n, yes in zip(NAMES, decisions(scores)) if yes) or "Inconclusive"


@torch.inference_mode()
def predict(net, image):
    logits = net(preprocess(image)[None])[0]
    if not torch.isfinite(logits).all():
        raise ValueError("Invalid model output. Check the checkpoint.")
    return logits.sigmoid().numpy()


@torch.enable_grad()
def gradcam(net, image, target):
    # A fresh leaf makes this work with a frozen backbone, without hooks.
    features = net.features(preprocess(image)[None]).detach().requires_grad_()
    logit = net.classifier(features.mean((2, 3)))[0, target]
    gradient, = torch.autograd.grad(logit, features)
    cam = (features * gradient.mean((2, 3), keepdim=True)).sum(1).relu()[0]
    if not torch.isfinite(cam).all() or cam.max() == cam.min():
        return None
    cam = (cam - cam.min()) / (cam.max() - cam.min())
    return torch.nn.functional.interpolate(cam[None, None], size=(224, 224),
                                          mode="bilinear", align_corners=False)[0, 0].detach().numpy()


def overlay(image, cam):
    from matplotlib import colormaps
    heat = colormaps["inferno"](cam)[..., :3] * 255
    alpha = .65 * cam[..., None]
    return (np.asarray(resized(image)) * (1-alpha) + heat * alpha).astype("uint8")


def digest(raw):
    return sha256(raw).hexdigest()


def check(ok):
    if not ok:
        raise ValueError("Incompatible file or incomplete metadata.")


def load_model(raw):
    obj = torch.load(BytesIO(raw), map_location="cpu", weights_only=True)
    meta, state = obj["metadata"], obj["state_dict"]
    check(all(meta[k] == v for k, v in SPEC.items()))
    for key in ("run_id", "dataset"):
        check(isinstance(meta[key], str) and meta[key].strip())
    for key in ("train", "validation", "test"):
        count = meta["splits"][key]
        check(type(count) is int and count > 0)
    net = network()
    expected = net.state_dict()
    check(expected.keys() == state.keys())
    for k, t in state.items():
        check(t.shape == expected[k].shape and t.dtype == expected[k].dtype
              and torch.isfinite(t).all().item())
    net.load_state_dict(state, strict=True)
    return net.eval(), meta


def label_stats(matrix):
    (tn, fp), (fn, tp) = matrix

    def ratio(n, d):
        return n/d if d else None

    return dict(matrix=matrix, precision=ratio(tp, tp+fp), recall=ratio(tp, tp+fn),
                f1=ratio(2*tp, 2*tp+fp+fn), support=tp+fn)


def metrics(truth, scores):
    actual, predicted = np.asarray(truth, dtype=int), decisions(scores)
    rows = {}
    for name, y, p in zip(LABELS, actual.T, predicted.T):
        matrix = np.bincount(2*y+p, minlength=4).reshape(2, 2).tolist()
        rows[name] = label_stats(matrix)
    return dict(exact_match=float((actual == predicted).all(axis=1).mean()), labels=rows)


def read_report(path, meta, identity):
    try:
        report = json.loads(path.read_text(encoding="utf8"))
        if not meta:
            return None, "Load a compatible model to verify this report."
        if report["metadata"] != meta or report["sha256"] != identity:
            return None, "Report does not match the current model."
        n = meta["splits"]["test"]
        exact = report["exact_match"]
        check(type(exact) in (int, float) and 0 <= exact <= 1)
        misses = round((1-exact)*n)
        check(abs(misses-(1-exact)*n) < 1e-6)
        errors = []
        for label in LABELS:
            row = report["labels"][label]
            m = row["matrix"]
            check(len(m) == 2 and all(len(r) == 2 for r in m))
            check(all(type(x) is int and x >= 0 for r in m for x in r))
            check(sum(map(sum, m)) == n and row == label_stats(m))
            errors.append(m[0][1]+m[1][0])
        check(max(errors) <= misses <= sum(errors))
        return report, "Matching report"
    except FileNotFoundError:
        return None, "Missing reports/metrics.json"
    except Exception:
        return None, "Invalid test report. Regenerate both files."
