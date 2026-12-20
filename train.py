"""Transfer learning for the CLI and the local training worker."""
import argparse
from pathlib import Path
import csv
from copy import deepcopy
import json
import random
from uuid import uuid4

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

from model import (ROOT, LABELS, SPEC, CHECKPOINT, REPORT, decode, digest,
                   network, preprocess, metrics, load_model, read_report)

SEED = 42


def read_data(folder):
    rows, seen = [], {}
    with (folder / "labels.csv").open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        header = ["image", "patient_id", *LABELS]
        if reader.fieldnames != header:
            raise ValueError("Expected CSV header: " + ",".join(header))
        for row in reader:
            line = reader.line_num
            try:
                if None in row or any(not (v or "").strip() for v in row.values()):
                    raise ValueError("Fill every column and remove extra fields.")
                bits = [row[k].strip() for k in LABELS]
                if not set(bits) <= {"0", "1"}:
                    raise ValueError("Verify every label as 0 or 1.")
                y = list(map(int, bits))
                if not any(y) or (y[-1] and any(y[:-1])):
                    raise ValueError("Verify disease labels or Normal exclusively. All-zero rows are invalid.")
                path = folder / row["image"].strip()
                if Path(row["image"].strip()).is_absolute() or not path.resolve().is_relative_to(folder.resolve()):
                    raise ValueError("Use a relative path inside data/.")
                image = decode(path.read_bytes())
                key = (image.size, digest(image.tobytes()))
                if key in seen:
                    raise ValueError(f"Duplicate image of row {seen[key]}.")
                seen[key] = line
                rows.append((path, row["patient_id"].strip(), y))
            except (OSError, ValueError) as error:
                raise ValueError(f"CSV row {line}: {error}") from error
    return rows


def split(rows):
    ids = sorted({row[1] for row in rows})
    if len(ids) < 7:
        raise ValueError("Supply at least 7 different patients for three disjoint splits.")
    rng = random.Random(SEED)
    k = round(len(ids)*.15)
    for _ in range(100):
        rng.shuffle(ids)
        groups = [set(ids[2*k:]), set(ids[:k]), set(ids[k:2*k])]
        parts = [[row for row in rows if row[1] in group] for group in groups]
        y = np.array([r[2] for r in parts[0]])
        if y.any(0).all() and not y.all(0).any():
            return dict(zip(("train", "validation", "test"), parts))
    raise ValueError("Need positive and negative training examples for every label. Add more patients.")


class Photos(Dataset):
    def __init__(self, rows, training):
        self.rows = rows
        self.augment = transforms.RandomHorizontalFlip() if training else None

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        path, _, labels = self.rows[i]
        image = decode(path.read_bytes())
        return preprocess(self.augment(image) if self.augment else image), torch.tensor(labels).float()


def publish(temp, output):
    """Commit the checkpoint last and restore the old report if the rename fails."""
    previous = REPORT.read_bytes() if REPORT.exists() else None
    output.replace(REPORT)
    try:
        temp.replace(CHECKPOINT)
    except OSError:
        if previous is None:
            REPORT.unlink()
        else:
            output.write_bytes(previous)
            output.replace(REPORT)
        raise


def run(epochs, dataset, progress=None):
    if epochs < 1 or not dataset.strip():
        raise ValueError("Use a positive epoch count and a dataset name.")
    torch.manual_seed(SEED)
    parts = split(read_data(ROOT / "data"))
    counts = {k: len(v) for k, v in parts.items()}
    print("Images:", counts, "Patients:", {k: len({r[1] for r in v}) for k, v in parts.items()})
    loaders = {k: DataLoader(Photos(v, k == "train"), batch_size=16, shuffle=k == "train")
               for k, v in parts.items()}
    net = network(models.MobileNet_V2_Weights.DEFAULT)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(net.classifier.parameters(), lr=.001)
    best = float("inf")
    best_state = None
    for epoch in range(epochs):
        net.classifier.train()  # Backbone batch normalization stays frozen.
        for x, y in loaders["train"]:
            optimizer.zero_grad()
            loss = loss_fn(net(x), y)
            loss.backward()
            optimizer.step()
        net.eval()
        with torch.no_grad():
            val = sum(loss_fn(net(x), y).item()*len(y) for x, y in loaders["validation"])
        val /= counts["validation"]
        if progress:
            progress(epoch + 1, epochs, val)
        print(f"Epoch {epoch+1}: validation loss {val:.5f}")
        if val < best:
            best, best_state = val, deepcopy(net.state_dict())
    if best_state is None:
        raise ValueError("Validation loss was not finite.")
    meta = dict(SPEC, dataset=dataset.strip(), splits=counts, run_id=uuid4().hex)
    CHECKPOINT.parent.mkdir(exist_ok=True)
    REPORT.parent.mkdir(exist_ok=True)
    temp = CHECKPOINT.with_suffix(".tmp")
    torch.save(dict(metadata=meta, state_dict=best_state), temp)
    raw = temp.read_bytes()
    model, meta = load_model(raw)
    truth, scores = [], []
    with torch.inference_mode():
        for x, y in loaders["test"]:
            truth.extend(y.tolist())
            scores.extend(model(x).sigmoid().tolist())
    report = dict(metrics(truth, scores), metadata=meta, sha256=digest(raw))
    output = REPORT.with_suffix(".tmp")
    output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")
    result, message = read_report(output, meta, digest(raw))
    if not result:
        raise ValueError(message)
    publish(temp, output)
    print("Saved models/retina.pt and reports/metrics.json for run", meta["run_id"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--dataset", default="Local retinal dataset")
    args = parser.parse_args()
    try:
        run(args.epochs, args.dataset)
    except (ValueError, OSError, RuntimeError) as error:
        raise SystemExit(f"Training stopped: {error}") from error
