"""Draw a synthetic fundus dataset for software demonstrations only.

No photograph or patient data is used: every image is a procedural drawing.
Training on it exercises the whole pipeline, but the resulting scores and
heatmaps are not medically meaningful. Swap in real, de-identified data with
verified labels before drawing any conclusions.

Usage:
    uv run python samples/make_demo_data.py [--force]

Writes data/images/*.jpg and data/labels.csv. Refuses to overwrite an existing
labels.csv or non-empty images folder unless --force is passed.
"""
import argparse
import csv
import math
import random
import shutil
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
LABELS = ["cataract", "diabetic_retinopathy", "glaucoma", "normal"]
SIZE = 512

SINGLE = {
    "normal": [0, 0, 0, 1],
    "cataract": [1, 0, 0, 0],
    "diabetic_retinopathy": [0, 1, 0, 0],
    "glaucoma": [0, 0, 1, 0],
}
COMBO = {
    "cataract+diabetic_retinopathy": [1, 1, 0, 0],
    "cataract+glaucoma": [1, 0, 1, 0],
    "diabetic_retinopathy+glaucoma": [0, 1, 1, 0],
}


def smooth_noise(rng, scale, resample=Image.Resampling.BICUBIC):
    small = rng.normal(0.0, 1.0, (scale, scale)).astype(np.float32)
    return np.asarray(Image.fromarray(small).resize((SIZE, SIZE), resample))


def base(rng):
    yy, xx = np.mgrid[0:SIZE, 0:SIZE].astype(np.float32)
    cx = SIZE / 2 + rng.uniform(-12, 12)
    cy = SIZE / 2 + rng.uniform(-12, 12)
    radius = SIZE * 0.47 + rng.uniform(-6, 6)
    d = np.hypot(xx - cx, yy - cy) / radius
    warm = rng.uniform(-1, 1)
    inner = np.array([190 + 12 * warm, 94 + 7 * warm, 52 + 5 * warm], np.float32)
    outer = np.array([94, 31, 23], np.float32)
    t = np.clip(d, 0, 1)[..., None] ** 1.35
    arr = inner * (1 - t) + outer * t
    arr *= (1 + 0.075 * smooth_noise(rng, 22)[..., None]
               + 0.035 * smooth_noise(rng, 90, Image.Resampling.BILINEAR)[..., None])
    mask = np.clip((1.0 - d) * 42, 0, 1) ** 1.15
    arr *= mask[..., None]
    arr *= (1 - 0.20 * np.clip(d, 0, 1) ** 3)[..., None]
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).convert("RGBA")
    return img, mask, (cx, cy, radius)


def vessels(rng, origin):
    layer = Image.new("RGBA", (SIZE, SIZE), (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    stack = []
    trunks = rng.randint(8, 12)
    for i in range(trunks):
        angle = 2 * math.pi * i / trunks + rng.uniform(-0.18, 0.18)
        stack.append([origin[0], origin[1], angle, rng.uniform(0.30, 0.42) * SIZE,
                      rng.uniform(4.5, 7.5)])
    steps = 0
    while stack and steps < 3000:
        x, y, angle, length, width = stack.pop()
        while length > 4 and steps < 3000:
            angle += rng.uniform(-0.24, 0.24)
            nx = x + math.cos(angle) * 5
            ny = y + math.sin(angle) * 5
            if not (0 <= nx < SIZE and 0 <= ny < SIZE):
                break
            draw.line((x, y, nx, ny), fill=(88, 22, 21, 170), width=max(1, round(width)))
            x, y = nx, ny
            length -= 5
            steps += 1
            width *= 0.992
            if rng.random() < 0.05 and length > 30:
                stack.append([x, y, angle + rng.choice([-1, 1]) * rng.uniform(0.5, 1.0),
                              length * 0.55, width * 0.62])
    return layer


def macula(rng, disc_x, disc_y):
    mx = SIZE * (0.47 if disc_x < SIZE / 2 else 0.53)
    my = disc_y + SIZE * 0.045
    r = SIZE * 0.082 * rng.uniform(0.9, 1.1)
    layer = Image.new("RGBA", (SIZE, SIZE), (0, 0, 0, 0))
    ImageDraw.Draw(layer).ellipse((mx - r, my - r, mx + r, my + r),
                                  fill=(112, 38, 27, 105))
    return layer.filter(ImageFilter.GaussianBlur(9))


def disc(rng, conditions, disc_x, disc_y):
    layer = Image.new("RGBA", (SIZE, SIZE), (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    r = SIZE * 0.062 * rng.uniform(0.9, 1.08)
    draw.ellipse((disc_x - r, disc_y - r, disc_x + r, disc_y + r),
                 fill=(222, 184, 124, 255))
    cup = r * (rng.uniform(0.62, 0.78) if "glaucoma" in conditions
               else rng.uniform(0.28, 0.42))
    draw.ellipse((disc_x - cup, disc_y - cup, disc_x + cup, disc_y + cup),
                 fill=(246, 232, 190, 255))
    return layer


def lesions(rng, conditions, cx, cy, radius):
    layer = Image.new("RGBA", (SIZE, SIZE), (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)

    def spot(px, py, pr, color):
        draw.ellipse((px - pr, py - pr, px + pr, py + pr), fill=color)

    if "diabetic_retinopathy" in conditions:
        for _ in range(rng.randint(20, 36)):
            a, rr = rng.uniform(0, 2 * math.pi), radius * rng.uniform(0.05, 0.86)
            spot(cx + math.cos(a) * rr, cy + math.sin(a) * rr,
                 rng.uniform(1.4, 5.2), (96, 14, 16, rng.randint(110, 190)))
        for _ in range(rng.randint(10, 22)):
            a, rr = rng.uniform(0, 2 * math.pi), radius * rng.uniform(0.05, 0.86)
            spot(cx + math.cos(a) * rr, cy + math.sin(a) * rr,
                 rng.uniform(1.2, 3.8), (250, 220, 120, rng.randint(170, 235)))
        for _ in range(rng.randint(2, 5)):
            a, rr = rng.uniform(0, 2 * math.pi), radius * rng.uniform(0.1, 0.8)
            px, py, pr = cx + math.cos(a) * rr, cy + math.sin(a) * rr, rng.uniform(5, 10)
            draw.ellipse((px - pr, py - pr, px + pr, py + pr),
                         fill=(238, 222, 202, 90))
    return layer.filter(ImageFilter.GaussianBlur(0.7))


def make_image(rng, conditions, eye):
    np_rng = np.random.default_rng(rng.getrandbits(64))
    img, mask, (cx, cy, radius) = base(np_rng)
    disc_x = SIZE * (0.27 if eye == "left" else 0.73) + rng.uniform(-8, 8)
    disc_y = SIZE * 0.47 + rng.uniform(-10, 10)
    img = Image.alpha_composite(img, macula(rng, disc_x, disc_y))
    img = Image.alpha_composite(img, vessels(rng, (disc_x, disc_y)))
    img = Image.alpha_composite(img, disc(rng, conditions, disc_x, disc_y))
    img = Image.alpha_composite(img, lesions(rng, conditions, cx, cy, radius))
    if "cataract" in conditions:
        haze = np.zeros((SIZE, SIZE, 4), np.uint8)
        haze[..., :3] = (246, 240, 228)
        haze[..., 3] = (mask * rng.randint(60, 100)).astype(np.uint8)
        img = Image.alpha_composite(img, Image.fromarray(haze))
        img = img.filter(ImageFilter.GaussianBlur(rng.uniform(1.6, 3.6)))
        img = ImageEnhance.Contrast(img).enhance(rng.uniform(0.62, 0.80))
    else:
        img = img.filter(ImageFilter.GaussianBlur(0.6))
    arr = np.asarray(img.convert("RGB")).astype(np.float32)
    arr *= mask[..., None]  # keep the circular field and clip stray vessels/haze
    arr += np_rng.integers(-4, 5, (SIZE, SIZE, 1))
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def split_groups(ids):
    """Mirror train.split's deterministic first shuffle (labels never matter here)."""
    rng = random.Random(42)
    k = round(len(ids) * 0.15)
    shuffled = list(ids)
    rng.shuffle(shuffled)
    return {"train": shuffled[2 * k:], "validation": shuffled[:k], "test": shuffled[k:2 * k]}


def assign_conditions(ids, rng):
    """Guarantee every split sees all four base labels."""
    groups = split_groups(ids)
    pool = []
    for name in ("normal", "cataract", "diabetic_retinopathy", "glaucoma"):
        pool += [SINGLE[name]] * 12
    for name in COMBO:
        pool += [COMBO[name]] * 4
    for name in ("normal", "cataract", "diabetic_retinopathy", "glaucoma"):
        pool.remove(SINGLE[name])  # one guaranteed slot per split
    rng.shuffle(pool)
    assignment = {}
    for gids in groups.values():
        values = [SINGLE["normal"], SINGLE["cataract"],
                  SINGLE["diabetic_retinopathy"], SINGLE["glaucoma"]]
        values += [pool.pop() for _ in range(len(gids) - 4)]
        rng.shuffle(values)
        assignment.update(zip(gids, values))
    return assignment


def generate(force=False, progress=None, data_dir=DATA):
    images = data_dir / "images"
    labels = data_dir / "labels.csv"
    if not force and (labels.exists() or (images.exists() and any(images.iterdir()))):
        raise ValueError("data/ already has labels or images; move them away or pass --force.")
    if force:
        shutil.rmtree(images, ignore_errors=True)
        labels.unlink(missing_ok=True)
    images.mkdir(parents=True, exist_ok=True)

    rng = random.Random(2026)
    ids = [f"P{i:03d}" for i in range(1, 61)]
    assignment = assign_conditions(ids, rng)
    rows = []
    for pid in ids:
        vec = assignment[pid]
        conditions = {LABELS[i] for i, value in enumerate(vec)
                      if value and LABELS[i] != "normal"}
        for eye in ("left", "right"):
            image = make_image(random.Random(rng.getrandbits(64)), conditions, eye)
            name = f"images/{pid}_{eye}.jpg"
            image.save(data_dir / name, "JPEG", quality=90)
            rows.append((name, pid, vec))
            if progress:
                progress(len(rows), 2 * len(ids))

    with labels.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["image", "patient_id", *LABELS])
        for name, pid, vec in rows:
            writer.writerow([name, pid, *vec])

    (data_dir / "DEMO_DATA.txt").write_text(
        "Synthetic images drawn by samples/make_demo_data.py.\n"
        "No photograph or patient data. Software demonstration only.\n", encoding="utf-8")
    return len(rows), len(ids)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true",
                        help="replace an existing data/labels.csv and data/images/")
    args = parser.parse_args()
    try:
        images, patients = generate(force=args.force)
    except ValueError as error:
        raise SystemExit(str(error)) from error
    print(f"Wrote {images} images for {patients} patients to {DATA}")


if __name__ == "__main__":
    main()
