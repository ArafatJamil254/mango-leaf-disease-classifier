"""Make a tiny synthetic sample dataset, just to test the pipeline.

These are NOT real leaf photos. Each image is a plain green background with
a leaf-ish shape drawn on it; the diseased ones get brown spots. Only use
them to check that prepare_data.py and train.py run end to end.

Usage:
    python scripts/make_sample_data.py --out data/sample --per-class 24
"""

import argparse
import random
from pathlib import Path

from PIL import Image, ImageDraw


def make_leaf(path, diseased, size=64, seed=0):
    rng = random.Random(seed)
    img = Image.new("RGB", (size, size), (230, 235, 220))
    draw = ImageDraw.Draw(img)
    # leaf shape, just a green ellipse, nothing realistic
    green = (60 + rng.randint(-10, 10), 130 + rng.randint(-15, 15), 60)
    draw.ellipse([8, 10, size - 8, size - 10], fill=green)
    # a vein down the middle
    draw.line([size // 2, 10, size // 2, size - 10], fill=(40, 90, 40), width=2)
    if diseased:
        # brown spots, like anthracnose-ish patches
        for _ in range(rng.randint(4, 8)):
            x = rng.randint(12, size - 16)
            y = rng.randint(12, size - 16)
            r = rng.randint(3, 7)
            draw.ellipse([x, y, x + r, y + r], fill=(120, 70, 30))
    img.save(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="data/sample")
    parser.add_argument("--per-class", type=int, default=24)
    args = parser.parse_args()

    out = Path(args.out)
    for label, diseased in [("healthy", False), ("anthracnose", True)]:
        folder = out / label
        folder.mkdir(parents=True, exist_ok=True)
        for i in range(args.per_class):
            make_leaf(folder / f"{label}_{i:03d}.jpg", diseased, seed=i)
        print(f"wrote {args.per_class} images to {folder}")

    print("done. these are synthetic test images, not real leaves.")


if __name__ == "__main__":
    main()
