"""Split a dataset folder into train and val, one folder per class.

Takes a folder that has one subfolder per class (like data/raw after you
unzip the real MLDID data, or data/sample) and copies 80% of each class
into train/ and 20% into val/, so every class is split the same way.
Run it once, then train with --data data/train --val data/val.

Usage:
    python scripts/split_data.py --data data/sample --out data
    python scripts/split_data.py --data data/raw/mldid --out data --val-ratio 0.2
"""

import argparse
import random
import shutil
from pathlib import Path

# same image types as prepare_data.py
IMAGE_EXTS = {".jpg", ".jpeg", ".png"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True,
                        help="folder with one subfolder per class")
    parser.add_argument("--out", default="data",
                        help="where train/ and val/ go")
    parser.add_argument("--val-ratio", type=float, default=0.2,
                        help="share of each class held out for val")
    parser.add_argument("--seed", type=int, default=42,
                        help="fixed seed so the split is the same every run")
    args = parser.parse_args()

    source = Path(args.data)
    if not source.is_dir():
        print(f"folder not found: {source}")
        return 1

    rng = random.Random(args.seed)
    train_dir = Path(args.out) / "train"
    val_dir = Path(args.out) / "val"

    total_train, total_val = 0, 0
    for class_dir in sorted(source.iterdir()):
        if not class_dir.is_dir():
            continue
        images = [f for f in sorted(class_dir.iterdir())
                  if f.is_file() and f.suffix.lower() in IMAGE_EXTS]
        if not images:
            print(f"warning, no images in {class_dir.name}, skipping it")
            continue

        rng.shuffle(images)
        n_val = max(1, int(len(images) * args.val_ratio))
        val_images, train_images = images[:n_val], images[n_val:]

        for image in train_images:
            dest = train_dir / class_dir.name
            dest.mkdir(parents=True, exist_ok=True)
            shutil.copy2(image, dest / image.name)
        for image in val_images:
            dest = val_dir / class_dir.name
            dest.mkdir(parents=True, exist_ok=True)
            shutil.copy2(image, dest / image.name)

        print(f"  {class_dir.name}: {len(train_images)} train, "
              f"{len(val_images)} val")
        total_train += len(train_images)
        total_val += len(val_images)

    print(f"total: {total_train} train, {total_val} val "
          f"(in {train_dir} and {val_dir})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
