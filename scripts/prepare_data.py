"""Check the dataset folders and print how many images are in each class.

Usage:
    python scripts/prepare_data.py --data data/train
    python scripts/prepare_data.py --data data/sample
"""

import argparse
from pathlib import Path

# image types we accept, nothing fancy
IMAGE_EXTS = {".jpg", ".jpeg", ".png"}


def count_images(folder):
    # returns {class_name: count} for one folder per class
    counts = {}
    for class_dir in sorted(folder.iterdir()):
        if not class_dir.is_dir():
            continue
        n = sum(1 for f in class_dir.iterdir()
                if f.is_file() and f.suffix.lower() in IMAGE_EXTS)
        counts[class_dir.name] = n
    return counts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/train",
                        help="folder with one subfolder per class")
    args = parser.parse_args()

    folder = Path(args.data)
    if not folder.is_dir():
        print(f"folder not found: {folder}")
        print("expected layout: data/train/Healthy/..., data/train/Anthracnose/... ")
        return 1

    counts = count_images(folder)
    if not counts:
        print(f"no class folders found in {folder}")
        return 1

    total = 0
    print(f"dataset: {folder}")
    for name, n in counts.items():
        print(f"  {name}: {n} images")
        total += n
    print(f"total: {total} images in {len(counts)} classes")

    empty = [name for name, n in counts.items() if n == 0]
    if empty:
        print("warning, empty classes:", ", ".join(empty))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
