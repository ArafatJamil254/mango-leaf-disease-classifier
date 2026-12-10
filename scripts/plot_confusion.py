"""Plot the confusion matrix for the current model on the val set.

Runs the saved weights over data/val, counts what each class was
predicted as, and draws the matrix. The numbers come from the model
itself — nothing is typed in by hand.

Usage:
    python scripts/plot_confusion.py --weights model/mango_resnet_v2.pth --out docs/screenshots/confusion_matrix.png
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from torch.utils.data import DataLoader
from torchvision import datasets

from model.predict import PREPROCESS
from model.transfer import build_model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/val")
    parser.add_argument("--weights", default="model/mango_resnet_v2.pth")
    parser.add_argument("--out", default="docs/screenshots/confusion_matrix.png")
    parser.add_argument("--batch", type=int, default=16)
    args = parser.parse_args()

    classes = json.loads(Path("model/classes.json").read_text())
    dataset = datasets.ImageFolder(args.data, transform=PREPROCESS)
    loader = DataLoader(dataset, batch_size=args.batch)
    n = len(classes)
    matrix = [[0] * n for _ in range(n)]

    model = build_model(num_classes=n)
    model.load_state_dict(torch.load(args.weights, map_location="cpu"))
    model.eval()
    with torch.no_grad():
        for images, labels in loader:
            predicted = model(images).argmax(1)
            for true, pred in zip(labels.tolist(), predicted.tolist()):
                matrix[true][pred] += 1

    total = sum(sum(row) for row in matrix)
    correct = sum(matrix[i][i] for i in range(n))
    print(f"overall: {correct}/{total} = {correct / total:.3f}")
    for i, name in enumerate(classes):
        print(f"  {name}: {matrix[i][i]}/{sum(matrix[i])}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.imshow(matrix, cmap="Greys", vmin=0, vmax=120)
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(classes, rotation=20, ha="right")
    ax.set_yticklabels(classes)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true label")
    ax.set_title("Confusion matrix on the val set (600 images)")
    for i in range(n):
        for j in range(n):
            value = matrix[i][j]
            colour = "white" if value > 60 else "black"
            ax.text(j, i, str(value), ha="center", va="center",
                    color=colour, fontsize=12)
    fig.tight_layout()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=120)
    print(f"saved to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
