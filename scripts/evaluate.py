"""Evaluate a trained model per class: accuracy and recall for each class.

Runs the saved weights over a folder (one subfolder per class, usually
data/val) and prints overall accuracy plus, for each class, how many of
its images were got right (recall) and which other classes they were
confused with. That is the part that matters: the assignment notebook
got 81.67% overall but only ~51% recall on Anthracnose, so a single
accuracy number hides the weak class.

Usage:
    python scripts/evaluate.py --data data/val --weights model/mango_resnet.pth --model resnet
    python scripts/evaluate.py --data data/val --weights model/mango_cnn.pth --model cnn
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

# running as `python scripts/evaluate.py` does not put the project root
# on the path, so add it here to import the model package
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from torch.utils.data import DataLoader
from torchvision import datasets

from model.predict import PREPROCESS


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/val",
                        help="folder with one subfolder per class")
    parser.add_argument("--weights", default="model/mango_resnet.pth")
    parser.add_argument("--model", default="resnet", choices=["cnn", "resnet"],
                        help="which model the weights belong to: "
                             "cnn = the small MangoCNN (model/mango_cnn.pth), "
                             "resnet = the transfer model (model/mango_resnet.pth)")
    parser.add_argument("--batch", type=int, default=16)
    args = parser.parse_args()

    data_dir = Path(args.data)
    if not data_dir.is_dir():
        print(f"folder not found: {data_dir}")
        return 1

    weights = Path(args.weights)
    classes_file = weights.parent / "classes.json"
    if not weights.is_file() or not classes_file.is_file():
        print(f"no trained model at {weights}, run model/train.py "
              f"or model/train_transfer.py first")
        return 1

    classes = json.loads(classes_file.read_text())
    # the old MangoCNN was trained on plain 0-1 pixels, the transfer
    # model on ImageNet-normalised pixels, so each needs its own
    # preprocessing — PREPROCESS from model.predict is the resnet one
    # (plain 0-1, matching the Colab weights the app uses; the local
    # CPU run in model/mango_resnet.pth used ImageNet normalisation
    # instead, so evaluate that one with its own preprocessing, not
    # this script)
    if args.model == "resnet":
        preprocess = PREPROCESS
    else:
        from torchvision import transforms
        preprocess = transforms.Compose([
            transforms.Lambda(lambda img: img.convert("RGB")),
            transforms.Resize((64, 64)),
            transforms.ToTensor(),
        ])
    dataset = datasets.ImageFolder(str(data_dir), transform=preprocess)
    loader = DataLoader(dataset, batch_size=args.batch)

    if args.model == "resnet":
        from model.transfer import build_model
        model = build_model(num_classes=len(classes))
    else:
        from model.model import MangoCNN
        model = MangoCNN(num_classes=len(classes))
    model.load_state_dict(torch.load(weights, map_location="cpu"))
    model.eval()

    # correct[true class] and total[true class], plus what each class
    # was confused with: confusions[true][predicted] = count
    correct = Counter()
    total = Counter()
    confusions = {name: Counter() for name in dataset.classes}

    with torch.no_grad():
        for images, labels in loader:
            predicted = model(images).argmax(1)
            for true, pred in zip(labels.tolist(), predicted.tolist()):
                true_name = dataset.classes[true]
                pred_name = dataset.classes[pred]
                total[true_name] += 1
                if true == pred:
                    correct[true_name] += 1
                else:
                    confusions[true_name][pred_name] += 1

    n_all = sum(total.values())
    n_right = sum(correct.values())
    print(f"overall accuracy: {n_right}/{n_all} = {n_right / max(n_all, 1):.3f}")
    print()
    print("per class (recall = right / total for that class):")
    for name in dataset.classes:
        n = total[name]
        print(f"  {name}: {correct[name]}/{n} "
              f"recall {correct[name] / max(n, 1):.3f}")
        for other, count in confusions[name].most_common():
            print(f"    -> confused with {other}: {count}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
