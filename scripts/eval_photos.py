"""Predict on a small folder of real photos and print each result.

For the real-photo checks (the 4 held-out web test photos and the
step 8 held-out set). The folder must have one subfolder per class,
like data/val. Prints every photo's true label, predicted label and
confidence, then the total right — so a wrong answer cannot hide
behind an overall number.

Plain 0-1 preprocessing, matching the Colab weights and the
fine-tuned weights (see model/predict.py).

Usage:
    python scripts/eval_photos.py --weights model/mango_resnet_colab.pth --data /tmp/eval_heldout
    python scripts/eval_photos.py --weights model/mango_resnet_v2.pth --data /tmp/eval_web4
"""

import argparse
import json
import sys
from pathlib import Path

# running as `python scripts/eval_photos.py` does not put the project
# root on the path, so add it here to import the model package
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from PIL import Image

from model.predict import PREPROCESS
from model.transfer import build_model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", required=True)
    parser.add_argument("--data", required=True,
                        help="folder with one subfolder per class")
    args = parser.parse_args()

    data_dir = Path(args.data)
    weights = Path(args.weights)
    classes_file = weights.parent / "classes.json"
    if not data_dir.is_dir():
        print(f"folder not found: {data_dir}")
        return 1
    if not weights.is_file() or not classes_file.is_file():
        print(f"no trained model at {weights}")
        return 1

    classes = json.loads(classes_file.read_text())
    model = build_model(num_classes=len(classes))
    model.load_state_dict(torch.load(weights, map_location="cpu"))
    model.eval()

    n_right, n_all = 0, 0
    for true_class in sorted(p.name for p in data_dir.iterdir()
                             if p.is_dir()):
        for path in sorted((data_dir / true_class).iterdir()):
            if path.suffix.lower() not in (".jpg", ".jpeg", ".png", ".webp"):
                continue
            image = Image.open(path)
            tensor = PREPROCESS(image).unsqueeze(0)
            with torch.no_grad():
                probs = torch.softmax(model(tensor), dim=1)[0]
            pred_idx = int(probs.argmax())
            pred = classes[pred_idx]
            conf = float(probs[pred_idx])
            mark = "OK " if pred == true_class else "WRONG"
            n_all += 1
            n_right += pred == true_class
            print(f"{mark} {true_class}/{path.name}: "
                  f"-> {pred} {conf * 100:.1f}%")
    print(f"total: {n_right}/{n_all} right")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
