"""Load the trained MangoCNN and predict one image.

Used by the Flask app. Keeps the model loading in one place so the app
code stays short.
"""

import json
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms

from model.model import MangoCNN

BASE = Path(__file__).resolve().parent
WEIGHTS = BASE / "mango_cnn.pth"
CLASSES_FILE = BASE / "classes.json"

# same preprocessing as training: 64x64, scaled to 0-1
PREPROCESS = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.ToTensor(),
])


def load_model():
    """Returns (model, class_names). Raises FileNotFoundError if not trained."""
    if not WEIGHTS.is_file():
        raise FileNotFoundError(
            f"no trained weights at {WEIGHTS}, run python model/train.py first")
    if not CLASSES_FILE.is_file():
        raise FileNotFoundError(f"class list missing at {CLASSES_FILE}")

    classes = json.loads(CLASSES_FILE.read_text())
    model = MangoCNN(num_classes=len(classes))
    model.load_state_dict(torch.load(WEIGHTS, map_location="cpu"))
    model.eval()
    return model, classes


def predict_image(model, classes, image):
    """image is a PIL image. Returns a list of (class, confidence) sorted best first."""
    tensor = PREPROCESS(image).unsqueeze(0)
    with torch.no_grad():
        probs = torch.softmax(model(tensor), dim=1)[0]
    scores = [(name, float(p)) for name, p in zip(classes, probs)]
    scores.sort(key=lambda item: item[1], reverse=True)
    return scores
