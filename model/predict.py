"""Load the trained model and predict one image.

Used by the Flask app. Keeps the model loading in one place so the app
code stays short.

Step 7 changed the model: it is now a pretrained ResNet18 (see
model/transfer.py) instead of the small MangoCNN from the assignment.
The small CNN scored 88.2% on the dataset val set but only got 1 out
of 4 real web photos right, so the app now uses the transfer model,
which generalises better to photos that do not look like the dataset.
The old MangoCNN weights (model/mango_cnn.pth) are still in the repo
for reference.

The weights the app loads are model/mango_resnet_v2.pth: the same
ResNet18, fine-tuned in step 8 on the Colab weights (see below).
Important detail I found while checking the Colab weights: they were
trained on plain 0-1 pixels with no ImageNet normalisation, so
prediction uses the same plain preprocessing here. The fine-tune
used the same plain preprocessing, so the v2 weights match too. If
you train with model/train_transfer.py instead, that script does
normalise, so update PREPROCESS below to match before using its
weights — otherwise the scores will be wrong.
"""

import json
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms

from model.transfer import build_model

BASE = Path(__file__).resolve().parent
WEIGHTS = BASE / "mango_resnet_v2.pth"
CLASSES_FILE = BASE / "classes.json"

# same preprocessing as the Colab training run: 64x64, scaled to 0-1,
# no normalisation (the Colab run did not use ImageNet mean/std)
PREPROCESS = transforms.Compose([
    transforms.Lambda(lambda img: img.convert("RGB")),
    transforms.Resize((64, 64)),
    transforms.ToTensor(),
])


def load_model():
    """Returns (model, class_names). Raises FileNotFoundError if not trained."""
    if not WEIGHTS.is_file():
        raise FileNotFoundError(
            f"no trained weights at {WEIGHTS}, "
            f"run python model/train_transfer.py first")
    if not CLASSES_FILE.is_file():
        raise FileNotFoundError(f"class list missing at {CLASSES_FILE}")

    classes = json.loads(CLASSES_FILE.read_text())
    model = build_model(num_classes=len(classes))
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
