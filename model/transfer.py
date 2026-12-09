"""Transfer-learning model for step 7.

The small MangoCNN from the assignment (model/model.py) scores 88.2% on
the MLDID val set, but on real web photos it only got 1 out of 4 right:
web photos have different backgrounds, light and angles than the
dataset photos. So this file builds a pretrained ResNet18 instead —
it already knows what edges, textures and shapes look like from
ImageNet, and we only retrain the last layer plus a bit of fine-tuning
for our 5 leaf classes.

ResNet18 is small enough (11.7M params) to train on CPU and to run on
the free Streamlit host (1 GB RAM). The original MangoCNN is kept
untouched in model/model.py for reference.
"""

import torch.nn as nn
from torchvision.models import ResNet18_Weights, resnet18

# ImageNet mean/std: the pretrained ResNet18 expects inputs normalised
# this way, so train, val and prediction must all use the same numbers
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def build_model(num_classes=5):
    """ResNet18 pretrained on ImageNet, with a new 5-class head."""
    model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model
