"""Train the transfer-learning model (ResNet18) for step 7.

Same data split as step 4 (data/train 2,400 / data/val 600), plus the
real web photos in data/web (17 photos, see data/web/SOURCES.md).
The web photos go into training only, never into val — and never the
4 held-out test photos, those stay untouched for the final check.

The web photos are few, so they are repeated 20 times per epoch
(REPEAT_WEB). Each repeat goes through different random augmentation,
so the model sees each web photo many different ways instead of
memorising one copy.

Augmentation is stronger than step 4 on purpose: the whole problem
was that web photos look different (background, light, angle), so
training crops, flips, rotates and recolours the images to stop the
model leaning on the dataset's plain-background look.

Note: this script normalises inputs with ImageNet mean/std, but the
Colab run that the app actually uses (model/mango_resnet_colab.pth)
did not normalise — it trained on plain 0-1 pixels. So if you train
with this script, update model/predict.py's PREPROCESS to match
(normalise there) before using its weights, or the scores will be
wrong. I learned this the hard way: the Colab weights scored only
55.5% on val with normalised inputs, and 95.5% with plain ones.

Usage:
    python model/train_transfer.py --epochs 30
"""

import argparse
import json
import sys
from pathlib import Path

# running as `python model/train_transfer.py` does not put the project
# root on the path, so add it here to import the model package
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
import torch.nn as nn
from torch.utils.data import ConcatDataset, DataLoader
from torchvision import datasets, transforms

from model.transfer import IMAGENET_MEAN, IMAGENET_STD, build_model

# the 5 classes from the MLDID dataset, same order as the assignment
CLASSES = ["Anthracnose", "Bacterial_Canker", "Die_Back", "Gall_Midge", "Healthy"]

# how many times the web photos are repeated in each epoch
REPEAT_WEB = 20


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/train")
    parser.add_argument("--val", default="data/val")
    parser.add_argument("--web", default="data/web")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--img-size", type=int, default=64)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.0005)
    parser.add_argument("--repeat-web", type=int, default=REPEAT_WEB)
    parser.add_argument("--out", default="model/mango_resnet.pth")
    args = parser.parse_args()

    data_dir = Path(args.data)
    val_dir = Path(args.val)
    web_dir = Path(args.web)
    for folder in (data_dir, val_dir):
        if not folder.is_dir():
            print(f"data folder not found: {folder}")
            return 1

    # to RGB first: some web photos are palette PNGs or webp, and
    # ToTensor would read those wrong without the conversion
    to_rgb = transforms.Lambda(lambda img: img.convert("RGB"))

    train_transform = transforms.Compose([
        to_rgb,
        transforms.RandomResizedCrop(args.img_size, scale=(0.7, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(20),
        transforms.ColorJitter(brightness=0.3, contrast=0.3,
                               saturation=0.3, hue=0.05),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    val_transform = transforms.Compose([
        to_rgb,
        transforms.Resize((args.img_size, args.img_size)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])

    train_set = datasets.ImageFolder(str(data_dir), transform=train_transform)
    class_names = train_set.classes
    print("classes found:", class_names)
    missing = [c for c in CLASSES if c not in class_names]
    if missing:
        print("warning, these MLDID classes have no folder:", ", ".join(missing))

    web_count = 0
    if web_dir.is_dir():
        web_set = datasets.ImageFolder(str(web_dir), transform=train_transform)
        if web_set.classes != train_set.classes:
            print("warning, web classes do not match:",
                  web_set.classes, "vs", train_set.classes)
        web_count = len(web_set)
        print(f"web photos: {web_count} "
              f"(x{args.repeat_web} repeats = "
              f"{web_count * args.repeat_web} per epoch)")
        train_set = ConcatDataset(
            [train_set] + [web_set] * args.repeat_web)
    print(f"train images per epoch: {len(train_set)}")

    val_set = datasets.ImageFolder(str(val_dir), transform=val_transform)
    print(f"val images: {len(val_set)}")

    train_loader = DataLoader(train_set, batch_size=args.batch,
                              shuffle=True, num_workers=2)
    val_loader = DataLoader(val_set, batch_size=args.batch, num_workers=2)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("training on:", device)
    model = build_model(num_classes=len(class_names)).to(device)

    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    # same best-epoch logic as model/train.py: val accuracy jumps
    # around, so keep the best weights, not the last epoch's
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    best_val_acc = -1.0
    best_epoch = 0

    for epoch in range(args.epochs):
        model.train()
        train_loss, train_correct, train_total = 0.0, 0, 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            out = model(images)
            loss = loss_fn(out, labels)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * len(images)
            train_correct += (out.argmax(1) == labels).sum().item()
            train_total += len(images)

        model.eval()
        val_correct, val_total = 0, 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                val_correct += (model(images).argmax(1) == labels).sum().item()
                val_total += len(images)

        val_acc = val_correct / max(val_total, 1)
        print(f"epoch {epoch + 1}/{args.epochs} "
              f"loss {train_loss / train_total:.4f} "
              f"train acc {train_correct / train_total:.3f} "
              f"val acc {val_acc:.3f}", flush=True)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch + 1
            torch.save(model.state_dict(), out_path)
            print(f"  new best val acc {val_acc:.3f} at epoch {best_epoch}, "
                  f"saving weights to {out_path}", flush=True)

    print(f"best epoch: {best_epoch}, best val acc: {best_val_acc:.3f}")

    best_path = out_path.parent / "best_epoch_transfer.txt"
    best_path.write_text(
        f"best epoch: {best_epoch}\nbest val acc: {best_val_acc:.3f}\n")
    print(f"saved best epoch info to {best_path}")

    classes_path = out_path.parent / "classes.json"
    classes_path.write_text(json.dumps(class_names))
    print(f"saved class list to {classes_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
