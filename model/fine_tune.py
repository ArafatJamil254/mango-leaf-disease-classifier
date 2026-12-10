"""Fine-tune the transfer model on real web photos (step 8).

The Colab ResNet18 (model/mango_resnet_colab.pth) scores 95.5% on the
MLDID val set, but on real web photos it only gets 2 out of 4 right:
Bacterial Canker and Die Back photos from the web are both called
Anthracnose. So this script fine-tunes those same weights on a mix
of the MLDID training split plus the real web photos in data/web,
at a low learning rate, so the model learns what the two failing
classes look like outside the dataset — without forgetting what it
already knows.

Preprocessing warning (learned in step 7, do not repeat it): the
Colab weights were trained on plain 0-1 pixels with NO ImageNet
normalisation. This script uses the same plain preprocessing, so the
fine-tuned weights stay compatible with model/predict.py. If you
change the preprocessing here, you must change predict.py to match,
or the scores will be wrong (normalised inputs scored only 55.5%
on val with these weights).

The held-out photos in data/web/heldout.txt are skipped here — they
are the second real-photo test set, never training data.

Usage:
    python model/fine_tune.py --epochs 12
    python model/fine_tune.py --epochs 12 --lr 0.0002
"""

import argparse
import json
import sys
from pathlib import Path

# running as `python model/fine_tune.py` does not put the project
# root on the path, so add it here to import the model package
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
import torch.nn as nn
from torch.utils.data import ConcatDataset, DataLoader, Dataset
from torchvision import datasets, transforms

from model.transfer import build_model

# the 5 classes from the MLDID dataset, same order as the assignment
CLASSES = ["Anthracnose", "Bacterial_Canker", "Die_Back", "Gall_Midge", "Healthy"]

# how many times the web photos are repeated in each epoch (same as step 7)
REPEAT_WEB = 20


class WebPhotos(Dataset):
    """Web photos from data/web, skipping the held-out test photos.

    ImageFolder would load every photo, including the held-out ones,
    so this small dataset reads the heldout.txt list and only keeps
    the training photos.
    """

    def __init__(self, web_dir, heldout_file, transform):
        self.items = []  # (path, class index)
        heldout = set()
        if heldout_file.is_file():
            heldout = {line.strip() for line in
                       heldout_file.read_text().splitlines() if line.strip()}
        for class_idx, name in enumerate(CLASSES):
            folder = Path(web_dir) / name
            if not folder.is_dir():
                continue
            for path in sorted(folder.iterdir()):
                if path.suffix.lower() not in (".jpg", ".jpeg", ".png", ".webp"):
                    continue
                if f"{name}/{path.name}" in heldout:
                    continue
                self.items.append((path, class_idx))
        self.transform = transform

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        from PIL import Image
        path, label = self.items[index]
        image = Image.open(path)
        return self.transform(image), label


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/train")
    parser.add_argument("--val", default="data/val")
    parser.add_argument("--web", default="data/web")
    parser.add_argument("--init", default="model/mango_resnet_colab.pth",
                        help="weights to start from (the Colab model)")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--img-size", type=int, default=64)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.0002)
    parser.add_argument("--repeat-web", type=int, default=REPEAT_WEB)
    parser.add_argument("--out", default="model/mango_resnet_v2.pth")
    args = parser.parse_args()

    data_dir = Path(args.data)
    val_dir = Path(args.val)
    web_dir = Path(args.web)
    init_path = Path(args.init)
    for folder in (data_dir, val_dir):
        if not folder.is_dir():
            print(f"data folder not found: {folder}")
            return 1
    if not init_path.is_file():
        print(f"starting weights not found: {init_path}")
        return 1

    # to RGB first: some web photos are palette PNGs or webp, and
    # ToTensor would read those wrong without the conversion.
    # Plain 0-1 pixels, no normalisation — must match the Colab run
    # (see the warning at the top of this file).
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
    ])
    val_transform = transforms.Compose([
        to_rgb,
        transforms.Resize((args.img_size, args.img_size)),
        transforms.ToTensor(),
    ])

    train_set = datasets.ImageFolder(str(data_dir), transform=train_transform)
    class_names = train_set.classes
    print("classes found:", class_names)

    web_set = WebPhotos(web_dir, web_dir / "heldout.txt", train_transform)
    print(f"web training photos: {len(web_set)} "
          f"(x{args.repeat_web} repeats = "
          f"{len(web_set) * args.repeat_web} per epoch)")
    if len(web_set):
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
    model = build_model(num_classes=len(class_names))
    model.load_state_dict(torch.load(init_path, map_location=device))
    model = model.to(device)
    print(f"starting from {init_path}, fine-tuning at lr {args.lr}")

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

    best_path = out_path.parent / "best_epoch_finetune.txt"
    best_path.write_text(
        f"best epoch: {best_epoch}\nbest val acc: {best_val_acc:.3f}\n")
    print(f"saved best epoch info to {best_path}")

    classes_path = out_path.parent / "classes.json"
    classes_path.write_text(json.dumps(class_names))
    print(f"saved class list to {classes_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
