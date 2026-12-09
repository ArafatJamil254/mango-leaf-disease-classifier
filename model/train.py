"""Train the MangoCNN on the MLDID classes.

Same setup as the assignment notebook: 64x64 images, Adam with lr 0.001,
cross entropy loss. The notebook trained 30 epochs on the real data; here
2 epochs is the default just to check the pipeline works on the sample set.

Usage:
    python model/train.py --data data/sample --epochs 2
    python model/train.py --data data/train --val data/val --epochs 30
    python model/train.py --data data/train --epochs 30 --out model/mango_cnn.pth
"""

import argparse
import json
import sys
from pathlib import Path

# running as `python model/train.py` does not put the project root on the
# path, so add it here to import the model package
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from model.model import MangoCNN

# the 5 classes from the MLDID dataset, same order as the assignment
CLASSES = ["Anthracnose", "Bacterial_Canker", "Die_Back", "Gall_Midge", "Healthy"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/sample")
    parser.add_argument("--val", default=None,
                        help="val folder (one subfolder per class). "
                             "If not given, 20%% of --data is held out "
                             "for val at random instead.")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--img-size", type=int, default=64)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--out", default="model/mango_cnn.pth")
    args = parser.parse_args()

    data_dir = Path(args.data)
    if not data_dir.is_dir():
        print(f"data folder not found: {data_dir}")
        return 1

    # same preprocessing as the assignment: resize to 64x64, scale to 0-1
    # training also gets a bit of augmentation (flip and small rotation)
    # so the model does not just memorise the training photos. Val gets
    # no augmentation, it has to be scored on the photos as they are.
    train_transform = transforms.Compose([
        transforms.Resize((args.img_size, args.img_size)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ToTensor(),
    ])
    val_transform = transforms.Compose([
        transforms.Resize((args.img_size, args.img_size)),
        transforms.ToTensor(),
    ])

    train_set = datasets.ImageFolder(str(data_dir), transform=train_transform)
    # keep the class names here: train_set can become a Subset below,
    # and a Subset has no .classes of its own
    class_names = train_set.classes
    print("classes found:", class_names)
    missing = [c for c in CLASSES if c not in class_names]
    if missing:
        print("warning, these MLDID classes have no folder:", ", ".join(missing))

    if args.val:
        # use the val folder from scripts/split_data.py
        val_dir = Path(args.val)
        if not val_dir.is_dir():
            print(f"val folder not found: {val_dir}")
            return 1
        val_set = datasets.ImageFolder(str(val_dir), transform=val_transform)
        if val_set.classes != train_set.classes:
            print("warning, train and val classes do not match:",
                  train_set.classes, "vs", val_set.classes)
    else:
        # 80% train, 20% val, same split idea as the notebook.
        # Two copies of the same folder so train gets the augmented
        # transform and val gets the plain one.
        n_val = max(1, int(0.2 * len(train_set)))
        indices = torch.randperm(
            len(train_set),
            generator=torch.Generator().manual_seed(42)).tolist()
        val_idx, train_idx = indices[:n_val], indices[n_val:]
        val_set = Subset(
            datasets.ImageFolder(str(data_dir), transform=val_transform),
            val_idx)
        train_set = Subset(train_set, train_idx)

    train_loader = DataLoader(train_set, batch_size=args.batch, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=args.batch)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("training on:", device)
    model = MangoCNN(num_classes=len(class_names)).to(device)

    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    # save the best weights, not just the last epoch's: val accuracy
    # jumps around between epochs, so the last epoch is often not the
    # best one. The output folder has to exist before the first save.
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
              f"val acc {val_acc:.3f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch + 1
            torch.save(model.state_dict(), out_path)
            print(f"  new best val acc {val_acc:.3f} at epoch {best_epoch}, "
                  f"saving weights to {out_path}")

    print(f"best epoch: {best_epoch}, best val acc: {best_val_acc:.3f}")

    # keep the best epoch next to the weights, so it is easy to check
    # later which epoch the saved model actually came from
    best_path = out_path.parent / "best_epoch.txt"
    best_path.write_text(
        f"best epoch: {best_epoch}\nbest val acc: {best_val_acc:.3f}\n")
    print(f"saved best epoch info to {best_path}")

    classes_path = out_path.parent / "classes.json"
    classes_path.write_text(json.dumps(class_names))
    print(f"saved class list to {classes_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
