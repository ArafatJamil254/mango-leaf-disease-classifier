"""Train the MangoCNN on the MLDID classes.

Same setup as the assignment notebook: 64x64 images, Adam with lr 0.001,
cross entropy loss. The notebook trained 30 epochs on the real data; here
2 epochs is the default just to check the pipeline works on the sample set.

Usage:
    python model/train.py --data data/sample --epochs 2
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
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms

from model.model import MangoCNN

# the 5 classes from the MLDID dataset, same order as the assignment
CLASSES = ["Anthracnose", "Bacterial_Canker", "Die_Back", "Gall_Midge", "Healthy"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/sample")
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
    transform = transforms.Compose([
        transforms.Resize((args.img_size, args.img_size)),
        transforms.ToTensor(),
    ])

    full = datasets.ImageFolder(str(data_dir), transform=transform)
    print("classes found:", full.classes)
    missing = [c for c in CLASSES if c not in full.classes]
    if missing:
        print("warning, these MLDID classes have no folder:", ", ".join(missing))

    # 80% train, 20% val, same split idea as the notebook
    n_val = max(1, int(0.2 * len(full)))
    train_set, val_set = random_split(
        full, [len(full) - n_val, n_val],
        generator=torch.Generator().manual_seed(42))

    train_loader = DataLoader(train_set, batch_size=args.batch, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=args.batch)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("training on:", device)
    model = MangoCNN(num_classes=len(full.classes)).to(device)

    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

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

        print(f"epoch {epoch + 1}/{args.epochs} "
              f"loss {train_loss / train_total:.4f} "
              f"train acc {train_correct / train_total:.3f} "
              f"val acc {val_correct / max(val_total, 1):.3f}")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out_path)
    print(f"saved weights to {out_path}")

    classes_path = out_path.parent / "classes.json"
    classes_path.write_text(json.dumps(full.classes))
    print(f"saved class list to {classes_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
