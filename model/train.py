"""Baseline training script. Small CNN, nothing fancy.

Reads images from one folder per class, trains for a few epochs and saves
the model. This is a baseline to get the pipeline working, not a final model.

Usage:
    python model/train.py --data data/sample --epochs 2 --out model/saved_model.keras
"""

import argparse
from pathlib import Path

import tensorflow as tf


def build_model(num_classes, img_size=64):
    # small cnn, 3 conv blocks then a dense head
    model = tf.keras.Sequential([
        tf.keras.Input(shape=(img_size, img_size, 3)),
        tf.keras.layers.Rescaling(1.0 / 255),
        tf.keras.layers.Conv2D(16, 3, activation="relu"),
        tf.keras.layers.MaxPooling2D(),
        tf.keras.layers.Conv2D(32, 3, activation="relu"),
        tf.keras.layers.MaxPooling2D(),
        tf.keras.layers.Conv2D(64, 3, activation="relu"),
        tf.keras.layers.MaxPooling2D(),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(64, activation="relu"),
        tf.keras.layers.Dense(num_classes, activation="softmax"),
    ])
    model.compile(optimizer="adam",
                  loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/sample")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--img-size", type=int, default=64)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--out", default="model/saved_model.keras")
    args = parser.parse_args()

    data_dir = Path(args.data)
    if not data_dir.is_dir():
        print(f"data folder not found: {data_dir}")
        return 1

    # load images straight from the folders, 20% held out for validation
    train_ds = tf.keras.utils.image_dataset_from_directory(
        data_dir, image_size=(args.img_size, args.img_size),
        batch_size=args.batch, validation_split=0.2,
        subset="training", seed=42)
    val_ds = tf.keras.utils.image_dataset_from_directory(
        data_dir, image_size=(args.img_size, args.img_size),
        batch_size=args.batch, validation_split=0.2,
        subset="validation", seed=42)

    classes = train_ds.class_names
    print("classes:", classes)

    model = build_model(len(classes), args.img_size)
    model.summary()

    history = model.fit(train_ds, validation_data=val_ds, epochs=args.epochs)
    print("train acc:", history.history["accuracy"][-1])
    print("val acc:", history.history["val_accuracy"][-1])

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(out_path)
    print(f"saved model to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
