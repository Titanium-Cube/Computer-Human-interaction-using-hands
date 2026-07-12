"""Train a CNN gesture classifier and save the trained model."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

DATASET_DIR = Path("dataset/processed")
MODEL_PATH = Path("gesture_model.h5")
LABELS_PATH = Path("gesture_labels.json")
IMG_SIZE = (128, 128)
BATCH_SIZE = 32


def build_model(num_classes: int) -> keras.Model:
    model = keras.Sequential(
        [
            layers.Input(shape=(IMG_SIZE[0], IMG_SIZE[1], 3)),
            layers.Rescaling(1.0 / 255),
            layers.Conv2D(32, (3, 3), activation="relu", padding="same"),
            layers.MaxPooling2D(),
            layers.Conv2D(64, (3, 3), activation="relu", padding="same"),
            layers.MaxPooling2D(),
            layers.Conv2D(128, (3, 3), activation="relu", padding="same"),
            layers.MaxPooling2D(),
            layers.Dropout(0.25),
            layers.Conv2D(256, (3, 3), activation="relu", padding="same"),
            layers.MaxPooling2D(),
            layers.Dropout(0.25),
            layers.Flatten(),
            layers.Dense(256, activation="relu"),
            layers.Dropout(0.4),
            layers.Dense(num_classes, activation="softmax"),
        ]
    )
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def load_datasets(dataset_dir: Path):
    train_ds = keras.utils.image_dataset_from_directory(
        dataset_dir,
        validation_split=0.2,
        subset="training",
        seed=42,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
    )
    val_ds = keras.utils.image_dataset_from_directory(
        dataset_dir,
        validation_split=0.2,
        subset="validation",
        seed=42,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
    )

    class_names = train_ds.class_names
    autotune = tf.data.AUTOTUNE
    train_ds = train_ds.cache().shuffle(1000).prefetch(buffer_size=autotune)
    val_ds = val_ds.cache().prefetch(buffer_size=autotune)
    return train_ds, val_ds, class_names


def train(dataset_dir: Path, epochs: int, model_path: Path, labels_path: Path) -> None:
    train_ds, val_ds, class_names = load_datasets(dataset_dir)
    data_augmentation = keras.Sequential(
        [
            layers.RandomRotation(0.08),
            layers.RandomZoom(0.1),
            layers.RandomContrast(0.1),
        ]
    )

    base_model = build_model(len(class_names))
    model = keras.Sequential([data_augmentation, base_model])
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    callbacks = [
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3),
        keras.callbacks.ModelCheckpoint(filepath=str(model_path), monitor="val_accuracy", save_best_only=True),
    ]

    history = model.fit(train_ds, validation_data=val_ds, epochs=epochs, callbacks=callbacks)
    model.save(str(model_path))
    labels_path.write_text(json.dumps(class_names, indent=2), encoding="utf-8")

    _, final_accuracy = model.evaluate(val_ds, verbose=0)
    print(f"Saved model to {model_path}")
    print(f"Saved labels to {labels_path}")
    print(f"Validation accuracy: {final_accuracy:.4f}")
    print(f"Epochs completed: {len(history.history['loss'])}")


def parse_args():
    parser = argparse.ArgumentParser(description="Train gesture recognition model.")
    parser.add_argument("--dataset-dir", default=str(DATASET_DIR), help="Processed dataset directory.")
    parser.add_argument("--epochs", type=int, default=20, help="Training epochs.")
    parser.add_argument("--model-path", default=str(MODEL_PATH), help="Path to save model.")
    parser.add_argument("--labels-path", default=str(LABELS_PATH), help="Path to save label mapping.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    train(Path(args.dataset_dir), args.epochs, Path(args.model_path), Path(args.labels_path))


if __name__ == "__main__":
    main()
