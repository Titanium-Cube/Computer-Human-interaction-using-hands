"""Evaluate the saved gesture classifier on the processed dataset."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow import keras

DATASET_DIR = Path("dataset/processed")
MODEL_PATH = Path("gesture_model.h5")
LABELS_PATH = Path("gesture_labels.json")
IMG_SIZE = (128, 128)
VALIDATION_SPLIT = 0.2
SEED = 42
IMAGE_FORMATS = (".bmp", ".gif", ".jpeg", ".jpg", ".png")


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate the gesture recognition model.")
    parser.add_argument("--dataset-dir", default=str(DATASET_DIR), help="Processed dataset directory.")
    parser.add_argument("--model-path", default=str(MODEL_PATH), help="Path to the trained model.")
    parser.add_argument("--labels-path", default=str(LABELS_PATH), help="Path to the saved gesture labels.")
    parser.add_argument("--image-size", type=int, default=IMG_SIZE[0], help="Square input size used by the model.")
    parser.add_argument("--validation-split", type=float, default=VALIDATION_SPLIT, help="Validation split fraction.")
    parser.add_argument(
        "--subset",
        choices=("training", "validation", "all"),
        default="validation",
        help="Dataset subset to evaluate.",
    )
    parser.add_argument("--seed", type=int, default=SEED, help="Shuffle seed used during training.")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size for inference.")
    return parser.parse_args()


def collect_dataset_samples(dataset_dir: Path, class_names: list[str]) -> tuple[np.ndarray, np.ndarray]:
    file_paths: list[str] = []
    labels: list[int] = []
    class_indices = {label: index for index, label in enumerate(class_names)}

    for label in class_names:
        class_dir = dataset_dir / label
        if not class_dir.exists():
            raise FileNotFoundError(f"Missing class directory: {class_dir}")

        for root, _, files in sorted(os.walk(class_dir), key=lambda item: item[0]):
            for file_name in sorted(files):
                if file_name.lower().endswith(IMAGE_FORMATS):
                    file_paths.append(str(Path(root) / file_name))
                    labels.append(class_indices[label])

    if not file_paths:
        raise ValueError(f"No images found in {dataset_dir}")

    return np.array(file_paths, dtype=object), np.array(labels, dtype=np.int32)


def apply_split(
    file_paths: np.ndarray,
    labels: np.ndarray,
    validation_split: float,
    subset: str,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    if subset == "all":
        return file_paths, labels

    shuffled_paths = file_paths.copy()
    shuffled_labels = labels.copy()

    rng = np.random.RandomState(seed)
    rng.shuffle(shuffled_paths)
    rng = np.random.RandomState(seed)
    rng.shuffle(shuffled_labels)

    validation_count = int(validation_split * len(shuffled_paths))
    if validation_count == 0:
        raise ValueError("Validation split is too small for the current dataset size.")

    if subset == "training":
        return shuffled_paths[:-validation_count], shuffled_labels[:-validation_count]

    return shuffled_paths[-validation_count:], shuffled_labels[-validation_count:]


def load_images(file_paths: np.ndarray, image_size: tuple[int, int]) -> np.ndarray:
    images = []
    for file_path in file_paths:
        image = keras.utils.load_img(file_path, target_size=image_size)
        images.append(keras.utils.img_to_array(image))
    return np.stack(images, axis=0)


def compute_metrics(true_labels: np.ndarray, predicted_labels: np.ndarray, class_names: list[str]) -> dict:
    confusion_matrix = tf.math.confusion_matrix(
        true_labels,
        predicted_labels,
        num_classes=len(class_names),
    ).numpy()

    tp = np.diag(confusion_matrix).astype(float)
    fp = confusion_matrix.sum(axis=0) - tp
    fn = confusion_matrix.sum(axis=1) - tp
    support = confusion_matrix.sum(axis=1)

    precision = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) != 0)
    recall = np.divide(tp, tp + fn, out=np.zeros_like(tp), where=(tp + fn) != 0)
    f1 = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros_like(tp),
        where=(precision + recall) != 0,
    )

    return {
        "accuracy": float((predicted_labels == true_labels).mean()),
        "macro_precision": float(precision.mean()),
        "macro_recall": float(recall.mean()),
        "macro_f1": float(f1.mean()),
        "weighted_precision": float(np.average(precision, weights=support)),
        "weighted_recall": float(np.average(recall, weights=support)),
        "weighted_f1": float(np.average(f1, weights=support)),
        "per_class": [
            {
                "label": class_names[index],
                "precision": float(precision[index]),
                "recall": float(recall[index]),
                "f1": float(f1[index]),
                "support": int(support[index]),
            }
            for index in range(len(class_names))
        ],
        "confusion_matrix": confusion_matrix.tolist(),
    }


def evaluate(
    dataset_dir: Path,
    model_path: Path,
    labels_path: Path,
    image_size: tuple[int, int],
    validation_split: float,
    subset: str,
    seed: int,
    batch_size: int,
) -> dict:
    class_names = json.loads(labels_path.read_text(encoding="utf-8"))
    file_paths, labels = collect_dataset_samples(dataset_dir, class_names)
    selected_paths, selected_labels = apply_split(file_paths, labels, validation_split, subset, seed)

    if len(selected_paths) == 0:
        raise ValueError(f"No samples available for subset '{subset}'.")

    images = load_images(selected_paths, image_size)
    model = keras.models.load_model(model_path)
    evaluation = model.evaluate(images, selected_labels, batch_size=batch_size, verbose=0, return_dict=True)
    predictions = model.predict(images, batch_size=batch_size, verbose=0)
    predicted_labels = np.argmax(predictions, axis=1)

    metrics = compute_metrics(selected_labels, predicted_labels, class_names)
    metrics.update(
        {
            "dataset_dir": str(dataset_dir),
            "model_path": str(model_path),
            "labels_path": str(labels_path),
            "subset": subset,
            "seed": seed,
            "validation_split": validation_split,
            "samples": int(len(selected_labels)),
            "loss": float(evaluation["loss"]),
        }
    )
    return metrics


def print_report(report: dict) -> None:
    print(f"Subset: {report['subset']}")
    print(f"Samples: {report['samples']}")
    print(f"Loss: {report['loss']:.4f}")
    print(f"Accuracy: {report['accuracy']:.4f}")
    print(f"Macro Precision: {report['macro_precision']:.4f}")
    print(f"Macro Recall: {report['macro_recall']:.4f}")
    print(f"Macro F1: {report['macro_f1']:.4f}")
    print(f"Weighted Precision: {report['weighted_precision']:.4f}")
    print(f"Weighted Recall: {report['weighted_recall']:.4f}")
    print(f"Weighted F1: {report['weighted_f1']:.4f}")
    print("\nPer-class metrics:")
    for metrics in report["per_class"]:
        print(
            f"  {metrics['label']:<12} "
            f"P={metrics['precision']:.4f} "
            f"R={metrics['recall']:.4f} "
            f"F1={metrics['f1']:.4f} "
            f"support={metrics['support']}"
        )

    print("\nConfusion matrix:")
    for row in report["confusion_matrix"]:
        print("  " + " ".join(f"{value:4d}" for value in row))


def main() -> None:
    args = parse_args()
    report = evaluate(
        dataset_dir=Path(args.dataset_dir),
        model_path=Path(args.model_path),
        labels_path=Path(args.labels_path),
        image_size=(args.image_size, args.image_size),
        validation_split=args.validation_split,
        subset=args.subset,
        seed=args.seed,
        batch_size=args.batch_size,
    )
    print_report(report)


if __name__ == "__main__":
    main()
