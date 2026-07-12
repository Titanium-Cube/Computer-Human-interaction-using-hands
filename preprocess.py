"""Resize and standardize raw gesture images into a training-ready dataset."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

GESTURES = [
    "thumbs_up",
    "thumbs_down",
    "fist",
    "right",
    "left",
    "palm",
    "victory",
    "pinkie",
]

RAW_DIR = Path("dataset/raw")
PROCESSED_DIR = Path("dataset/processed")
IMG_SIZE = 128


def preprocess_image(image_path: Path):
    image = cv2.imread(str(image_path))
    if image is None:
        return None

    image = cv2.resize(image, (IMG_SIZE, IMG_SIZE))
    image = cv2.GaussianBlur(image, (3, 3), 0)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return image


def save_processed_image(image: np.ndarray, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    image_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(output_path), image_bgr)


def process_dataset(raw_dir: Path, processed_dir: Path) -> None:
    total_processed = 0

    for gesture in GESTURES:
        input_dir = raw_dir / gesture
        output_dir = processed_dir / gesture
        output_dir.mkdir(parents=True, exist_ok=True)

        if not input_dir.exists():
            print(f"Skipping missing folder: {input_dir}")
            continue

        for image_path in input_dir.glob("*"):
            if image_path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue

            processed_image = preprocess_image(image_path)
            if processed_image is None:
                print(f"Could not read: {image_path}")
                continue

            save_processed_image(processed_image, output_dir / image_path.name)
            total_processed += 1

        print(f"Processed {gesture} -> {output_dir}")

    print(f"Total processed images: {total_processed}")


def parse_args():
    parser = argparse.ArgumentParser(description="Preprocess gesture dataset.")
    parser.add_argument("--raw-dir", default=str(RAW_DIR), help="Input raw dataset directory.")
    parser.add_argument("--processed-dir", default=str(PROCESSED_DIR), help="Output processed dataset directory.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    process_dataset(Path(args.raw_dir), Path(args.processed_dir))


if __name__ == "__main__":
    main()
