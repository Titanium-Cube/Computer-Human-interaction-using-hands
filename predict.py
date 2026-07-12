"""Utilities for real-time hand gesture prediction."""

from __future__ import annotations

import json
import argparse
import time
from pathlib import Path
from typing import Optional

import cv2
import mediapipe as mp
import numpy as np
from tensorflow import keras

from mediapipe_compat import create_hand_landmarker

MODEL_PATH = Path("gesture_model.h5")
LABELS_PATH = Path("gesture_labels.json")
IMG_SIZE = 128

LANDMARK_CONNECTIONS = mp.tasks.vision.HandLandmarksConnections.HAND_CONNECTIONS


class GesturePredictor:
    def __init__(
        self,
        model_path: Path = MODEL_PATH,
        labels_path: Path = LABELS_PATH,
        hand_model_path: Path = Path("hand_landmarker.task"),
        detection_confidence: float = 0.6,
        tracking_confidence: float = 0.6,
    ) -> None:
        self.model = keras.models.load_model(model_path)
        self.class_names = json.loads(labels_path.read_text(encoding="utf-8"))
        self.hand_tracker = create_hand_landmarker(
            model_path=hand_model_path,
            num_hands=1,
            min_detection_confidence=detection_confidence,
            min_presence_confidence=detection_confidence,
            min_tracking_confidence=tracking_confidence,
        )

    @staticmethod
    def _extract_roi(frame, hand_landmarks, margin: int = 30):
        height, width, _ = frame.shape
        xs = [lm.x for lm in hand_landmarks]
        ys = [lm.y for lm in hand_landmarks]

        x_min = max(int(min(xs) * width) - margin, 0)
        y_min = max(int(min(ys) * height) - margin, 0)
        x_max = min(int(max(xs) * width) + margin, width)
        y_max = min(int(max(ys) * height) + margin, height)

        if x_max <= x_min or y_max <= y_min:
            return None, None

        roi = frame[y_min:y_max, x_min:x_max]
        if roi.size == 0:
            return None, None

        roi = cv2.resize(roi, (IMG_SIZE, IMG_SIZE))
        roi = cv2.GaussianBlur(roi, (3, 3), 0)
        roi = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)

        return roi, (x_min, y_min, x_max, y_max)

    def predict(
        self, frame
    ) -> tuple[Optional[str], float, Optional[tuple[int, int, int, int]], Optional[list], Optional[np.ndarray], list]:
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        timestamp_ms = int(time.time() * 1000)
        results = self.hand_tracker.detect_for_video(mp_image, timestamp_ms)

        if not results.hand_landmarks:
            return None, 0.0, None, None, None, []

        hand_landmarks = results.hand_landmarks[0]
        roi, bbox = self._extract_roi(frame, hand_landmarks)
        if roi is None:
            return None, 0.0, None, hand_landmarks, None, []

        roi_batch = np.expand_dims(roi.astype("float32"), axis=0)
        predictions = self.model.predict(roi_batch, verbose=0)[0]
        class_index = int(np.argmax(predictions))
        confidence = float(predictions[class_index])
        gesture = self.class_names[class_index]
        top_indices = np.argsort(predictions)[::-1][:3]
        top_predictions = [(self.class_names[index], float(predictions[index])) for index in top_indices]
        return gesture, confidence, bbox, hand_landmarks, roi, top_predictions

    def close(self) -> None:
        self.hand_tracker.close()


def draw_landmarks(frame, hand_landmarks) -> None:
    if not hand_landmarks:
        return

    height, width, _ = frame.shape
    points = []
    for landmark in hand_landmarks:
        x = int(landmark.x * width)
        y = int(landmark.y * height)
        points.append((x, y))
        cv2.circle(frame, (x, y), 3, (0, 255, 255), -1)

    for connection in LANDMARK_CONNECTIONS:
        start = points[connection.start]
        end = points[connection.end]
        cv2.line(frame, start, end, (0, 255, 0), 2)


def draw_top_predictions(frame, top_predictions: list[tuple[str, float]]) -> None:
    start_y = 140
    for index, (label, score) in enumerate(top_predictions, start=1):
        cv2.putText(
            frame,
            f"{index}. {label}: {score:.2f}",
            (10, start_y + (index - 1) * 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
        )


def parse_args():
    parser = argparse.ArgumentParser(description="Real-time gesture prediction preview.")
    parser.add_argument("--camera", type=int, default=0, help="Webcam index.")
    parser.add_argument("--threshold", type=float, default=0.60, help="Confidence threshold.")
    parser.add_argument("--model-path", default=str(MODEL_PATH), help="Path to the trained model.")
    parser.add_argument("--labels-path", default=str(LABELS_PATH), help="Path to the saved gesture labels.")
    parser.add_argument(
        "--hand-model-path",
        default="hand_landmarker.task",
        help="Path to MediaPipe Hand Landmarker task model.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cap = cv2.VideoCapture(args.camera)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    if not cap.isOpened():
        raise RuntimeError("Could not open webcam.")

    predictor = GesturePredictor(
        model_path=Path(args.model_path),
        labels_path=Path(args.labels_path),
        hand_model_path=Path(args.hand_model_path),
    )

    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            break

        frame = cv2.flip(frame, 1)
        gesture, confidence, bbox, hand_landmarks, roi, top_predictions = predictor.predict(frame)

        if bbox:
            x_min, y_min, x_max, y_max = bbox
            cv2.rectangle(frame, (x_min, y_min), (x_max, y_max), (0, 255, 0), 2)
            draw_landmarks(frame, hand_landmarks)

        label = gesture if gesture and confidence >= args.threshold else "Uncertain"
        confidence_text = f"{confidence:.2f}" if gesture else "0.00"

        cv2.putText(frame, f"Gesture: {label}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        cv2.putText(
            frame,
            f"Confidence: {confidence_text}",
            (10, 65),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2,
        )
        cv2.putText(
            frame,
            "Press Q to quit",
            (10, 100),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
        )
        if top_predictions:
            draw_top_predictions(frame, top_predictions)

        cv2.imshow("Gesture Prediction", frame)
        if roi is not None:
            roi_bgr = cv2.cvtColor(roi, cv2.COLOR_RGB2BGR)
            roi_preview = cv2.resize(roi_bgr, (220, 220))
            cv2.imshow("Classifier Input", roi_preview)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    predictor.close()
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
