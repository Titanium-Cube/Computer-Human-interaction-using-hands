"""Compatibility helpers for current MediaPipe Tasks hand tracking."""

from __future__ import annotations

from pathlib import Path
from urllib.request import urlretrieve

import mediapipe as mp

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)
DEFAULT_TASK_MODEL_PATH = Path("hand_landmarker.task")


def ensure_hand_task_model(model_path: Path = DEFAULT_TASK_MODEL_PATH) -> Path:
    model_path = Path(model_path)
    if model_path.exists():
        return model_path

    model_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading MediaPipe hand landmarker model to {model_path} ...")
    urlretrieve(MODEL_URL, model_path)
    return model_path


def create_hand_landmarker(
    model_path: Path = DEFAULT_TASK_MODEL_PATH,
    num_hands: int = 1,
    min_detection_confidence: float = 0.6,
    min_presence_confidence: float = 0.6,
    min_tracking_confidence: float = 0.6,
):
    model_path = ensure_hand_task_model(model_path)

    base_options = mp.tasks.BaseOptions(model_asset_path=str(model_path))
    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=base_options,
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_hands=num_hands,
        min_hand_detection_confidence=min_detection_confidence,
        min_hand_presence_confidence=min_presence_confidence,
        min_tracking_confidence=min_tracking_confidence,
    )
    return mp.tasks.vision.HandLandmarker.create_from_options(options)
