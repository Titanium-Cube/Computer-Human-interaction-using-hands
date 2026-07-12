"""Capture hand gesture images from a webcam and save them by label."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import mediapipe as mp

from mediapipe_compat import create_hand_landmarker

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

DATASET_DIR = Path("dataset/raw")
IMG_SIZE = 224
LANDMARK_CONNECTIONS = mp.tasks.vision.HandLandmarksConnections.HAND_CONNECTIONS


def create_dataset_folders(base_dir: Path) -> None:
    for gesture in GESTURES:
        (base_dir / gesture).mkdir(parents=True, exist_ok=True)


def get_next_index(gesture_dir: Path) -> int:
    image_count = sum(1 for path in gesture_dir.glob("*.jpg"))
    return image_count + 1


def extract_hand_roi(frame, hand_landmarks, margin: int = 30):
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
    return roi, (x_min, y_min, x_max, y_max)


def draw_landmarks(frame, hand_landmarks) -> None:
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


def run_capture(gesture: str, output_dir: Path, target_samples: int, camera_index: int) -> None:
    gesture_dir = output_dir / gesture
    gesture_dir.mkdir(parents=True, exist_ok=True)
    image_index = get_next_index(gesture_dir)

    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError("Could not open the webcam.")

    saved_count = 0
    last_save_time = 0.0

    hand_tracker = create_hand_landmarker()
    try:
        while cap.isOpened() and saved_count < target_samples:
            success, frame = cap.read()
            if not success:
                break

            frame = cv2.flip(frame, 1)
            display_frame = frame.copy()
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
            timestamp_ms = int(time.time() * 1000)
            results = hand_tracker.detect_for_video(mp_image, timestamp_ms)

            hand_roi = None
            if results.hand_landmarks:
                hand_landmarks = results.hand_landmarks[0]
                draw_landmarks(display_frame, hand_landmarks)
                hand_roi, bbox = extract_hand_roi(frame, hand_landmarks)
                if bbox:
                    x_min, y_min, x_max, y_max = bbox
                    cv2.rectangle(display_frame, (x_min, y_min), (x_max, y_max), (0, 255, 0), 2)

            cv2.putText(
                display_frame,
                f"Gesture: {gesture}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 255),
                2,
            )
            cv2.putText(
                display_frame,
                f"Saved: {saved_count}/{target_samples}",
                (10, 65),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 255),
                2,
            )
            cv2.putText(
                display_frame,
                "Press SPACE to save, Q to quit",
                (10, 100),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
            )

            cv2.imshow("Gesture Data Collection", display_frame)
            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break

            if key == 32 and hand_roi is not None:
                now = time.time()
                if now - last_save_time >= 0.2:
                    file_path = gesture_dir / f"{gesture}_{image_index:04d}.jpg"
                    cv2.imwrite(str(file_path), hand_roi)
                    saved_count += 1
                    image_index += 1
                    last_save_time = now

    finally:
        hand_tracker.close()
        cap.release()
        cv2.destroyAllWindows()


def prompt_for_gesture() -> str:
    print("Select a gesture to capture:")
    for index, gesture in enumerate(GESTURES, start=1):
        print(f"  {index}. {gesture}")

    while True:
        choice = input("Enter gesture name or number: ").strip().lower()
        if choice in GESTURES:
            return choice
        if choice.isdigit():
            selected_index = int(choice) - 1
            if 0 <= selected_index < len(GESTURES):
                return GESTURES[selected_index]
        print("Invalid choice. Please enter a valid gesture name or number.")


def parse_args():
    parser = argparse.ArgumentParser(description="Collect gesture images from webcam.")
    parser.add_argument("--gesture", choices=GESTURES, help="Gesture label to capture.")
    parser.add_argument("--samples", type=int, default=200, help="Number of samples to capture.")
    parser.add_argument("--camera", type=int, default=0, help="Webcam index.")
    parser.add_argument("--output-dir", default=str(DATASET_DIR), help="Directory to save images.")
    args = parser.parse_args()
    if not args.gesture:
        args.gesture = prompt_for_gesture()
    return args


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    create_dataset_folders(output_dir)
    run_capture(args.gesture, output_dir, args.samples, args.camera)


if __name__ == "__main__":
    main()
