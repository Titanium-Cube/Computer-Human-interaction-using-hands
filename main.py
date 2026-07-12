"""Run the live hand gesture controller."""

from __future__ import annotations

import argparse
from collections import deque

import cv2

from actions import ActionController
from predict import GesturePredictor, draw_landmarks


def parse_args():
    parser = argparse.ArgumentParser(description="Real-time hand gesture control.")
    parser.add_argument("--camera", type=int, default=0, help="Webcam index.")
    parser.add_argument("--threshold", type=float, default=0.85, help="Confidence threshold.")
    parser.add_argument("--stable-frames", type=int, default=4, help="Matching frames before triggering.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cap = cv2.VideoCapture(args.camera)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    if not cap.isOpened():
        raise RuntimeError("Could not open webcam.")

    predictor = GesturePredictor()
    action_controller = ActionController()
    gesture_history = deque(maxlen=args.stable_frames)
    last_action_text = "No action"

    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            break

        frame = cv2.flip(frame, 1)
        gesture, confidence, bbox, hand_landmarks, _, _ = predictor.predict(frame)

        if gesture and confidence >= args.threshold:
            gesture_history.append(gesture)
            if len(gesture_history) == args.stable_frames and len(set(gesture_history)) == 1:
                result = action_controller.execute(gesture)
                if result not in {"cooldown", "no_action"}:
                    last_action_text = result
                    gesture_history.clear()
        else:
            gesture_history.clear()

        if bbox:
            x_min, y_min, x_max, y_max = bbox
            cv2.rectangle(frame, (x_min, y_min), (x_max, y_max), (0, 255, 0), 2)
            draw_landmarks(frame, hand_landmarks)

        label = gesture if gesture else "No hand"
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
            f"Last action: {last_action_text}",
            (10, 100),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
        )
        cv2.putText(
            frame,
            "Press Q to quit",
            (10, 135),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
        )

        cv2.imshow("Hand Gesture Control", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    predictor.close()
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
