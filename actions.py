"""Map recognized gestures to operating system actions."""

from __future__ import annotations

import ctypes
import time
import webbrowser
from pathlib import Path

import pyautogui

pyautogui.FAILSAFE = False


class ActionController:
    def __init__(self, cooldown: float = 1.5, screenshot_dir: str = "screenshots") -> None:
        self.cooldown = cooldown
        self.last_action_time = 0.0
        self.last_gesture = None
        self.screenshot_dir = Path(screenshot_dir)
        self.screenshot_dir.mkdir(parents=True, exist_ok=True)

    def can_trigger(self, gesture: str) -> bool:
        current_time = time.time()
        if gesture == self.last_gesture and current_time - self.last_action_time < self.cooldown:
            return False
        if current_time - self.last_action_time < self.cooldown:
            return False
        self.last_action_time = current_time
        self.last_gesture = gesture
        return True

    def execute(self, gesture: str) -> str:
        if not self.can_trigger(gesture):
            return "cooldown"

        action_map = {
            "thumbs_up": self.increase_volume,
            "thumbs_down": self.decrease_volume,
            "fist": self.play_pause_media,
            "right": self.next_track,
            "left": self.previous_track,
            "palm": self.lock_screen,
            "victory": self.take_screenshot,
            "pinkie": self.open_browser,
        }

        action = action_map.get(gesture)
        if action is None:
            return "no_action"
        return action()

    @staticmethod
    def increase_volume() -> str:
        pyautogui.press("volumeup")
        return "Volume up"

    @staticmethod
    def decrease_volume() -> str:
        pyautogui.press("volumedown")
        return "Volume down"

    @staticmethod
    def play_pause_media() -> str:
        pyautogui.press("playpause")
        return "Play/Pause"

    @staticmethod
    def next_track() -> str:
        pyautogui.press("nexttrack")
        return "Next track/slide"

    @staticmethod
    def previous_track() -> str:
        pyautogui.press("prevtrack")
        return "Previous track/slide"

    @staticmethod
    def lock_screen() -> str:
        try:
            ctypes.windll.user32.LockWorkStation()
        except AttributeError:
            pyautogui.hotkey("win", "l")
        return "Lock screen"

    def take_screenshot(self) -> str:
        filename = self.screenshot_dir / f"screenshot_{int(time.time())}.png"
        pyautogui.screenshot(str(filename))
        return f"Screenshot saved: {filename.name}"

    @staticmethod
    def open_browser() -> str:
        webbrowser.open("https://www.google.com", new=2)
        return "Opened browser"
