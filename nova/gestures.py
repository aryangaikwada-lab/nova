"""NOVA adapter for the LSTM based gesture control hub."""

from __future__ import annotations

import sys
import threading
import math
from dataclasses import dataclass
from typing import Sequence
from typing import Callable

from nova.config import BASE_DIR

_RUNTIME_DIR = BASE_DIR / "gesture_control"
if str(_RUNTIME_DIR) not in sys.path:
    sys.path.insert(0, str(_RUNTIME_DIR))


@dataclass(frozen=True)
class Point2D:
    x: float
    y: float


def _dist(a: Point2D, b: Point2D) -> float:
    return math.hypot(a.x - b.x, a.y - b.y)


def finger_states(landmarks: Sequence[Point2D]) -> dict[str, bool]:
    if len(landmarks) < 21:
        return {name: False for name in ("index", "middle", "ring", "pinky")}
    wrist = landmarks[0]
    joints = (("index", 8, 6), ("middle", 12, 10), ("ring", 16, 14), ("pinky", 20, 18))
    return {name: _dist(wrist, landmarks[tip]) > _dist(wrist, landmarks[pip]) * 1.12 for name, tip, pip in joints}


def classify_gesture(landmarks: Sequence[Point2D], pinch_ratio: float = 0.32) -> str:
    """Keep NOVA's former rule classifier available for API compatibility."""
    if len(landmarks) < 21:
        return "NONE"
    palm_scale = max(0.05, _dist(landmarks[0], landmarks[9]))
    fingers = finger_states(landmarks)
    if _dist(landmarks[4], landmarks[8]) / palm_scale < pinch_ratio:
        return "PINCH_GRAB"
    if _dist(landmarks[4], landmarks[12]) / palm_scale < pinch_ratio:
        return "PINCH_CLICK"
    count = sum(fingers.values())
    if count == 0:
        return "FIST_MINIMIZE"
    if fingers["index"] and fingers["middle"] and not fingers["ring"] and not fingers["pinky"]:
        return "PEACE_MAXIMIZE"
    if count == 4:
        return "OPEN_PALM"
    if fingers["index"] and not fingers["middle"] and not fingers["ring"]:
        return "POINT_MOVE"
    return "IDLE"


class GestureController:
    """Run the gesture hub in a worker while retaining NOVA's start/stop API."""

    def __init__(
        self,
        camera_index: int = 0,
        show_preview: bool = True,
        on_status: Callable[[str], None] | None = None,
        on_error: Callable[[str], None] | None = None,
    ) -> None:
        self.camera_index = camera_index
        self.show_preview = show_preview  # The gesture hub always shows its HUD.
        self.on_status = on_status
        self.on_error = on_error
        self._thread: threading.Thread | None = None
        self._engine = None
        self._smoothed_landmarks: list[Point2D] | None = None
        self._startup_ready = threading.Event()
        self._startup_error: str | None = None

    def _smooth_landmarks(self, points: Sequence[Point2D]) -> list[Point2D]:
        if self._smoothed_landmarks is None or len(self._smoothed_landmarks) != len(points):
            self._smoothed_landmarks = list(points)
        else:
            self._smoothed_landmarks = [
                Point2D(old.x + (new.x - old.x) * 0.68, old.y + (new.y - old.y) * 0.68)
                for old, new in zip(self._smoothed_landmarks, points)
            ]
        return self._smoothed_landmarks

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    @staticmethod
    def is_supported() -> tuple[bool, str]:
        try:
            import cv2  # noqa: F401
            import mediapipe  # noqa: F401
            import torch  # noqa: F401
        except ImportError as exc:
            return False, f"Gesture control dependency is missing: {exc}. Install NOVA requirements."
        model = BASE_DIR / "gesture_control" / "models" / "gesture_lstm_best.pth"
        if not model.is_file():
            return False, f"Gesture model was not found: {model}"
        return True, "OK"

    def start(self) -> tuple[bool, str]:
        if self.is_running:
            return True, "Gesture control is already running."
        ok, message = self.is_supported()
        if not ok:
            if self.on_error:
                self.on_error(message)
            return False, message
        try:
            from src.app import GestureControlApp

            self._engine = GestureControlApp(cam_idx=self.camera_index)
            self._engine._stop_requested = False
            self._startup_ready.clear()
            self._startup_error = None
            self._engine._runtime_ready_event = self._startup_ready
            self._thread = threading.Thread(
                target=self._run, name="NovaGestureHub", daemon=True
            )
            self._thread.start()
        except Exception as exc:
            message = f"Could not start gesture control: {exc}"
            if self.on_error:
                self.on_error(message)
            return False, message
        if not self._startup_ready.wait(timeout=15):
            self._startup_error = "Gesture startup timed out before the camera became ready."
            if self._engine is not None:
                self._engine._stop_requested = True
            if self._thread:
                self._thread.join(timeout=2.0)
            if self.on_error:
                self.on_error(self._startup_error)
            return False, self._startup_error
        if self._startup_error:
            return False, f"Could not start gesture control: {self._startup_error}"
        message = (
            "Gesture control started. The HUD shows controls for gesture, mouse, and volume modes. "
            "Hold OK to enter mouse mode; hold STOP to return."
        )
        if self.on_status:
            self.on_status(message)
        return True, message

    def _run(self) -> None:
        try:
            self._engine.run()
        except Exception as exc:
            self._startup_error = str(exc)
            self._startup_ready.set()
            if self.on_error:
                self.on_error(f"Gesture control stopped: {exc}")
        finally:
            if not self._startup_ready.is_set():
                self._startup_error = "Gesture runtime exited before the camera became ready."
                self._startup_ready.set()
            self._engine = None
            if self.on_status:
                self.on_status("Gesture control stopped.")

    def stop(self) -> None:
        engine = self._engine
        if engine is not None:
            engine._stop_requested = True
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=3.0)
