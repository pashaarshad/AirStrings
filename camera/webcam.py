"""Threaded low-latency webcam capture for AirStrings."""

from __future__ import annotations

import platform
import threading
import time
from typing import Optional

import cv2
import numpy as np


class WebcamStream:
    """Captures mirrored webcam frames on a background thread."""

    def __init__(
        self,
        device_index: int = 0,
        width: int = 1280,
        height: int = 720,
        fps: int = 60,
        mirror: bool = True,
    ) -> None:
        self.device_index = device_index
        self.requested_width = width
        self.requested_height = height
        self.requested_fps = fps
        self.mirror = mirror

        self._cap: Optional[cv2.VideoCapture] = None
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        self._running = False
        self._frame: Optional[np.ndarray] = None
        self._frame_id: int = 0
        self._opened = False

    def start(self) -> "WebcamStream":
        """Open the camera device and start background frame reading."""
        if self._running:
            return self

        backend = cv2.CAP_DSHOW if platform.system() == "Windows" else cv2.CAP_ANY
        cap = cv2.VideoCapture(self.device_index, backend)
        if not cap.isOpened() and backend != cv2.CAP_ANY:
            cap.release()
            cap = cv2.VideoCapture(self.device_index, cv2.CAP_ANY)

        if not cap.isOpened():
            cap.release()
            raise RuntimeError(
                f"Could not open webcam (device index {self.device_index}). "
                "Check camera permissions or close other apps using the webcam."
            )

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.requested_width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.requested_height)
        cap.set(cv2.CAP_PROP_FPS, self.requested_fps)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        self._cap = cap
        self._opened = True
        self._running = True

        # Grab an initial frame synchronously so dimensions are immediately valid.
        ok, frame = self._cap.read()
        if ok and frame is not None:
            if self.mirror:
                frame = cv2.flip(frame, 1)
            self._frame = frame
            self._frame_id = 1

        self._thread = threading.Thread(target=self._capture_loop, daemon=True)
        self._thread.start()
        return self

    def _capture_loop(self) -> None:
        while self._running and self._cap is not None:
            ok, frame = self._cap.read()
            if not ok or frame is None:
                time.sleep(0.005)
                continue
            if self.mirror:
                frame = cv2.flip(frame, 1)
            with self._lock:
                self._frame = frame
                self._frame_id += 1

    def read(self) -> tuple[bool, Optional[np.ndarray], int]:
        """Return (success, latest_bgr_frame_copy, frame_id)."""
        with self._lock:
            if self._frame is None:
                return False, None, self._frame_id
            return True, self._frame.copy(), self._frame_id

    @property
    def is_opened(self) -> bool:
        return self._opened and self._cap is not None and self._cap.isOpened()

    def release(self) -> None:
        """Stop capture thread and release webcam handle."""
        self._running = False
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.0)
        self._thread = None
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        self._opened = False

    def __enter__(self) -> "WebcamStream":
        return self.start()

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.release()
