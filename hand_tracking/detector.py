"""MediaPipe HandLandmarker wrapper for real-time 21-landmark hand tracking."""

from __future__ import annotations

import math
import sys
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

# Guard against broken optional TensorFlow installs on Python 3.13 when MediaPipe
# imports optional doc_controls (which only catches ModuleNotFoundError).
if "tensorflow" not in sys.modules:
    try:
        import tensorflow  # noqa: F401
    except Exception:
        sys.modules["tensorflow"] = None  # type: ignore[assignment]
        sys.modules["tensorflow.tools"] = None  # type: ignore[assignment]
        sys.modules["tensorflow.tools.docs"] = None  # type: ignore[assignment]

import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)
DEFAULT_MODEL_PATH = (
    Path(__file__).resolve().parent.parent / "assets" / "models" / "hand_landmarker.task"
)

# Standard 21-landmark hand skeleton edges
HAND_CONNECTIONS: tuple[tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 4),        # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),        # Index
    (5, 9), (9, 10), (10, 11), (11, 12),   # Middle
    (9, 13), (13, 14), (14, 15), (15, 16), # Ring
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),  # Pinky & palm
)


@dataclass
class HandData:
    """Tracked landmarks and helper measurements for a single detected hand."""

    hand_key: str
    label: str
    score: float
    landmarks_px: list[tuple[int, int]]
    landmarks_norm: list[tuple[float, float, float]]

    @property
    def wrist(self) -> tuple[int, int]:
        return self.landmarks_px[0]

    @property
    def thumb_tip(self) -> tuple[int, int]:
        return self.landmarks_px[4]

    @property
    def index_tip(self) -> tuple[int, int]:
        return self.landmarks_px[8]

    @property
    def middle_tip(self) -> tuple[int, int]:
        return self.landmarks_px[12]

    @property
    def ring_tip(self) -> tuple[int, int]:
        return self.landmarks_px[16]

    @property
    def pinky_tip(self) -> tuple[int, int]:
        return self.landmarks_px[20]

    @property
    def palm_scale(self) -> float:
        """Distance from wrist (0) to middle MCP (9), used for scale-invariant gestures."""
        w = self.landmarks_px[0]
        m = self.landmarks_px[9]
        return max(20.0, math.hypot(m[0] - w[0], m[1] - w[1]))


def ensure_hand_model(model_path: Path = DEFAULT_MODEL_PATH) -> Path:
    """Ensure the MediaPipe hand_landmarker.task model exists locally."""
    if model_path.exists() and model_path.stat().st_size > 100_000:
        return model_path
    model_path.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(MODEL_URL, str(model_path))
    return model_path


class HandDetector:
    """Real-time hand landmark detector backed by MediaPipe HandLandmarker."""

    def __init__(
        self,
        model_path: Path | str | None = None,
        max_num_hands: int = 2,
        min_detection_confidence: float = 0.55,
        min_presence_confidence: float = 0.55,
        min_tracking_confidence: float = 0.55,
    ) -> None:
        resolved_path = Path(model_path) if model_path else DEFAULT_MODEL_PATH
        ensure_hand_model(resolved_path)

        options = mp_vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(resolved_path)),
            running_mode=mp_vision.RunningMode.VIDEO,
            num_hands=max_num_hands,
            min_hand_detection_confidence=min_detection_confidence,
            min_hand_presence_confidence=min_presence_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self._landmarker = mp_vision.HandLandmarker.create_from_options(options)
        self._start_ns = time.monotonic_ns()
        self._last_ts_ms = -1

    def detect(self, frame_bgr: np.ndarray) -> list[HandData]:
        """Detect hands in a BGR frame and return pixel + normalized landmarks."""
        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        ts_ms = (time.monotonic_ns() - self._start_ns) // 1_000_000
        if ts_ms <= self._last_ts_ms:
            ts_ms = self._last_ts_ms + 1
        self._last_ts_ms = ts_ms

        result = self._landmarker.detect_for_video(mp_image, ts_ms)
        hands: list[HandData] = []
        used_keys: set[str] = set()

        for idx, lm_list in enumerate(result.hand_landmarks):
            label = "Hand"
            score = 1.0
            if idx < len(result.handedness) and result.handedness[idx]:
                cat = result.handedness[idx][0]
                label = cat.category_name or "Hand"
                score = float(cat.score)

            hand_key = label
            if hand_key in used_keys:
                hand_key = f"{label}_{idx}"
            used_keys.add(hand_key)

            landmarks_px = [
                (int(round(lm.x * w)), int(round(lm.y * h))) for lm in lm_list
            ]
            landmarks_norm = [(float(lm.x), float(lm.y), float(lm.z)) for lm in lm_list]

            hands.append(
                HandData(
                    hand_key=hand_key,
                    label=label,
                    score=score,
                    landmarks_px=landmarks_px,
                    landmarks_norm=landmarks_norm,
                )
            )

        return hands

    def close(self) -> None:
        self._landmarker.close()

    def __enter__(self) -> "HandDetector":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
