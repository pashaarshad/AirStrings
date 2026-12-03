"""Full-camera HUD, hand landmark visualization, and interactive toolbar."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from hand_tracking.detector import HAND_CONNECTIONS, HandData
from hand_tracking.gestures import DraftString, HandInteractionState
from instrument.notes import frequency_from_length, note_color
from instrument.strings import VirtualString

from .animations import ParticleSystem, draw_draft_string, draw_vibrating_string


@dataclass
class HUDButton:
    """Clickable on-screen HUD control button."""

    action: str
    label: str
    rect: tuple[int, int, int, int] = (0, 0, 0, 0)  # x1, y1, x2, y2
    active: bool = False

    def contains(self, x: float, y: float) -> bool:
        x1, y1, x2, y2 = self.rect
        return x1 <= x <= x2 and y1 <= y <= y2


class Renderer:
    """Renders strings, hands, particles, and interactive controls onto webcam frames."""

    def __init__(self) -> None:
        self.buttons: list[HUDButton] = [
            HUDButton("instrument", "1-4 Inst"),
            HUDButton("scale", "S Scale"),
            HUDButton("guitar", "G Guitar"),
            HUDButton("harp", "H Harp"),
            HUDButton("strum", "F Multi"),
            HUDButton("undo", "Z Undo"),
            HUDButton("clear", "C Clear"),
            HUDButton("landmarks", "L Hands"),
            HUDButton("help", "? Help"),
            HUDButton("quit", "Q Quit"),
        ]
        self.hovered_action: str | None = None

    def hit_test_button(self, x: float, y: float) -> str | None:
        for btn in self.buttons:
            if btn.contains(x, y):
                return btn.action
        return None

    def render(
        self,
        frame: np.ndarray,
        strings: list[VirtualString],
        hands: list[HandData],
        hand_states: dict[str, HandInteractionState],
        drafts: list[DraftString],
        particles: ParticleSystem,
        instrument: str,
        scale_name: str,
        volume: float,
        fps: float,
        show_landmarks: bool,
        multi_finger_strum: bool,
        show_help: bool,
        audio_ok: bool,
        min_string_length_px: float = 48.0,
    ) -> np.ndarray:
        """Compose all visual layers onto a copy/in-place frame."""
        h, w = frame.shape[:2]
        frame_diag = float(np.hypot(w, h))

        # 1. Draw existing virtual strings
        for s in strings:
            draw_vibrating_string(frame, s)

        # 2. Draw live pinch-and-drag previews
        for d in drafts:
            freq, note, _ = frequency_from_length(d.length, frame_diag, scale_name)
            col = note_color(freq)
            draw_draft_string(
                frame,
                d.start_pos,
                d.end_pos,
                note,
                freq,
                col,
                is_valid=d.length >= min_string_length_px,
            )

        # 3. Particles
        particles.draw(frame)

        # 4. Hands, fingertip trails, and pinch/pluck cursors
        self._draw_hands(frame, hands, hand_states, show_landmarks, multi_finger_strum)

        # 5. Empty-stage prompt
        if not strings and not drafts:
            self._draw_empty_prompt(frame)

        # 6. Top status bar & bottom toolbar
        self._draw_top_bar(frame, instrument, scale_name, len(strings), volume, fps, audio_ok)
        self._draw_bottom_toolbar(frame, show_landmarks, multi_finger_strum, show_help)

        # 7. Optional help card
        if show_help:
            self._draw_help_overlay(frame)

        return frame

    def _draw_hands(
        self,
        frame: np.ndarray,
        hands: list[HandData],
        hand_states: dict[str, HandInteractionState],
        show_landmarks: bool,
        multi_finger_strum: bool,
    ) -> None:
        pluck_indices = (8, 12, 16) if multi_finger_strum else (8,)

        for hand in hands:
            state = hand_states.get(hand.hand_key)
            pts = hand.landmarks_px

            if show_landmarks:
                for a, b in HAND_CONNECTIONS:
                    cv2.line(frame, pts[a], pts[b], (130, 210, 255), 1, cv2.LINE_AA)
                for idx, pt in enumerate(pts):
                    r = 4 if idx in (4, 8, 12, 16, 20) else 2
                    col = (255, 235, 130) if idx in (4, 8) else (190, 235, 255)
                    cv2.circle(frame, pt, r, col, -1, cv2.LINE_AA)

            if state is None:
                continue

            # Fingertip motion trails + pluck cursor rings
            for f_idx in pluck_indices:
                trail = state.trails.get(f_idx, [])
                for i in range(1, len(trail)):
                    alpha = i / len(trail)
                    col = (int(90 * alpha), int(235 * alpha), int(255 * alpha))
                    cv2.line(frame, trail[i - 1], trail[i], col, max(1, int(3 * alpha)), cv2.LINE_AA)

                cx, cy = pts[f_idx]
                ring_col = (0, 255, 220) if not state.is_dragging else (255, 200, 70)
                cv2.circle(frame, (cx, cy), 10, ring_col, 2, cv2.LINE_AA)

            # Pinch indicator between thumb & index
            px, py = int(round(state.pinch_pos[0])), int(round(state.pinch_pos[1]))
            if state.is_pinching:
                cv2.circle(frame, (px, py), 12, (70, 240, 255), -1, cv2.LINE_AA)
                cv2.circle(frame, (px, py), 16, (255, 255, 255), 2, cv2.LINE_AA)
            else:
                # Subtle feedback line between thumb & index when close to pinching
                if state.pinch_ratio < 0.72:
                    cv2.line(frame, hand.thumb_tip, hand.index_tip, (120, 230, 255), 1, cv2.LINE_AA)

    def _draw_empty_prompt(self, frame: np.ndarray) -> None:
        h, w = frame.shape[:2]
        msg1 = "Pinch Thumb + Index and DRAG to draw a musical string (Tar)"
        msg2 = "Release to place string, then sweep your index finger across it to play!  (Or press G / H)"
        (w1, _), _ = cv2.getTextSize(msg1, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
        (w2, _), _ = cv2.getTextSize(msg2, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        box_w = max(w1, w2) + 44
        x1 = max(16, (w - box_w) // 2)
        x2 = min(w - 16, x1 + box_w)
        y1 = h // 2 - 42
        y2 = h // 2 + 34

        overlay = frame[y1:y2, x1:x2].copy()
        cv2.rectangle(overlay, (0, 0), (x2 - x1, y2 - y1), (14, 18, 28), -1)
        cv2.addWeighted(overlay, 0.72, frame[y1:y2, x1:x2], 0.28, 0, frame[y1:y2, x1:x2])
        cv2.rectangle(frame, (x1, y1), (x2, y2), (80, 210, 255), 1)

        cv2.putText(
            frame, msg1, ((w - w1) // 2, y1 + 30),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (250, 252, 255), 2, cv2.LINE_AA,
        )
        cv2.putText(
            frame, msg2, ((w - w2) // 2, y1 + 58),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 225, 255), 1, cv2.LINE_AA,
        )

    def _draw_top_bar(
        self,
        frame: np.ndarray,
        instrument: str,
        scale_name: str,
        string_count: int,
        volume: float,
        fps: float,
        audio_ok: bool,
    ) -> None:
        h, w = frame.shape[:2]
        bar_h = 46
        roi = frame[0:bar_h, 0:w]
        dark = np.full_like(roi, (14, 17, 24))
        cv2.addWeighted(dark, 0.75, roi, 0.25, 0, roi)
        cv2.line(frame, (0, bar_h), (w, bar_h), (55, 75, 105), 1)

        cv2.putText(
            frame, "AirStrings", (16, 30),
            cv2.FONT_HERSHEY_SIMPLEX, 0.72, (90, 235, 255), 2, cv2.LINE_AA,
        )

        status = (
            f"Inst: {instrument}   |   Scale: {scale_name}   |   "
            f"Strings: {string_count}   |   Vol: {int(round(volume * 100))}%"
        )
        if not audio_ok:
            status += " (Audio Unavailable)"
        cv2.putText(
            frame, status, (165, 29),
            cv2.FONT_HERSHEY_SIMPLEX, 0.50, (235, 240, 248), 1, cv2.LINE_AA,
        )

        fps_txt = f"{int(round(fps))} FPS"
        (fw, _), _ = cv2.getTextSize(fps_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.putText(
            frame, fps_txt, (w - fw - 16, 29),
            cv2.FONT_HERSHEY_SIMPLEX, 0.50, (140, 245, 175), 1, cv2.LINE_AA,
        )

    def _draw_bottom_toolbar(
        self,
        frame: np.ndarray,
        show_landmarks: bool,
        multi_finger_strum: bool,
        show_help: bool,
    ) -> None:
        h, w = frame.shape[:2]
        bar_h = 46
        y1 = h - bar_h
        roi = frame[y1:h, 0:w]
        dark = np.full_like(roi, (14, 17, 24))
        cv2.addWeighted(dark, 0.76, roi, 0.24, 0, roi)
        cv2.line(frame, (0, y1), (w, y1), (55, 75, 105), 1)

        for btn in self.buttons:
            if btn.action == "landmarks":
                btn.active = show_landmarks
            elif btn.action == "strum":
                btn.active = multi_finger_strum
            elif btn.action == "help":
                btn.active = show_help
            else:
                btn.active = False

        n = len(self.buttons)
        pad_x = 12
        gap = 8
        usable_w = w - 2 * pad_x - gap * (n - 1)
        btn_w = max(72, usable_w // n)
        x = pad_x
        by1 = y1 + 8
        by2 = h - 8

        for btn in self.buttons:
            bx1 = x
            bx2 = min(w - pad_x, bx1 + btn_w)
            btn.rect = (bx1, by1, bx2, by2)
            is_hover = self.hovered_action == btn.action

            fill = (45, 95, 130) if btn.active else ((45, 52, 68) if is_hover else (28, 33, 44))
            border = (110, 240, 255) if (btn.active or is_hover) else (75, 88, 110)

            cv2.rectangle(frame, (bx1, by1), (bx2, by2), fill, -1)
            cv2.rectangle(frame, (bx1, by1), (bx2, by2), border, 1)

            (tw, th), _ = cv2.getTextSize(btn.label, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
            tx = bx1 + max(4, (bx2 - bx1 - tw) // 2)
            ty = by1 + (by2 - by1 + th) // 2
            cv2.putText(
                frame, btn.label, (tx, ty),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (242, 246, 255), 1, cv2.LINE_AA,
            )
            x += btn_w + gap

    def _draw_help_overlay(self, frame: np.ndarray) -> None:
        h, w = frame.shape[:2]
        lines = [
            "AirStrings - Gestures & Controls",
            "",
            "HAND GESTURES:",
            "  * Pinch Thumb + Index & Drag -> Draw a virtual string (Tar)",
            "  * Release Pinch              -> Place string (length = pitch!)",
            "  * Sweep Index Finger         -> Pluck / Strum any string",
            "  * Pinch on Toolbar Button    -> Trigger button hands-free",
            "",
            "KEYBOARD & MOUSE:",
            "  1-4 : Acoustic Guitar / Harp / Electric / Sitar (Tar)",
            "  S   : Cycle Scale (Pentatonic, Major, Minor, Raga, Guitar, Chromatic, Physics)",
            "  G/H : Load 6-string Guitar or 8-string Harp preset",
            "  F   : Toggle Multi-Finger Harp Strum (Index + Middle + Ring)",
            "  +/- : Adjust Volume   |   [ / ] : Adjust String Tension",
            "  Z   : Undo Last String   |   C : Clear All   |   L : Toggle Hand Skeleton",
            "  Q   : Quit (or Esc)",
        ]
        box_w = min(w - 60, 740)
        box_h = 34 + len(lines) * 24
        x1 = (w - box_w) // 2
        y1 = max(56, (h - box_h) // 2)
        x2 = x1 + box_w
        y2 = min(h - 56, y1 + box_h)

        roi = frame[y1:y2, x1:x2]
        dark = np.full_like(roi, (14, 18, 28))
        cv2.addWeighted(dark, 0.86, roi, 0.14, 0, roi)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (90, 230, 255), 2)

        for idx, line in enumerate(lines):
            y = y1 + 28 + idx * 24
            if y >= y2 - 8:
                break
            is_header = idx == 0 or line.endswith(":")
            col = (95, 235, 255) if is_header else (232, 238, 248)
            scale = 0.62 if idx == 0 else 0.48
            weight = 2 if idx == 0 else 1
            cv2.putText(
                frame, line, (x1 + 20, y),
                cv2.FONT_HERSHEY_SIMPLEX, scale, col, weight, cv2.LINE_AA,
            )
