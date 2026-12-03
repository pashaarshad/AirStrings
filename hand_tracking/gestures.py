"""Gesture recognition for pinch-drag string creation and pluck tracking."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from .detector import HandData


@dataclass
class DraftString:
    """Live preview of a string currently being drawn via pinch-and-drag."""

    hand_key: str
    start_pos: tuple[float, float]
    end_pos: tuple[float, float]
    length: float


@dataclass
class CreateStringEvent:
    """Emitted when the user releases a pinch after dragging a valid string."""

    hand_key: str
    start_pos: tuple[float, float]
    end_pos: tuple[float, float]


@dataclass
class HandInteractionState:
    """Per-hand gesture state across frames."""

    hand_key: str
    is_pinching: bool = False
    is_dragging: bool = False
    pinch_ratio: float = 1.0
    pinch_pos: tuple[float, float] = (0.0, 0.0)
    drag_start: tuple[float, float] | None = None
    prev_fingers: dict[int, tuple[float, float]] = field(default_factory=dict)
    curr_fingers: dict[int, tuple[float, float]] = field(default_factory=dict)
    trails: dict[int, list[tuple[int, int]]] = field(default_factory=dict)


class GestureTracker:
    """Tracks pinch-drag string creation and fingertip motion for plucking."""

    def __init__(
        self,
        pinch_enter_ratio: float = 0.36,
        pinch_exit_ratio: float = 0.50,
        min_string_length_px: float = 48.0,
        smoothing_alpha: float = 0.55,
        trail_length: int = 8,
    ) -> None:
        self.pinch_enter_ratio = pinch_enter_ratio
        self.pinch_exit_ratio = pinch_exit_ratio
        self.min_string_length_px = min_string_length_px
        self.smoothing_alpha = smoothing_alpha
        self.trail_length = trail_length
        self._states: dict[str, HandInteractionState] = {}

    def update(
        self,
        hands: list[HandData],
        active_finger_indices: tuple[int, ...] = (8,),
        suppress_pinch_start_for: set[str] | None = None,
    ) -> tuple[
        dict[str, HandInteractionState],
        list[DraftString],
        list[CreateStringEvent],
    ]:
        """Process detected hands and return updated states, drafts, and new strings."""
        suppress = suppress_pinch_start_for or set()
        seen_keys: set[str] = set()
        drafts: list[DraftString] = []
        created: list[CreateStringEvent] = []

        for hand in hands:
            key = hand.hand_key
            seen_keys.add(key)
            state = self._states.get(key)
            if state is None:
                state = HandInteractionState(hand_key=key)
                self._states[key] = state

            # Scale-invariant pinch metric between thumb tip (4) and index tip (8).
            t_x, t_y = hand.thumb_tip
            i_x, i_y = hand.index_tip
            pinch_dist = math.hypot(i_x - t_x, i_y - t_y)
            pinch_ratio = pinch_dist / hand.palm_scale
            state.pinch_ratio = pinch_ratio

            raw_pinch_pos = ((t_x + i_x) * 0.5, (t_y + i_y) * 0.5)
            if state.pinch_pos == (0.0, 0.0):
                smooth_pinch = raw_pinch_pos
            else:
                a = self.smoothing_alpha
                smooth_pinch = (
                    a * raw_pinch_pos[0] + (1.0 - a) * state.pinch_pos[0],
                    a * raw_pinch_pos[1] + (1.0 - a) * state.pinch_pos[1],
                )
            state.pinch_pos = smooth_pinch

            was_pinching = state.is_pinching
            if was_pinching:
                state.is_pinching = pinch_ratio < self.pinch_exit_ratio
            else:
                state.is_pinching = pinch_ratio < self.pinch_enter_ratio

            # Handle drag lifecycle
            if not was_pinching and state.is_pinching:
                if key not in suppress:
                    state.is_dragging = True
                    state.drag_start = smooth_pinch
            elif was_pinching and state.is_pinching and state.is_dragging and state.drag_start is not None:
                length = math.hypot(
                    smooth_pinch[0] - state.drag_start[0],
                    smooth_pinch[1] - state.drag_start[1],
                )
                drafts.append(
                    DraftString(
                        hand_key=key,
                        start_pos=state.drag_start,
                        end_pos=smooth_pinch,
                        length=length,
                    )
                )
            elif was_pinching and not state.is_pinching:
                if state.is_dragging and state.drag_start is not None:
                    length = math.hypot(
                        smooth_pinch[0] - state.drag_start[0],
                        smooth_pinch[1] - state.drag_start[1],
                    )
                    if length >= self.min_string_length_px:
                        created.append(
                            CreateStringEvent(
                                hand_key=key,
                                start_pos=state.drag_start,
                                end_pos=smooth_pinch,
                            )
                        )
                state.is_dragging = False
                state.drag_start = None

            # Update fingertip positions & motion trails for plucking
            new_curr: dict[int, tuple[float, float]] = {}
            new_prev: dict[int, tuple[float, float]] = {}
            for f_idx in active_finger_indices:
                raw_pt = (
                    float(hand.landmarks_px[f_idx][0]),
                    float(hand.landmarks_px[f_idx][1]),
                )
                prev_pt = state.curr_fingers.get(f_idx)
                if prev_pt is None:
                    smoothed = raw_pt
                    new_prev[f_idx] = smoothed
                else:
                    a = 0.72  # Keep plucking crisp and low-latency
                    smoothed = (
                        a * raw_pt[0] + (1.0 - a) * prev_pt[0],
                        a * raw_pt[1] + (1.0 - a) * prev_pt[1],
                    )
                    new_prev[f_idx] = prev_pt
                new_curr[f_idx] = smoothed

                trail = state.trails.setdefault(f_idx, [])
                trail.append((int(round(smoothed[0])), int(round(smoothed[1]))))
                if len(trail) > self.trail_length:
                    del trail[:-self.trail_length]

            state.prev_fingers = new_prev
            state.curr_fingers = new_curr

        # Remove stale hands that left the camera view (reset clean state)
        for stale_key in list(self._states.keys()):
            if stale_key not in seen_keys:
                del self._states[stale_key]

        return dict(self._states), drafts, created
