"""2D geometric string-pluck detection from fingertip trajectories."""

from __future__ import annotations

import math
from dataclasses import dataclass

from .strings import VirtualString


@dataclass
class PluckEvent:
    """Emitted when a finger crosses or strikes a virtual string."""

    string: VirtualString
    velocity: float      # Normalized 0.25 .. 1.0
    direction: int       # +1 or -1 relative to string normal
    hit_point: tuple[float, float]
    t_on_string: float   # Normalized position along string [0..1]


def _cross2d(ax: float, ay: float, bx: float, by: float) -> float:
    return ax * by - ay * bx


def segments_intersect(
    a1: tuple[float, float],
    a2: tuple[float, float],
    b1: tuple[float, float],
    b2: tuple[float, float],
    eps: float = 1e-6,
) -> tuple[bool, tuple[float, float], float, int]:
    """Check if segment a1->a2 intersects segment b1->b2.

    Returns:
        (hit, intersection_point, t_along_b, crossing_direction)
    """
    rx = a2[0] - a1[0]
    ry = a2[1] - a1[1]
    sx = b2[0] - b1[0]
    sy = b2[1] - b1[1]

    denom = _cross2d(rx, ry, sx, sy)
    if abs(denom) < eps:
        return False, (0.0, 0.0), 0.5, 1

    qpx = b1[0] - a1[0]
    qpy = b1[1] - a1[1]

    t = _cross2d(qpx, qpy, sx, sy) / denom  # along segment a (finger motion)
    u = _cross2d(qpx, qpy, rx, ry) / denom  # along segment b (string)

    if -0.02 <= t <= 1.02 and 0.0 <= u <= 1.0:
        ix = b1[0] + u * sx
        iy = b1[1] + u * sy
        direction = 1 if denom > 0 else -1
        return True, (ix, iy), max(0.0, min(1.0, u)), direction

    return False, (0.0, 0.0), 0.5, 1


def point_to_segment_distance(
    p: tuple[float, float],
    b1: tuple[float, float],
    b2: tuple[float, float],
) -> tuple[float, tuple[float, float], float]:
    """Return (distance, closest_point_on_segment, t_along_b)."""
    vx = b2[0] - b1[0]
    vy = b2[1] - b1[1]
    len_sq = vx * vx + vy * vy
    if len_sq < 1e-6:
        return math.hypot(p[0] - b1[0], p[1] - b1[1]), b1, 0.5

    u = ((p[0] - b1[0]) * vx + (p[1] - b1[1]) * vy) / len_sq
    u = max(0.0, min(1.0, u))
    cx = b1[0] + u * vx
    cy = b1[1] + u * vy
    return math.hypot(p[0] - cx, p[1] - cy), (cx, cy), u


class PluckDetector:
    """Detects finger crossings across virtual strings with per-string cooldown."""

    def __init__(
        self,
        cooldown_s: float = 0.11,
        proximity_px: float = 10.0,
        min_speed_px_s: float = 35.0,
        max_speed_px_s: float = 2200.0,
    ) -> None:
        self.cooldown_s = cooldown_s
        self.proximity_px = proximity_px
        self.min_speed_px_s = min_speed_px_s
        self.max_speed_px_s = max_speed_px_s
        self._last_trigger: dict[tuple[str, int, int], float] = {}

    def check_plucks(
        self,
        finger_key: str,
        finger_idx: int,
        prev_pos: tuple[float, float],
        curr_pos: tuple[float, float],
        dt: float,
        strings: list[VirtualString],
        now: float,
    ) -> list[PluckEvent]:
        """Return all strings plucked by this fingertip between prev_pos and curr_pos."""
        move_dist = math.hypot(curr_pos[0] - prev_pos[0], curr_pos[1] - prev_pos[1])
        speed = move_dist / max(dt, 1e-3)
        if speed < self.min_speed_px_s:
            return []

        velocity = max(0.28, min(1.0, (speed - self.min_speed_px_s) / (self.max_speed_px_s - self.min_speed_px_s) * 0.72 + 0.28))
        events: list[PluckEvent] = []

        for s in strings:
            key = (finger_key, finger_idx, s.id)
            if now - self._last_trigger.get(key, -10.0) < self.cooldown_s:
                continue

            hit, hit_pt, t_on_string, direction = segments_intersect(
                prev_pos, curr_pos, s.p1, s.p2
            )
            if not hit and move_dist >= 3.0:
                # Fallback: finger swept close enough to the string wire
                dist, closest_pt, u = point_to_segment_distance(curr_pos, s.p1, s.p2)
                prev_dist, _, _ = point_to_segment_distance(prev_pos, s.p1, s.p2)
                if dist <= self.proximity_px and prev_dist > self.proximity_px * 0.85:
                    hit = True
                    hit_pt = closest_pt
                    t_on_string = u

            if hit:
                self._last_trigger[key] = now
                events.append(
                    PluckEvent(
                        string=s,
                        velocity=velocity,
                        direction=direction,
                        hit_point=hit_pt,
                        t_on_string=t_on_string,
                    )
                )

        return events
