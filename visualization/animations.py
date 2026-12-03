"""Vibrating string wave rendering and pluck particle effects."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

import cv2
import numpy as np

from instrument.strings import VirtualString


@dataclass
class _Particle:
    x: float
    y: float
    vx: float
    vy: float
    color: tuple[int, int, int]
    life: float
    max_life: float
    radius: float


class ParticleSystem:
    """Lightweight glowing spark particles emitted when a string is plucked."""

    def __init__(self, max_particles: int = 160) -> None:
        self.particles: list[_Particle] = []
        self.max_particles = max_particles
        self._rng = random.Random(7)

    def spawn_pluck_burst(
        self,
        pos: tuple[float, float],
        color: tuple[int, int, int],
        velocity: float,
        count: int = 12,
    ) -> None:
        for _ in range(count):
            angle = self._rng.uniform(0.0, 2.0 * math.pi)
            speed = self._rng.uniform(45.0, 170.0) * (0.6 + 0.7 * velocity)
            life = self._rng.uniform(0.28, 0.55)
            self.particles.append(
                _Particle(
                    x=pos[0],
                    y=pos[1],
                    vx=math.cos(angle) * speed,
                    vy=math.sin(angle) * speed,
                    color=color,
                    life=life,
                    max_life=life,
                    radius=self._rng.uniform(2.0, 4.5),
                )
            )
        if len(self.particles) > self.max_particles:
            del self.particles[: len(self.particles) - self.max_particles]

    def step(self, dt: float) -> None:
        alive: list[_Particle] = []
        drag = math.exp(-3.5 * dt)
        for p in self.particles:
            p.life -= dt
            if p.life <= 0.0:
                continue
            p.x += p.vx * dt
            p.y += p.vy * dt
            p.vx *= drag
            p.vy *= drag
            alive.append(p)
        self.particles = alive

    def draw(self, frame: np.ndarray) -> None:
        for p in self.particles:
            alpha = max(0.0, min(1.0, p.life / p.max_life))
            color = tuple(int(c * alpha + 255 * (1.0 - alpha) * 0.25) for c in p.color)
            r = max(1, int(round(p.radius * alpha)))
            cv2.circle(frame, (int(p.x), int(p.y)), r, color, -1, cv2.LINE_AA)


def _blend_color(
    c1: tuple[int, int, int], c2: tuple[int, int, int], t: float
) -> tuple[int, int, int]:
    t = max(0.0, min(1.0, t))
    return (
        int(c1[0] * (1.0 - t) + c2[0] * t),
        int(c1[1] * (1.0 - t) + c2[1] * t),
        int(c1[2] * (1.0 - t) + c2[2] * t),
    )


def draw_vibrating_string(frame: np.ndarray, s: VirtualString) -> None:
    """Draw a virtual musical string (tar) with standing-wave vibration and label."""
    x1, y1 = s.p1
    x2, y2 = s.p2
    dx = x2 - x1
    dy = y2 - y1
    length = max(math.hypot(dx, dy), 1.0)

    # Unit normal perpendicular to string
    nx = -dy / length
    ny = dx / length

    base_color = s.color
    glow_color = _blend_color(base_color, (255, 255, 255), 0.35 + 0.55 * s.flash)
    core_color = _blend_color(base_color, (255, 255, 255), 0.65 + 0.35 * s.flash)

    if s.amplitude > 0.25:
        segments = 32
        pts = np.empty((segments + 1, 2), dtype=np.int32)
        sin_phase = math.sin(s.phase)
        sin_phase2 = math.sin(s.phase * 2.0 + 0.6)
        for i in range(segments + 1):
            u = i / segments
            # Standing wave envelope anchored at endpoints, biased toward pluck_t
            env1 = math.sin(math.pi * u)
            env2 = 0.28 * math.sin(2.0 * math.pi * u) * math.sin(math.pi * s.pluck_t)
            disp = s.amplitude * (env1 * sin_phase + env2 * sin_phase2)
            px = x1 + dx * u + nx * disp
            py = y1 + dy * u + ny * disp
            pts[i, 0] = int(round(px))
            pts[i, 1] = int(round(py))

        # Outer aura + bright vibrating wire
        cv2.polylines(frame, [pts], False, glow_color, 6, cv2.LINE_AA)
        cv2.polylines(frame, [pts], False, core_color, 2, cv2.LINE_AA)
    else:
        p1_i = (int(round(x1)), int(round(y1)))
        p2_i = (int(round(x2)), int(round(y2)))
        cv2.line(frame, p1_i, p2_i, _blend_color(base_color, (20, 20, 20), 0.35), 5, cv2.LINE_AA)
        cv2.line(frame, p1_i, p2_i, core_color, 2, cv2.LINE_AA)

    # Anchor tuning pegs at endpoints
    for px, py in ((int(round(x1)), int(round(y1))), (int(round(x2)), int(round(y2)))):
        cv2.circle(frame, (px, py), 7, (28, 30, 36), -1, cv2.LINE_AA)
        cv2.circle(frame, (px, py), 5, base_color, 2, cv2.LINE_AA)
        cv2.circle(frame, (px, py), 2, (245, 245, 250), -1, cv2.LINE_AA)

    # Note & frequency badge near midpoint (offset slightly along normal)
    mx = int(round((x1 + x2) * 0.5 + nx * 16))
    my = int(round((y1 + y2) * 0.5 + ny * 16))
    label = f"{s.note}  {int(round(s.freq))}Hz"
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.46, 1)
    bx = max(8, min(frame.shape[1] - tw - 16, mx - tw // 2 - 5))
    by = max(th + 10, min(frame.shape[0] - 8, my + th // 2))
    cv2.rectangle(
        frame,
        (bx - 4, by - th - 5),
        (bx + tw + 6, by + 5),
        (18, 20, 26),
        -1,
    )
    cv2.rectangle(
        frame,
        (bx - 4, by - th - 5),
        (bx + tw + 6, by + 5),
        base_color,
        1,
    )
    cv2.putText(
        frame,
        label,
        (bx + 1, by),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        (240, 245, 255),
        1,
        cv2.LINE_AA,
    )


def draw_draft_string(
    frame: np.ndarray,
    start_pos: tuple[float, float],
    end_pos: tuple[float, float],
    note_label: str,
    freq_hz: float,
    color: tuple[int, int, int],
    is_valid: bool,
) -> None:
    """Draw the live dashed/glowing preview string while pinching and dragging."""
    p1 = (int(round(start_pos[0])), int(round(start_pos[1])))
    p2 = (int(round(end_pos[0])), int(round(end_pos[1])))
    draw_color = color if is_valid else (140, 140, 155)

    # Dashed preview line
    dist = max(math.hypot(p2[0] - p1[0], p2[1] - p1[1]), 1.0)
    steps = max(2, int(dist // 14))
    for i in range(0, steps, 2):
        u0 = i / steps
        u1 = min(1.0, (i + 1) / steps)
        a = (int(p1[0] + (p2[0] - p1[0]) * u0), int(p1[1] + (p2[1] - p1[1]) * u0))
        b = (int(p1[0] + (p2[0] - p1[0]) * u1), int(p1[1] + (p2[1] - p1[1]) * u1))
        cv2.line(frame, a, b, draw_color, 3, cv2.LINE_AA)

    cv2.circle(frame, p1, 8, draw_color, 2, cv2.LINE_AA)
    cv2.circle(frame, p2, 8, (255, 255, 255), 2, cv2.LINE_AA)

    mx = (p1[0] + p2[0]) // 2
    my = (p1[1] + p2[1]) // 2 - 14
    text = f"{note_label} ({int(round(freq_hz))} Hz)" if is_valid else "Drag further..."
    cv2.putText(
        frame,
        text,
        (max(10, mx - 55), max(30, my)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255) if is_valid else (180, 180, 195),
        2,
        cv2.LINE_AA,
    )
