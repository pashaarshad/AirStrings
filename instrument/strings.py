"""Virtual string data model and collection management."""

from __future__ import annotations

import math
from dataclasses import dataclass

from .notes import frequency_from_length, note_color


@dataclass
class VirtualString:
    """Represents a single playable musical string drawn in camera space."""

    id: int
    p1: tuple[float, float]
    p2: tuple[float, float]
    length: float
    freq: float
    raw_freq: float
    note: str
    color: tuple[int, int, int]  # BGR
    amplitude: float = 0.0
    phase: float = 0.0
    vib_freq: float = 18.0
    pluck_t: float = 0.5
    flash: float = 0.0
    last_plucked_time: float = -10.0

    @property
    def midpoint(self) -> tuple[float, float]:
        return ((self.p1[0] + self.p2[0]) * 0.5, (self.p1[1] + self.p2[1]) * 0.5)

    def trigger_pluck(self, velocity: float, t_on_string: float, now: float) -> None:
        """Excite the string's visual vibration and highlight flash."""
        clamped_vel = max(0.25, min(1.0, velocity))
        self.amplitude = max(self.amplitude, 8.0 + 18.0 * clamped_vel)
        self.vib_freq = 14.0 + min(22.0, (self.freq / 440.0) * 14.0)
        self.pluck_t = max(0.1, min(0.9, t_on_string))
        self.flash = 1.0
        self.last_plucked_time = now

    def step(self, dt: float) -> None:
        """Advance damped oscillation and flash decay."""
        if self.amplitude > 0.05:
            self.phase += 2.0 * math.pi * self.vib_freq * dt
            # Exponential damping (~1.3s visual ring-out)
            self.amplitude *= math.exp(-3.2 * dt)
            if self.amplitude < 0.15:
                self.amplitude = 0.0
        if self.flash > 0.0:
            self.flash = max(0.0, self.flash - 3.0 * dt)


class StringManager:
    """Manages active virtual strings, presets, undo/clear, and re-tuning."""

    def __init__(self, scale_name: str = "Pentatonic", tension_mult: float = 1.0) -> None:
        self.strings: list[VirtualString] = []
        self.scale_name = scale_name
        self.tension_mult = tension_mult
        self._next_id = 1
        self._frame_diag = 1468.0  # ~1280x720 diagonal default

    def set_frame_size(self, width: int, height: int) -> None:
        self._frame_diag = math.hypot(width, height)

    def add_string(
        self,
        p1: tuple[float, float],
        p2: tuple[float, float],
    ) -> VirtualString:
        """Create and register a new virtual string between p1 and p2."""
        length = math.hypot(p2[0] - p1[0], p2[1] - p1[1])
        freq, note, raw_freq = frequency_from_length(
            length, self._frame_diag, self.scale_name, self.tension_mult
        )
        s = VirtualString(
            id=self._next_id,
            p1=(float(p1[0]), float(p1[1])),
            p2=(float(p2[0]), float(p2[1])),
            length=length,
            freq=freq,
            raw_freq=raw_freq,
            note=note,
            color=note_color(freq),
        )
        self._next_id += 1
        self.strings.append(s)
        return s

    def undo(self) -> VirtualString | None:
        """Remove and return the most recently added string."""
        if self.strings:
            return self.strings.pop()
        return None

    def clear(self) -> None:
        """Remove all virtual strings."""
        self.strings.clear()

    def retune(self, scale_name: str | None = None, tension_mult: float | None = None) -> None:
        """Re-compute pitch and color for all existing strings."""
        if scale_name is not None:
            self.scale_name = scale_name
        if tension_mult is not None:
            self.tension_mult = tension_mult

        for s in self.strings:
            freq, note, raw_freq = frequency_from_length(
                s.length, self._frame_diag, self.scale_name, self.tension_mult
            )
            s.freq = freq
            s.raw_freq = raw_freq
            s.note = note
            s.color = note_color(freq)

    def load_guitar_preset(self, width: int, height: int) -> None:
        """Place 6 graduated strings across the screen like an air guitar neck."""
        self.set_frame_size(width, height)
        self.clear()
        num_strings = 6
        y_top = height * 0.24
        y_bot = height * 0.78
        for i in range(num_strings):
            t = i / (num_strings - 1)
            y = y_top + t * (y_bot - y_top)
            # Longer strings at top (bass) -> shorter strings at bottom (treble)
            span_ratio = 0.62 - 0.34 * t
            cx = width * 0.50
            half_w = width * span_ratio * 0.5
            # Slight natural diagonal tilt like holding a guitar
            tilt = (t - 0.5) * 18.0
            self.add_string((cx - half_w, y + tilt), (cx + half_w, y - tilt))

    def load_harp_preset(self, width: int, height: int) -> None:
        """Place 8 vertical-fan harp strings of graduated lengths."""
        self.set_frame_size(width, height)
        self.clear()
        num_strings = 8
        x_start = width * 0.22
        x_end = width * 0.78
        for i in range(num_strings):
            t = i / (num_strings - 1)
            x = x_start + t * (x_end - x_start)
            y_top = height * (0.16 + 0.18 * t)
            y_bot = height * (0.86 - 0.08 * t)
            self.add_string((x, y_top), (x, y_bot))

    def step_animations(self, dt: float) -> None:
        """Update vibration animation state for all strings."""
        for s in self.strings:
            s.step(dt)
