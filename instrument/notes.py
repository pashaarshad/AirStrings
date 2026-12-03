"""Musical pitch physics and scale quantization for virtual strings.

Uses the vibrating string law:
    f = (1 / (2 * L)) * sqrt(T / mu)
where shorter strings produce higher notes and longer strings produce lower notes.
"""

from __future__ import annotations

import colorsys
import math

NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

# Scale intervals in semitones relative to C (or root note)
SCALES: dict[str, list[int] | None] = {
    "Pentatonic": [0, 2, 4, 7, 9],           # C Major Pentatonic (always harmonious)
    "Major": [0, 2, 4, 5, 7, 9, 11],         # C Major
    "Minor": [0, 2, 3, 5, 7, 8, 10],         # C Natural Minor
    "Raga": [0, 2, 4, 7, 9],                 # Bhupali / Mohanam pentatonic
    "Guitar": [4, 9, 2, 7, 11],              # E, A, D, G, B pitch classes
    "Chromatic": list(range(12)),            # All 12 semitones
    "Physics": None,                         # Unquantized continuous f = (1/2L)*sqrt(T/mu)
}

SCALE_ORDER = list(SCALES.keys())

# Calibrated reference: at a normalized string length of 0.25 of screen diagonal,
# the fundamental frequency is ~261.63 Hz (C4), giving wave speed c = sqrt(T/mu).
DEFAULT_WAVE_SPEED = 2.0 * 0.25 * 261.63  # ~130.815 (screen-diagonals / sec)
MIN_FREQ_HZ = 65.41   # C2
MAX_FREQ_HZ = 1046.50 # C6


def midi_to_freq(midi: float) -> float:
    """Convert a (possibly fractional) MIDI note number to frequency in Hz."""
    return 440.0 * (2.0 ** ((midi - 69.0) / 12.0))


def freq_to_midi(freq: float) -> float:
    """Convert frequency in Hz to a continuous MIDI note number."""
    freq = max(freq, 16.0)
    return 69.0 + 12.0 * math.log2(freq / 440.0)


def midi_to_note_name(midi_int: int) -> str:
    """Return scientific pitch notation such as 'E4' or 'C#3'."""
    name = NOTE_NAMES[midi_int % 12]
    octave = (midi_int // 12) - 1
    return f"{name}{octave}"


def quantize_to_scale(freq_hz: float, scale_name: str) -> tuple[float, str]:
    """Snap a physical frequency to the nearest note in the chosen scale."""
    intervals = SCALES.get(scale_name)
    raw_midi = freq_to_midi(freq_hz)

    if intervals is None:
        nearest_midi = int(round(raw_midi))
        cents = int(round((raw_midi - nearest_midi) * 100))
        sign = "+" if cents >= 0 else ""
        return freq_hz, f"{midi_to_note_name(nearest_midi)} ({sign}{cents}c)"

    # Search integer MIDI notes near raw_midi that match the scale pitch classes.
    base_midi = int(round(raw_midi))
    best_midi = base_midi
    best_dist = float("inf")
    allowed = set(intervals)
    for candidate in range(max(24, base_midi - 12), min(97, base_midi + 13)):
        if (candidate % 12) in allowed:
            dist = abs(candidate - raw_midi)
            if dist < best_dist:
                best_dist = dist
                best_midi = candidate

    return midi_to_freq(best_midi), midi_to_note_name(best_midi)


def frequency_from_length(
    length_px: float,
    frame_diag_px: float,
    scale_name: str = "Pentatonic",
    tension_mult: float = 1.0,
) -> tuple[float, str, float]:
    """Compute (note_freq_hz, note_label, raw_physics_freq_hz) from string length.

    Implements f = (1 / (2 * L)) * sqrt(T / mu) using screen-diagonal-normalized L
    so the pitch behavior feels consistent across webcam resolutions.
    """
    diag = max(frame_diag_px, 400.0)
    norm_length = max(length_px, 35.0) / diag
    wave_speed = DEFAULT_WAVE_SPEED * math.sqrt(max(tension_mult, 0.25))
    raw_freq = wave_speed / (2.0 * norm_length)
    raw_freq = max(MIN_FREQ_HZ, min(MAX_FREQ_HZ, raw_freq))

    freq_hz, note_label = quantize_to_scale(raw_freq, scale_name)
    return freq_hz, note_label, raw_freq


def note_color(freq_hz: float) -> tuple[int, int, int]:
    """Map pitch frequency to a vibrant BGR color (warm bass -> cool treble)."""
    midi = freq_to_midi(freq_hz)
    # Normalize MIDI range C2 (36) .. C6 (84) -> 0.0 .. 1.0
    t = max(0.0, min(1.0, (midi - 36.0) / 48.0))
    # Hue sweeps warm orange/gold (0.04) -> emerald (0.38) -> cyan (0.52) -> electric violet (0.80)
    hue = (0.04 + t * 0.76) % 1.0
    r, g, b = colorsys.hsv_to_rgb(hue, 0.88, 1.0)
    return int(b * 255), int(g * 255), int(r * 255)
