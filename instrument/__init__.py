"""Virtual string model, musical pitch physics, and pluck detection."""

from .notes import (
    SCALES,
    frequency_from_length,
    midi_to_freq,
    midi_to_note_name,
    note_color,
    quantize_to_scale,
)
from .plucking import PluckDetector, PluckEvent, segments_intersect
from .strings import StringManager, VirtualString

__all__ = [
    "SCALES",
    "PluckDetector",
    "PluckEvent",
    "StringManager",
    "VirtualString",
    "frequency_from_length",
    "midi_to_freq",
    "midi_to_note_name",
    "note_color",
    "quantize_to_scale",
    "segments_intersect",
]
