"""Real-time audio synthesis and polyphonic playback engine."""

from .sound_engine import SoundEngine
from .synthesizer import INSTRUMENTS, InstrumentSynthesizer

__all__ = ["INSTRUMENTS", "InstrumentSynthesizer", "SoundEngine"]
