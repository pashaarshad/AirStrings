"""Low-latency real-time polyphonic audio mixer powered by sounddevice."""

from __future__ import annotations

import threading
from dataclasses import dataclass

import numpy as np
import sounddevice as sd

from .synthesizer import INSTRUMENTS, InstrumentSynthesizer


@dataclass
class _ActiveVoice:
    samples: np.ndarray
    cursor: int
    gain_l: float
    gain_r: float


class SoundEngine:
    """Thread-safe polyphonic audio engine for virtual string plucks."""

    def __init__(
        self,
        sample_rate: int = 44100,
        blocksize: int = 512,
        max_voices: int = 24,
        volume: float = 0.85,
        instrument: str = INSTRUMENTS[0],
    ) -> None:
        self.sample_rate = sample_rate
        self.blocksize = blocksize
        self.max_voices = max_voices
        self.volume = max(0.0, min(1.0, volume))
        self.instrument = instrument if instrument in INSTRUMENTS else INSTRUMENTS[0]

        self.synth = InstrumentSynthesizer(sample_rate=sample_rate)
        self._voices: list[_ActiveVoice] = []
        self._lock = threading.Lock()
        self._stream: sd.OutputStream | None = None
        self.audio_available = False
        self.status_message = "Initializing audio..."

    def start(self) -> None:
        """Open the real-time stereo output stream."""
        if self._stream is not None:
            return
        try:
            self._stream = sd.OutputStream(
                samplerate=self.sample_rate,
                blocksize=self.blocksize,
                channels=2,
                dtype="float32",
                latency="low",
                callback=self._audio_callback,
            )
            self._stream.start()
            self.audio_available = True
            self.status_message = "Audio ready"
        except Exception as exc:
            self._stream = None
            self.audio_available = False
            self.status_message = f"Audio muted ({exc})"

    def _audio_callback(
        self,
        outdata: np.ndarray,
        frames: int,
        time_info,
        status,
    ) -> None:
        outdata.fill(0.0)
        with self._lock:
            if not self._voices:
                return
            remaining: list[_ActiveVoice] = []
            for v in self._voices:
                end = min(v.cursor + frames, len(v.samples))
                n = end - v.cursor
                if n > 0:
                    chunk = v.samples[v.cursor : end]
                    outdata[:n, 0] += chunk * v.gain_l
                    outdata[:n, 1] += chunk * v.gain_r
                    v.cursor = end
                if v.cursor < len(v.samples):
                    remaining.append(v)
            self._voices = remaining

        if self.volume != 1.0:
            outdata *= self.volume
        # Soft limiter prevents clipping during vigorous 6-string strums
        np.tanh(outdata * 0.9, out=outdata)

    def play_note(
        self,
        freq_hz: float,
        velocity: float = 0.8,
        pan: float = 0.5,
        instrument: str | None = None,
    ) -> None:
        """Synthesize (or fetch cached) and trigger a plucked string note."""
        inst = instrument or self.instrument
        wave = self.synth.get_waveform(inst, freq_hz)

        gain = max(0.15, min(1.0, velocity)) * 0.55
        clamped_pan = max(0.0, min(1.0, pan))
        # Equal-power stereo pan
        angle = clamped_pan * (np.pi * 0.5)
        gain_l = float(gain * np.cos(angle))
        gain_r = float(gain * np.sin(angle))

        voice = _ActiveVoice(samples=wave, cursor=0, gain_l=gain_l, gain_r=gain_r)
        with self._lock:
            if len(self._voices) >= self.max_voices:
                self._voices.pop(0)
            self._voices.append(voice)

    def set_instrument(self, instrument: str) -> None:
        if instrument in INSTRUMENTS:
            self.instrument = instrument

    def cycle_instrument(self) -> str:
        idx = INSTRUMENTS.index(self.instrument)
        self.instrument = INSTRUMENTS[(idx + 1) % len(INSTRUMENTS)]
        return self.instrument

    def adjust_volume(self, delta: float) -> float:
        self.volume = max(0.0, min(1.0, self.volume + delta))
        return self.volume

    def stop(self) -> None:
        """Close the output stream and release audio resources."""
        with self._lock:
            self._voices.clear()
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                pass
            self._stream = None
        self.audio_available = False

    def __enter__(self) -> "SoundEngine":
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.stop()
