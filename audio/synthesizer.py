"""Physical-modeling and harmonic string waveform synthesizers."""

from __future__ import annotations

from collections import OrderedDict

import numpy as np
from scipy.signal import butter, lfilter

INSTRUMENTS: tuple[str, ...] = (
    "Acoustic Guitar",
    "Concert Harp",
    "Electric Guitar",
    "Sitar (Tar)",
)


def _karplus_strong(
    freq_hz: float,
    sample_rate: int,
    duration_s: float,
    decay: float = 0.996,
    brightness: float = 0.5,
    seed: int = 42,
) -> np.ndarray:
    """Fast period-vectorized Karplus-Strong plucked string synthesis."""
    total_samples = int(sample_rate * duration_s)
    period = max(2, int(round(sample_rate / max(freq_hz, 30.0))))

    rng = np.random.default_rng(seed)
    # Mix shaped noise + soft triangle pluck excitation for warmer attack
    noise = rng.uniform(-1.0, 1.0, size=period).astype(np.float32)
    triangle = np.bartlett(period).astype(np.float32) * 0.45
    excitation = (1.0 - 0.35) * noise + triangle
    excitation -= np.mean(excitation)

    # Optional brightness lowpass on initial excitation
    if brightness < 0.99:
        cutoff = max(400.0, min(sample_rate * 0.45, freq_hz * (2.5 + 14.0 * brightness)))
        b, a = butter(2, cutoff / (0.5 * sample_rate), btype="low")
        excitation = lfilter(b, a, excitation).astype(np.float32)

    num_periods = (total_samples // period) + 2
    out = np.empty(num_periods * period, dtype=np.float32)
    buf = excitation.copy()
    last_sample = float(buf[-1])

    blend = 0.5 + 0.32 * (1.0 - brightness)  # Higher blend = darker/warmer damping
    for idx in range(num_periods):
        start = idx * period
        out[start : start + period] = buf

        shifted = np.empty_like(buf)
        shifted[0] = last_sample
        shifted[1:] = buf[:-1]

        last_sample = float(buf[-1])
        buf = decay * ((1.0 - blend) * buf + blend * shifted)

    wave = out[:total_samples]
    # Fade-out tail to guarantee zero click
    fade_len = min(int(0.05 * sample_rate), total_samples)
    if fade_len > 0:
        wave[-fade_len:] *= np.linspace(1.0, 0.0, fade_len, dtype=np.float32)
    return wave


class InstrumentSynthesizer:
    """Generates and caches plucked string waveforms by instrument and pitch."""

    def __init__(self, sample_rate: int = 44100, max_cache: int = 256) -> None:
        self.sample_rate = sample_rate
        self.max_cache = max_cache
        self._cache: OrderedDict[tuple[str, float], np.ndarray] = OrderedDict()

    def get_waveform(self, instrument: str, freq_hz: float) -> np.ndarray:
        """Return a normalized mono float32 waveform for the given instrument and pitch."""
        if instrument not in INSTRUMENTS:
            instrument = INSTRUMENTS[0]

        rounded_freq = round(float(freq_hz), 1)
        key = (instrument, rounded_freq)
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]

        wave = self._synthesize(instrument, rounded_freq)
        peak = float(np.max(np.abs(wave)))
        if peak > 1e-6:
            wave = (wave / peak).astype(np.float32)

        self._cache[key] = wave
        while len(self._cache) > self.max_cache:
            self._cache.popitem(last=False)
        return wave

    def _synthesize(self, instrument: str, freq_hz: float) -> np.ndarray:
        sr = self.sample_rate

        if instrument == "Acoustic Guitar":
            duration_s = 2.4
            wave = _karplus_strong(
                freq_hz, sr, duration_s, decay=0.9955, brightness=0.58, seed=int(freq_hz * 10)
            )
            # Subtle acoustic body warmth boost (~110-250 Hz presence)
            t = np.arange(len(wave), dtype=np.float32) / sr
            body_thump = 0.14 * np.sin(2.0 * np.pi * min(freq_hz, 180.0) * t) * np.exp(-22.0 * t)
            return (wave + body_thump).astype(np.float32)

        if instrument == "Concert Harp":
            duration_s = 2.6
            t = np.arange(int(sr * duration_s), dtype=np.float32) / sr
            attack = 1.0 - np.exp(-160.0 * t)
            wave = np.zeros_like(t)
            harmonics = (
                (1, 1.00, 1.8),
                (2, 0.42, 2.5),
                (3, 0.22, 3.3),
                (4, 0.11, 4.4),
                (5, 0.05, 5.8),
            )
            for n, amp, damp in harmonics:
                if freq_hz * n < sr * 0.45:
                    wave += amp * np.sin(2.0 * np.pi * freq_hz * n * t) * np.exp(-damp * t)
            return (wave * attack).astype(np.float32)

        if instrument == "Electric Guitar":
            duration_s = 2.5
            raw = _karplus_strong(
                freq_hz, sr, duration_s, decay=0.997, brightness=0.86, seed=int(freq_hz * 13)
            )
            # Pickup comb-filter + gentle warm overdrive
            delay_samples = max(1, int(sr / max(freq_hz * 4.5, 100.0)))
            comb = raw.copy()
            if delay_samples < len(raw):
                comb[delay_samples:] -= 0.32 * raw[:-delay_samples]
            driven = np.tanh(2.1 * comb).astype(np.float32)
            return driven

        # Sitar (Tar) - shimmering jawari upper harmonics + sympathetic octave
        duration_s = 2.8
        t = np.arange(int(sr * duration_s), dtype=np.float32) / sr
        base = _karplus_strong(
            freq_hz, sr, duration_s, decay=0.9965, brightness=0.82, seed=int(freq_hz * 17)
        )
        # Characteristic jawari bridge buzz/shimmer envelope
        shimmer = (
            0.34 * np.sin(2.0 * np.pi * freq_hz * 2.0 * t) * np.exp(-2.1 * t)
            + 0.22 * np.sin(2.0 * np.pi * freq_hz * 3.0 * t + 0.4) * np.exp(-2.6 * t)
            + 0.16 * np.sin(2.0 * np.pi * freq_hz * 5.0 * t) * (0.5 + 0.5 * np.sin(2.0 * np.pi * 6.5 * t)) * np.exp(-3.0 * t)
        )
        return (0.78 * base + shimmer).astype(np.float32)
