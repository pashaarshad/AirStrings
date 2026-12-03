# AirStrings — Play Music in the Air 🎸

A real-time AI virtual musical instrument built with **Python**, **OpenCV**, **MediaPipe HandLandmarker**, **NumPy/SciPy**, and **SoundDevice**.

Draw virtual musical strings (*tar*) directly in front of your webcam using a thumb-and-index pinch-and-drag gesture, then pluck or strum them in mid-air! Shorter strings produce higher notes and longer strings produce lower notes following the vibrating-string physics model:

$$f = \frac{1}{2L}\sqrt{\frac{T}{\mu}}$$

---

## Features

- **Draw Your Own Instrument**: Pinch your **thumb + index finger** together, drag across the air to stretch a virtual wire, and release to place it. Create as many strings as you want at any angle or length.
- **Physics-Driven Pitch + Musical Scales**: String length determines frequency ($f \propto 1/L$), quantized cleanly to **Pentatonic**, **Major**, **Minor**, **Raga**, **Guitar**, **Chromatic**, or **Physics (unquantized)** modes.
- **2D Sweep Plucking & Standing-Wave Vibration**: Moving your index finger across any virtual string detects the exact crossing point and speed, triggering velocity-sensitive audio, spark particles, and standing-wave string vibration.
- **4 Synthesized Instruments**:
  - `1` — **Acoustic Guitar** (Karplus-Strong physical string modeling)
  - `2` — **Concert Harp** (harmonic bell-pluck synthesis)
  - `3` — **Electric Guitar** (pickup comb-filtered Karplus-Strong + warm drive)
  - `4` — **Sitar (Tar)** (shimmering *jawari* harmonic overtones)
- **Presets & Hands-Free Controls**: Load a 6-string Guitar (`G`) or 8-string Harp (`H`) layout anytime, or pinch-click the on-screen toolbar buttons.

---

## Quick Start

```bash
pip install -r requirements.txt
python main.py
```

Optional startup flags:

```bash
python main.py --camera 0 --preset guitar
python main.py --preset harp
```

> On first run, `hand_tracking/detector.py` ensures `assets/models/hand_landmarker.task` is present (and downloads it automatically if missing).

---

## Gestures & Controls

| Input | Action |
|---|---|
| **Pinch Thumb + Index & Drag** | Preview a new virtual string with live note & Hz |
| **Release Pinch** | Place the virtual string |
| **Sweep Index Finger** | Pluck / strum any string (faster sweep = louder pluck) |
| **Pinch on Bottom Toolbar** | Trigger toolbar buttons hands-free |
| `1` – `4` | Switch Instrument (Acoustic Guitar, Harp, Electric Guitar, Sitar) |
| `S` | Cycle Musical Scale |
| `G` / `H` | Load 6-string Guitar / 8-string Harp preset |
| `F` | Toggle Multi-Finger Harp Strum (Index + Middle + Ring) |
| `[` / `]` | Adjust String Tension (shifts overall pitch range) |
| `+` / `-` | Adjust Master Volume |
| `Z` / `Backspace` | Undo last string |
| `C` | Clear all strings |
| `L` | Toggle hand landmark skeleton overlay |
| `?` / `I` | Toggle in-app Help overlay |
| `Q` / `Esc` | Quit |

---

## Project Structure

```text
AirStrings/
├── main.py
├── requirements.txt
├── camera/
│   └── webcam.py
├── hand_tracking/
│   ├── detector.py
│   └── gestures.py
├── instrument/
│   ├── notes.py
│   ├── strings.py
│   └── plucking.py
├── audio/
│   ├── synthesizer.py
│   └── sound_engine.py
├── visualization/
│   ├── animations.py
│   └── renderer.py
├── assets/
│   ├── models/
│   └── sounds/
└── tests/
    └── test_core.py
```
