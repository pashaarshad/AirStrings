"""Unit and integration tests for AirStrings core subsystems."""

from __future__ import annotations

import numpy as np

from audio.sound_engine import SoundEngine
from audio.synthesizer import INSTRUMENTS, InstrumentSynthesizer
from hand_tracking.detector import HandData, HandDetector
from hand_tracking.gestures import GestureTracker
from instrument.notes import frequency_from_length
from instrument.plucking import PluckDetector, segments_intersect
from instrument.strings import StringManager
from visualization.animations import ParticleSystem
from visualization.renderer import Renderer


def _make_fake_hand(
    thumb_tip: tuple[int, int],
    index_tip: tuple[int, int],
    wrist: tuple[int, int] = (300, 400),
    middle_mcp: tuple[int, int] = (300, 300),
    hand_key: str = "Right",
) -> HandData:
    pts = [(wrist[0], wrist[1])] * 21
    pts[0] = wrist
    pts[4] = thumb_tip
    pts[8] = index_tip
    pts[9] = middle_mcp
    pts[12] = (index_tip[0] + 25, index_tip[1])
    pts[16] = (index_tip[0] + 45, index_tip[1])
    norms = [(x / 1280.0, y / 720.0, 0.0) for x, y in pts]
    return HandData(
        hand_key=hand_key,
        label=hand_key,
        score=0.98,
        landmarks_px=pts,
        landmarks_norm=norms,
    )


def test_pitch_physics_inverse_length() -> None:
    diag = 1468.0
    f_short, note_short, raw_short = frequency_from_length(120.0, diag, "Physics")
    f_long, note_long, raw_long = frequency_from_length(480.0, diag, "Physics")
    assert raw_short > raw_long
    assert f_short > f_long
    assert note_short != ""
    assert note_long != ""

    f_pent, note_pent, _ = frequency_from_length(250.0, diag, "Pentatonic")
    assert f_pent > 0
    assert any(ch.isdigit() for ch in note_pent)


def test_string_manager_presets_undo_retune() -> None:
    mgr = StringManager(scale_name="Pentatonic")
    mgr.set_frame_size(1280, 720)
    s1 = mgr.add_string((100, 200), (500, 200))
    s2 = mgr.add_string((100, 300), (260, 300))
    assert s2.freq > s1.freq
    assert len(mgr.strings) == 2

    mgr.retune(scale_name="Guitar", tension_mult=1.5)
    assert mgr.strings[0].freq > 0

    removed = mgr.undo()
    assert removed is s2
    assert len(mgr.strings) == 1

    mgr.load_guitar_preset(1280, 720)
    assert len(mgr.strings) == 6
    mgr.load_harp_preset(1280, 720)
    assert len(mgr.strings) == 8
    mgr.clear()
    assert len(mgr.strings) == 0


def test_segments_intersect_and_pluck_cooldown() -> None:
    hit, pt, u, direction = segments_intersect((200, 100), (200, 300), (100, 200), (400, 200))
    assert hit is True
    assert abs(pt[0] - 200.0) < 1e-4
    assert abs(pt[1] - 200.0) < 1e-4
    assert 0.3 < u < 0.4
    assert direction in (-1, 1)

    no_hit, _, _, _ = segments_intersect((200, 100), (200, 150), (100, 200), (400, 200))
    assert no_hit is False

    mgr = StringManager()
    mgr.set_frame_size(1280, 720)
    s = mgr.add_string((100, 200), (500, 200))
    detector = PluckDetector(cooldown_s=0.12)

    events1 = detector.check_plucks("Right", 8, (250, 170), (250, 230), 0.016, [s], now=1.0)
    assert len(events1) == 1
    assert 0.25 <= events1[0].velocity <= 1.0

    # Immediate second crossing within cooldown should be suppressed
    events2 = detector.check_plucks("Right", 8, (250, 230), (250, 170), 0.016, [s], now=1.05)
    assert len(events2) == 0

    # After cooldown expires it triggers again
    events3 = detector.check_plucks("Right", 8, (250, 230), (250, 170), 0.016, [s], now=1.20)
    assert len(events3) == 1


def test_gesture_pinch_drag_creates_string() -> None:
    tracker = GestureTracker(min_string_length_px=45.0)

    # Frame 1: open fingers -> not pinching
    h_open = _make_fake_hand(thumb_tip=(100, 200), index_tip=(200, 200))
    states, drafts, created = tracker.update([h_open])
    assert not states["Right"].is_pinching
    assert drafts == []
    assert created == []

    # Frame 2: pinch at start point (150, 200)
    h_pinch_start = _make_fake_hand(thumb_tip=(150, 200), index_tip=(155, 202))
    states, drafts, created = tracker.update([h_pinch_start])
    assert states["Right"].is_pinching
    assert states["Right"].is_dragging

    # Frame 3-4: drag while pinched to ~450, 200
    h_drag = _make_fake_hand(thumb_tip=(450, 200), index_tip=(455, 202))
    tracker.update([h_drag])
    _, drafts, _ = tracker.update([h_drag])
    assert len(drafts) == 1
    assert drafts[0].length > 100.0

    # Frame 5: release pinch -> string created
    h_release = _make_fake_hand(thumb_tip=(450, 200), index_tip=(560, 200))
    states, drafts, created = tracker.update([h_release])
    assert not states["Right"].is_pinching
    assert len(created) == 1
    assert created[0].end_pos[0] - created[0].start_pos[0] > 100.0


def test_synthesizer_and_audio_mixer() -> None:
    synth = InstrumentSynthesizer(sample_rate=44100)
    for inst in INSTRUMENTS:
        wave = synth.get_waveform(inst, 220.0)
        assert wave.dtype == np.float32
        assert len(wave) > 44100
        assert np.all(np.isfinite(wave))
        assert float(np.max(np.abs(wave))) <= 1.0001

    engine = SoundEngine(sample_rate=44100, blocksize=512)
    engine.play_note(220.0, velocity=0.8, pan=0.25)
    engine.play_note(330.0, velocity=0.9, pan=0.75)

    out = np.zeros((512, 2), dtype=np.float32)
    engine._audio_callback(out, 512, None, None)
    assert np.all(np.isfinite(out))
    assert float(np.max(np.abs(out))) > 0.01
    assert float(np.max(np.abs(out))) <= 1.0


def test_detector_and_renderer_smoke() -> None:
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    with HandDetector(max_num_hands=2) as detector:
        hands = detector.detect(frame)
        assert isinstance(hands, list)

    mgr = StringManager()
    mgr.load_guitar_preset(1280, 720)
    mgr.strings[0].trigger_pluck(0.9, 0.5, now=0.0)
    mgr.step_animations(0.016)

    particles = ParticleSystem()
    particles.spawn_pluck_burst((640, 360), (0, 255, 200), 0.9)
    particles.step(0.016)

    renderer = Renderer()
    out = renderer.render(
        frame=frame,
        strings=mgr.strings,
        hands=[],
        hand_states={},
        drafts=[],
        particles=particles,
        instrument=INSTRUMENTS[0],
        scale_name="Pentatonic",
        volume=0.85,
        fps=60.0,
        show_landmarks=True,
        multi_finger_strum=False,
        show_help=True,
        audio_ok=True,
    )
    assert out.shape == (720, 1280, 3)
