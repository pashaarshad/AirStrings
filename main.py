"""AirStrings - Real-Time AI Virtual Musical Instrument.

Draw virtual musical strings (tar) in the air using thumb-index pinch & drag,
and pluck or strum them with your fingers in real time!
"""

from __future__ import annotations

import argparse
import sys
import time
from queue import Empty, Queue

import cv2

# Ensure broken optional TensorFlow installs do not break MediaPipe import.
if "tensorflow" not in sys.modules:
    try:
        import tensorflow  # noqa: F401
    except Exception:
        sys.modules["tensorflow"] = None  # type: ignore[assignment]
        sys.modules["tensorflow.tools"] = None  # type: ignore[assignment]
        sys.modules["tensorflow.tools.docs"] = None  # type: ignore[assignment]

from audio import INSTRUMENTS, SoundEngine
from camera import WebcamStream
from hand_tracking import GestureTracker, HandDetector
from instrument import PluckDetector, StringManager
from instrument.notes import SCALE_ORDER
from visualization import ParticleSystem, Renderer

WINDOW_NAME = "AirStrings - Play Music in the Air"


class AirStringsApp:
    """Main application coordinator tying camera, tracking, strings, audio, and UI together."""

    def __init__(self, camera_index: int = 0, preset: str = "none") -> None:
        self.camera_index = camera_index
        self.initial_preset = preset

        self.scale_idx = 0
        self.show_landmarks = True
        self.multi_finger_strum = False
        self.show_help = False
        self.running = True

        self.string_manager = StringManager(scale_name=SCALE_ORDER[self.scale_idx])
        self.gesture_tracker = GestureTracker(min_string_length_px=48.0)
        self.pluck_detector = PluckDetector()
        self.sound_engine = SoundEngine()
        self.particles = ParticleSystem()
        self.renderer = Renderer()

        self._ui_actions: Queue[str] = Queue()
        self._prev_pinch_hands: set[str] = set()
        self._last_btn_trigger: dict[str, float] = {}

    def _on_mouse(self, event: int, x: int, y: int, flags: int, param) -> None:
        self.renderer.hovered_action = self.renderer.hit_test_button(x, y)
        if event == cv2.EVENT_LBUTTONDOWN:
            action = self.renderer.hit_test_button(x, y)
            if action:
                self._ui_actions.put(action)

    def _apply_action(self, action: str, width: int, height: int) -> None:
        if action == "instrument":
            self.sound_engine.cycle_instrument()
        elif action == "scale":
            self.scale_idx = (self.scale_idx + 1) % len(SCALE_ORDER)
            self.string_manager.retune(scale_name=SCALE_ORDER[self.scale_idx])
        elif action == "guitar":
            self.string_manager.load_guitar_preset(width, height)
        elif action == "harp":
            self.string_manager.load_harp_preset(width, height)
        elif action == "strum":
            self.multi_finger_strum = not self.multi_finger_strum
        elif action == "undo":
            self.string_manager.undo()
        elif action == "clear":
            self.string_manager.clear()
        elif action == "landmarks":
            self.show_landmarks = not self.show_landmarks
        elif action == "help":
            self.show_help = not self.show_help
        elif action == "quit":
            self.running = False

    def _handle_key(self, key: int, width: int, height: int) -> None:
        if key == -1:
            return
        if key in (ord("q"), ord("Q"), 27):  # q or Esc
            self.running = False
        elif key in (ord("1"), ord("2"), ord("3"), ord("4")):
            idx = key - ord("1")
            if idx < len(INSTRUMENTS):
                self.sound_engine.set_instrument(INSTRUMENTS[idx])
        elif key in (ord("s"), ord("S")):
            self._apply_action("scale", width, height)
        elif key in (ord("g"), ord("G")):
            self._apply_action("guitar", width, height)
        elif key in (ord("h"), ord("H")):
            self._apply_action("harp", width, height)
        elif key in (ord("f"), ord("F")):
            self._apply_action("strum", width, height)
        elif key in (ord("z"), ord("Z"), 8):  # z or Backspace
            self._apply_action("undo", width, height)
        elif key in (ord("c"), ord("C")):
            self._apply_action("clear", width, height)
        elif key in (ord("l"), ord("L")):
            self._apply_action("landmarks", width, height)
        elif key in (ord("?"), ord("/"), ord("i"), ord("I")):
            self._apply_action("help", width, height)
        elif key in (ord("+"), ord("=")):
            self.sound_engine.adjust_volume(0.1)
        elif key in (ord("-"), ord("_")):
            self.sound_engine.adjust_volume(-0.1)
        elif key == ord("]"):
            self.string_manager.retune(
                tension_mult=min(2.5, self.string_manager.tension_mult * 1.12)
            )
        elif key == ord("["):
            self.string_manager.retune(
                tension_mult=max(0.4, self.string_manager.tension_mult / 1.12)
            )

    def run(self) -> int:
        """Start webcam, hand detector, audio engine, and run the interactive loop."""
        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WINDOW_NAME, 1280, 720)
        cv2.setMouseCallback(WINDOW_NAME, self._on_mouse)

        try:
            with (
                WebcamStream(device_index=self.camera_index, width=1280, height=720) as cam,
                HandDetector(max_num_hands=2) as detector,
                self.sound_engine,
            ):
                ok, first_frame, _ = cam.read()
                if not ok or first_frame is None:
                    print("Error: Unable to read initial frame from webcam.", file=sys.stderr)
                    return 1

                h, w = first_frame.shape[:2]
                self.string_manager.set_frame_size(w, h)
                if self.initial_preset == "guitar":
                    self.string_manager.load_guitar_preset(w, h)
                elif self.initial_preset == "harp":
                    self.string_manager.load_harp_preset(w, h)

                last_time = time.perf_counter()
                fps_smooth = 30.0
                last_frame_id = -1

                while self.running:
                    ok, frame, frame_id = cam.read()
                    if not ok or frame is None:
                        time.sleep(0.005)
                        continue
                    if frame_id == last_frame_id:
                        # Avoid re-running inference on identical buffered frame
                        key = cv2.waitKey(1) & 0xFF
                        self._handle_key(key, w, h)
                        if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                            break
                        continue
                    last_frame_id = frame_id

                    now = time.perf_counter()
                    dt = max(1e-3, min(0.1, now - last_time))
                    last_time = now
                    fps_smooth = 0.88 * fps_smooth + 0.12 * (1.0 / dt)

                    h, w = frame.shape[:2]
                    self.string_manager.set_frame_size(w, h)

                    # Drain queued mouse clicks
                    while True:
                        try:
                            act = self._ui_actions.get_nowait()
                        except Empty:
                            break
                        self._apply_action(act, w, h)

                    hands = detector.detect(frame)

                    # Hands-free toolbar pinch check: if a hand begins pinching over a button,
                    # trigger that button instead of starting a new string drag.
                    suppress_drag: set[str] = set()
                    for hand in hands:
                        pinch_x = (hand.thumb_tip[0] + hand.index_tip[0]) * 0.5
                        pinch_y = (hand.thumb_tip[1] + hand.index_tip[1]) * 0.5
                        btn_action = self.renderer.hit_test_button(pinch_x, pinch_y)
                        if btn_action:
                            suppress_drag.add(hand.hand_key)
                            dist = ((hand.index_tip[0] - hand.thumb_tip[0]) ** 2 + (hand.index_tip[1] - hand.thumb_tip[1]) ** 2) ** 0.5
                            if dist / hand.palm_scale < 0.36 and hand.hand_key not in self._prev_pinch_hands:
                                if now - self._last_btn_trigger.get(btn_action, -10.0) > 0.35:
                                    self._last_btn_trigger[btn_action] = now
                                    self._apply_action(btn_action, w, h)

                    active_fingers = (8, 12, 16) if self.multi_finger_strum else (8,)
                    hand_states, drafts, created = self.gesture_tracker.update(
                        hands,
                        active_finger_indices=active_fingers,
                        suppress_pinch_start_for=suppress_drag,
                    )

                    self._prev_pinch_hands = {
                        k for k, st in hand_states.items() if st.is_pinching
                    }

                    # Add newly drawn strings (and give a gentle confirmation pluck!)
                    for ev in created:
                        new_str = self.string_manager.add_string(ev.start_pos, ev.end_pos)
                        new_str.trigger_pluck(0.45, 0.5, now)
                        pan = max(0.0, min(1.0, new_str.midpoint[0] / max(w, 1)))
                        self.sound_engine.play_note(new_str.freq, velocity=0.45, pan=pan)
                        self.particles.spawn_pluck_burst(new_str.midpoint, new_str.color, 0.45, count=8)

                    # Detect plucking across existing strings for non-dragging hands
                    for hand_key, state in hand_states.items():
                        if state.is_dragging:
                            continue
                        for f_idx in active_fingers:
                            prev_pt = state.prev_fingers.get(f_idx)
                            curr_pt = state.curr_fingers.get(f_idx)
                            if prev_pt is None or curr_pt is None:
                                continue
                            plucks = self.pluck_detector.check_plucks(
                                hand_key,
                                f_idx,
                                prev_pt,
                                curr_pt,
                                dt,
                                self.string_manager.strings,
                                now,
                            )
                            for pluck in plucks:
                                pluck.string.trigger_pluck(pluck.velocity, pluck.t_on_string, now)
                                pan = max(0.0, min(1.0, pluck.hit_point[0] / max(w, 1)))
                                self.sound_engine.play_note(
                                    pluck.string.freq, velocity=pluck.velocity, pan=pan
                                )
                                self.particles.spawn_pluck_burst(
                                    pluck.hit_point, pluck.string.color, pluck.velocity
                                )

                    self.string_manager.step_animations(dt)
                    self.particles.step(dt)

                    self.renderer.render(
                        frame=frame,
                        strings=self.string_manager.strings,
                        hands=hands,
                        hand_states=hand_states,
                        drafts=drafts,
                        particles=self.particles,
                        instrument=self.sound_engine.instrument,
                        scale_name=SCALE_ORDER[self.scale_idx],
                        volume=self.sound_engine.volume,
                        fps=fps_smooth,
                        show_landmarks=self.show_landmarks,
                        multi_finger_strum=self.multi_finger_strum,
                        show_help=self.show_help,
                        audio_ok=self.sound_engine.audio_available,
                        min_string_length_px=self.gesture_tracker.min_string_length_px,
                    )

                    cv2.imshow(WINDOW_NAME, frame)
                    key = cv2.waitKey(1) & 0xFF
                    self._handle_key(key, w, h)
                    if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                        break
        finally:
            cv2.destroyAllWindows()

        return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="AirStrings - Play Music in the Air")
    parser.add_argument("--camera", type=int, default=0, help="Webcam device index (default: 0)")
    parser.add_argument(
        "--preset",
        choices=("none", "guitar", "harp"),
        default="none",
        help="Optional initial string preset to load on startup",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    app = AirStringsApp(camera_index=args.camera, preset=args.preset)
    return app.run()


if __name__ == "__main__":
    raise SystemExit(main())
