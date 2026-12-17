"""Main application orchestrating webcam capture, async detection, HUD, and voice."""

from __future__ import annotations

import textwrap
import threading
import time
from typing import Any, List, Optional

from config import AppConfig
from .camera import CameraError, WebcamStream
from .detector import DetectionStabilizer, DetectorError, ObjectDetector, draw_detections
from .hand_detector import HandDetector, draw_hand_landmarks
from .holding_logic import HoldingHysteresis, SceneAssessment, assess_scene
from .speech_output import SpeechOutput
from .voice_assistant import ParsedIntent, SharedDetectionState, VoiceAssistant, answer_intent

try:
    import numpy as np
except ImportError as exc:  # pragma: no cover - surfaced cleanly at runtime
    np = None  # type: ignore[assignment]
    _NUMPY_IMPORT_ERROR: Optional[Exception] = exc
else:
    _NUMPY_IMPORT_ERROR = None

try:
    import cv2
except ImportError as exc:  # pragma: no cover - surfaced cleanly at runtime
    cv2 = None  # type: ignore[assignment]
    _CV2_IMPORT_ERROR: Optional[Exception] = exc
else:
    _CV2_IMPORT_ERROR = None


def build_detection_status_line(assessment: SceneAssessment) -> str:
    """Create a concise HUD status banner summarizing visible and held objects."""
    parts: List[str] = []
    if assessment.pen_detected:
        parts.append("PEN DETECTED")

    total_objects = len(assessment.detections)
    if total_objects == 0:
        parts.append("No objects detected")
    else:
        summary = ", ".join(
            f"{cnt} {name}" for name, cnt in sorted(assessment.object_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:4]
        )
        if len(assessment.object_counts) > 4:
            summary += ", ..."
        parts.append(f"Objects ({total_objects}): {summary}")

    if assessment.held_objects:
        held_names = ", ".join(sorted({r.detection.label for r in assessment.held_objects}))
        parts.append(f"HELD: {held_names}")
    elif assessment.uncertain_objects:
        unc_names = ", ".join(sorted({r.detection.label for r in assessment.uncertain_objects}))
        parts.append(f"UNCERTAIN: {unc_names}")

    return " | ".join(parts)


def render_hud(
    frame: Any,
    assessment: Optional[SceneAssessment],
    ui_snapshot: dict,
    fps: float,
    config: AppConfig,
) -> Any:
    """Draw detections, hand landmarks, and the readable status HUD onto a frame."""
    if cv2 is None:
        return frame

    if assessment is not None:
        annotated = draw_detections(
            frame=frame,
            detections=assessment.detections,
            status_tags=assessment.status_tags,
            box_color=config.box_color_bgr,
            uncertain_color=config.uncertain_box_color_bgr,
        )
        if assessment.hands:
            annotated = draw_hand_landmarks(
                frame=annotated,
                hands=assessment.hands,
                landmark_color=config.hand_landmark_color_bgr,
                connection_color=config.hand_connection_color_bgr,
            )
        status_line = build_detection_status_line(assessment)
        if not assessment.hand_detector_available:
            hand_line = "Hand: Unavailable (holding status cannot be determined)"
            hand_color = (0, 180, 255)
        elif assessment.hands:
            obscured_note = " (partially obscured)" if any(hand.partially_obscured for hand in assessment.hands) else ""
            hand_line = f"Hands: {len(assessment.hands)} visible{obscured_note}"
            hand_color = (0, 230, 180)
        else:
            hand_line = "Hands: None visible"
            hand_color = (180, 180, 180)
        banner_color = (0, 255, 0) if assessment.pen_detected else (235, 245, 255)
    else:
        annotated = frame.copy()
        status_line = "Starting object & hand detection..."
        hand_line = "Hands: Initializing..."
        hand_color = (200, 200, 200)
        banner_color = (235, 245, 255)

    h, w = annotated.shape[:2]

    # Top semi-transparent dark panel for detection & voice state
    panel_h = min(195, max(150, int(h * 0.28)))
    overlay = annotated.copy()
    cv2.rectangle(overlay, (0, 0), (w, panel_h), (20, 20, 24), -1)
    cv2.addWeighted(overlay, 0.72, annotated, 0.28, 0, annotated)

    voice_line = f"Voice: {ui_snapshot.get('voice_status', 'Unknown')}"
    last_q = ui_snapshot.get("last_question") or "-"
    last_a = ui_snapshot.get("last_answer") or "-"

    max_chars = max(52, (w - 40) // 10)
    q_lines = textwrap.wrap(f"Last Q: {last_q}", width=max_chars)[:1] or ["Last Q: -"]
    a_lines = textwrap.wrap(f"Last A: {last_a}", width=max_chars)[:2] or ["Last A: -"]

    cv2.putText(
        annotated,
        status_line[:max_chars],
        (16, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        banner_color,
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        annotated,
        f"{hand_line}   |   {voice_line}   |   FPS: {fps:.1f}",
        (16, 56),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        hand_color,
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        annotated,
        q_lines[0],
        (16, 86),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (210, 235, 255),
        1,
        cv2.LINE_AA,
    )
    y_cursor = 114
    for line in a_lines:
        cv2.putText(
            annotated,
            line,
            (16, y_cursor),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (150, 255, 180),
            1,
            cv2.LINE_AA,
        )
        y_cursor += 24

    # Bottom controls legend bar
    cv2.rectangle(annotated, (0, h - 32), (w, h), (20, 20, 24), -1)
    cv2.putText(
        annotated,
        "Controls: [Q] Quit   [V] Toggle Voice   [S] Speak & Show Status",
        (16, h - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (220, 220, 220),
        1,
        cv2.LINE_AA,
    )
    return annotated


class ObjectDetectionApp:
    """Coordinates webcam loop, async YOLO-World + MediaPipe inference, TTS, and Voice."""

    def __init__(self, config: Optional[AppConfig] = None) -> None:
        self.config = config or AppConfig()
        self.shared_state = SharedDetectionState()
        self.camera = WebcamStream(
            camera_index=self.config.camera_index,
            width=self.config.frame_width,
            height=self.config.frame_height,
            fps=self.config.camera_fps,
        )
        self.detector = ObjectDetector(
            model_name=self.config.yolo_model_name,
            target_classes=self.config.target_classes,
            confidence_threshold=self.config.confidence_threshold,
            image_size=self.config.yolo_image_size,
        )
        self.stabilizer = DetectionStabilizer(
            iou_threshold=self.config.stabilizer_iou_threshold,
            max_missed_frames=self.config.stabilizer_max_missed_frames,
            min_confirm_frames=self.config.stabilizer_min_confirm_frames,
            immediate_confidence=self.config.stabilizer_immediate_confidence,
            bbox_alpha=self.config.stabilizer_bbox_alpha,
        )
        self.hysteresis = HoldingHysteresis(
            grace_frames=self.config.holding_grace_frames,
            iou_threshold=self.config.stabilizer_iou_threshold,
        )
        self.hand_detector = HandDetector(
            max_num_hands=self.config.max_num_hands,
            min_detection_confidence=self.config.min_hand_detection_confidence,
            min_tracking_confidence=self.config.min_hand_tracking_confidence,
            edge_margin_px=self.config.edge_occlusion_margin_px,
            task_model_path=self.config.hand_landmarker_task_path,
            task_model_url=self.config.hand_landmarker_model_url,
        )
        self.speech_output = SpeechOutput(
            rate=self.config.speech_rate,
            volume=self.config.speech_volume,
            repeat_cooldown_s=self.config.repeat_speech_cooldown_s,
        )
        self.voice_assistant = VoiceAssistant(
            shared_state=self.shared_state,
            speech_output=self.speech_output,
            detector=self.detector,
            enabled=self.config.voice_enabled_on_start,
            listen_timeout_s=self.config.voice_listen_timeout_s,
            phrase_time_limit_s=self.config.voice_phrase_time_limit_s,
            ambient_adjust_s=self.config.voice_ambient_adjust_s,
            pause_threshold_s=self.config.voice_pause_threshold_s,
            echo_guard_s=self.config.voice_echo_guard_s,
            enable_gemini_fallback=self.config.enable_gemini_fallback,
            gemini_model=self.config.gemini_model,
        )

        # Async inference synchronization
        self._frame_lock = threading.Lock()
        self._latest_frame: Optional[Any] = None
        self._new_frame_event = threading.Event()
        self._infer_stop_event = threading.Event()
        self._infer_thread: Optional[threading.Thread] = None

    def _submit_frame(self, frame: Any) -> None:
        with self._frame_lock:
            self._latest_frame = frame
        self._new_frame_event.set()

    def _inference_loop(self) -> None:
        """Continuously process the newest webcam frame on a background thread."""
        while not self._infer_stop_event.is_set():
            if not self._new_frame_event.wait(timeout=0.1):
                continue
            self._new_frame_event.clear()

            with self._frame_lock:
                frame = self._latest_frame
                self._latest_frame = None

            if frame is None:
                continue

            try:
                raw_detections = self.detector.detect(frame)
            except DetectorError as exc:
                print(f"[ERROR] Detection failed: {exc}")
                raw_detections = []

            detections = self.stabilizer.update(raw_detections)
            hands, hand_ok = self.hand_detector.detect(frame)

            assessment = assess_scene(
                detections=detections,
                hands=hands,
                frame_shape=frame.shape[:2],
                hand_detector_available=hand_ok,
                hand_detector_error=self.hand_detector.error_message,
                holding_threshold_px=self.config.holding_distance_threshold_px,
                uncertain_margin_px=self.config.uncertain_distance_margin_px,
                min_certain_confidence=self.config.min_certain_object_confidence,
                edge_margin_px=self.config.edge_occlusion_margin_px,
                max_frame_area_ratio=self.config.max_holdable_frame_area_ratio,
            )
            assessment = self.hysteresis.stabilize(assessment)
            self.shared_state.update_assessment(assessment)

    def run(self) -> int:
        """Initialize subsystems and execute the real-time webcam detection loop."""
        if np is None:
            print(f"[ERROR] NumPy is not installed: {_NUMPY_IMPORT_ERROR}")
            print("Install dependencies with: pip install -r requirements.txt")
            return 1
        if cv2 is None:
            print(f"[ERROR] OpenCV is not installed: {_CV2_IMPORT_ERROR}")
            print("Install dependencies with: pip install -r requirements.txt")
            return 1

        print("[INFO] Loading YOLO-World model (this only happens once)...")
        try:
            self.detector.load()
        except DetectorError as exc:
            print(f"[ERROR] {exc}")
            return 1

        print("[INFO] Initializing MediaPipe Hands...")
        if not self.hand_detector.load():
            print(f"[WARNING] {self.hand_detector.error_message}")
            print("[WARNING] Continuing in object-detection-only mode; holding status will be marked unavailable.")

        print("[INFO] Opening webcam...")
        try:
            self.camera.open()
        except CameraError as exc:
            print(f"[ERROR] {exc}")
            self.hand_detector.close()
            return 1

        if not self.speech_output.start():
            print(f"[WARNING] {self.speech_output.error_message}")
        else:
            print("[INFO] Offline speech engine ready.")

        self._infer_stop_event.clear()
        self._infer_thread = threading.Thread(
            target=self._inference_loop,
            name="inference-worker",
            daemon=True,
        )
        self._infer_thread.start()

        self.voice_assistant.start()

        print("[INFO] Running! Press Q to quit, V to toggle voice, S for status.")
        prev_t = time.monotonic()
        fps = 0.0

        try:
            while not self.shared_state.should_exit():
                ok, frame = self.camera.read_frame()
                if not ok or frame is None:
                    print("[WARNING] Failed to grab webcam frame; retrying...")
                    time.sleep(0.03)
                    if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q")):
                        break
                    continue

                now = time.monotonic()
                dt = max(1e-6, now - prev_t)
                prev_t = now
                fps = (0.85 * fps + 0.15 * (1.0 / dt)) if fps > 0 else (1.0 / dt)

                # Hand a copy of the latest frame to the background inference thread
                # without ever blocking the live webcam display loop.
                self._submit_frame(frame.copy())

                assessment, _ = self.shared_state.get_assessment()
                ui_snap = self.shared_state.snapshot_ui()
                display_frame = render_hud(
                    frame=frame,
                    assessment=assessment,
                    ui_snapshot=ui_snap,
                    fps=fps,
                    config=self.config,
                )
                cv2.imshow(self.config.window_name, display_frame)

                key = cv2.waitKey(15) & 0xFF
                if key in (ord("q"), ord("Q")):
                    break
                if key in (ord("v"), ord("V")):
                    enabled = self.voice_assistant.toggle()
                    print(f"[INFO] Voice assistant {'enabled' if enabled else 'muted'}.")
                elif key in (ord("s"), ord("S")):
                    status_text = answer_intent(ParsedIntent(kind="status"), assessment, detector=self.detector)
                    self.shared_state.record_exchange("Status check (S)", status_text)
                    print(f"[STATUS] {status_text}")
                    self.speech_output.speak(
                        status_text,
                        state_signature=assessment.state_fingerprint() if assessment is not None else None,
                        question="status_key",
                        force=True,
                    )

                # Stop gracefully if the user closed the window using the title-bar X button.
                if cv2.getWindowProperty(self.config.window_name, cv2.WND_PROP_VISIBLE) < 1:
                    break
        except KeyboardInterrupt:
            print("\n[INFO] Interrupted by user.")
        finally:
            self.shutdown()

        return 0

    def shutdown(self) -> None:
        """Release all hardware, thread, and GUI resources cleanly."""
        self._infer_stop_event.set()
        self._new_frame_event.set()
        if self._infer_thread is not None and self._infer_thread.is_alive():
            self._infer_thread.join(timeout=5.0)
        self._infer_thread = None

        self.voice_assistant.stop()
        self.speech_output.stop()
        self.hand_detector.close()
        self.camera.release()
        if cv2 is not None:
            try:
                cv2.destroyAllWindows()
            except Exception:
                pass
