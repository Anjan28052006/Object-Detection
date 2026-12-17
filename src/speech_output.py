"""Offline text-to-speech output using pyttsx3 on a dedicated worker thread."""

from __future__ import annotations

import queue
import sys
import threading
import time
from typing import Optional

try:
    import pyttsx3
except ImportError as exc:  # pragma: no cover - surfaced cleanly at runtime
    pyttsx3 = None  # type: ignore[assignment]
    _PYTTSX3_IMPORT_ERROR: Optional[Exception] = exc
else:
    _PYTTSX3_IMPORT_ERROR = None


class SpeechOutput:
    """Thread-safe pyttsx3 wrapper with COM initialization and repeat-suppression.

    On Windows, SAPI5 COM objects must live on the thread that created them, and
    COM must be initialized explicitly on that worker thread. Running pyttsx3 in
    a dedicated worker thread keeps the OpenCV video loop non-blocking.
    """

    def __init__(
        self,
        rate: int = 175,
        volume: float = 1.0,
        repeat_cooldown_s: float = 4.0,
    ) -> None:
        self.rate = rate
        self.volume = volume
        self.repeat_cooldown_s = repeat_cooldown_s

        self.available: bool = False
        self.error_message: str = ""
        self.last_spoken_text: str = ""

        self._queue: queue.Queue[Optional[str]] = queue.Queue()
        self._state_lock = threading.Lock()
        self._last_signature: Optional[object] = None
        self._last_question: Optional[str] = None
        self._last_spoken_time: float = 0.0
        self._speaking: bool = False
        self._last_finished_time: float = 0.0
        self._ready_event = threading.Event()
        self._stop_event = threading.Event()
        self._worker: Optional[threading.Thread] = None

    def is_actively_speaking(self, echo_guard_s: float = 0.45) -> bool:
        """True while TTS is speaking or within `echo_guard_s` after finishing."""
        with self._state_lock:
            if self._speaking:
                return True
            if self._last_finished_time <= 0.0:
                return False
            return (time.monotonic() - self._last_finished_time) < echo_guard_s

    def start(self) -> bool:
        """Start the dedicated TTS worker thread."""
        if self._worker is not None and self._worker.is_alive():
            return self.available

        if pyttsx3 is None:
            self.available = False
            self.error_message = (
                f"pyttsx3 is not installed ({_PYTTSX3_IMPORT_ERROR}). Text responses will still display on screen."
            )
            return False

        self._stop_event.clear()
        self._ready_event.clear()
        self._worker = threading.Thread(target=self._run_worker, name="tts-worker", daemon=True)
        self._worker.start()
        self._ready_event.wait(timeout=4.0)
        return self.available

    def _init_engine(self):
        engine = pyttsx3.init()
        engine.setProperty("rate", self.rate)
        engine.setProperty("volume", self.volume)
        return engine

    def _run_worker(self) -> None:
        pythoncom_mod = None
        com_initialized = False
        if sys.platform == "win32":
            try:
                import pythoncom

                pythoncom.CoInitialize()
                pythoncom_mod = pythoncom
                com_initialized = True
            except Exception:
                pass

        engine = None
        try:
            engine = self._init_engine()
            self.available = True
            self.error_message = ""
        except Exception as exc:
            self.available = False
            self.error_message = f"TTS engine unavailable: {exc}"
        finally:
            self._ready_event.set()

        if not self.available or engine is None:
            if com_initialized and pythoncom_mod is not None:
                try:
                    pythoncom_mod.CoUninitialize()
                except Exception:
                    pass
            return

        try:
            while not self._stop_event.is_set():
                try:
                    text = self._queue.get(timeout=0.25)
                except queue.Empty:
                    continue

                if text is None:
                    break

                with self._state_lock:
                    self._speaking = True
                try:
                    engine.say(text)
                    engine.runAndWait()
                except Exception as exc:
                    self.error_message = f"Speech synthesis error: {exc}"
                    # Attempt one clean re-init in case the SAPI5 loop became wedged.
                    try:
                        engine.stop()
                    except Exception:
                        pass
                    try:
                        engine = self._init_engine()
                        engine.say(text)
                        engine.runAndWait()
                        self.error_message = ""
                    except Exception as retry_exc:
                        self.error_message = f"Speech synthesis error: {retry_exc}"
                finally:
                    with self._state_lock:
                        self._speaking = False
                        self._last_finished_time = time.monotonic()
        finally:
            try:
                engine.stop()
            except Exception:
                pass
            if com_initialized and pythoncom_mod is not None:
                try:
                    pythoncom_mod.CoUninitialize()
                except Exception:
                    pass

    def should_speak(
        self,
        text: str,
        state_signature: Optional[object] = None,
        question: Optional[str] = None,
        force: bool = False,
    ) -> bool:
        """Avoid repeating the same answer when the visual scene has not changed."""
        cleaned = text.strip()
        if not cleaned:
            return False
        if force:
            return True

        with self._state_lock:
            now = time.monotonic()
            same_text = cleaned == self.last_spoken_text
            same_state = state_signature is not None and state_signature == self._last_signature
            same_question = question is None or question == self._last_question
            within_cooldown = (now - self._last_spoken_time) < self.repeat_cooldown_s
            if same_text and same_state and same_question and within_cooldown:
                return False
            return True

    def speak(
        self,
        text: str,
        state_signature: Optional[object] = None,
        question: Optional[str] = None,
        force: bool = False,
    ) -> bool:
        """Queue text to be spoken aloud. Returns True if queued/recorded, False if suppressed."""
        cleaned = " ".join(text.strip().split())
        if not self.should_speak(
            cleaned,
            state_signature=state_signature,
            question=question,
            force=force,
        ):
            return False

        with self._state_lock:
            self.last_spoken_text = cleaned
            self._last_signature = state_signature
            self._last_question = question
            self._last_spoken_time = time.monotonic()

        if self.available:
            # Drop stale queued utterances if a newer response is ready.
            while not self._queue.empty():
                try:
                    self._queue.get_nowait()
                except queue.Empty:
                    break
            self._queue.put(cleaned)
        return True

    def stop(self) -> None:
        """Stop the TTS worker cleanly."""
        self._stop_event.set()
        self._queue.put(None)
        if self._worker is not None and self._worker.is_alive():
            self._worker.join(timeout=2.0)
        self._worker = None
