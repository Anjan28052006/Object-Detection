"""Threaded voice assistant with intent recognition grounded in live detections."""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
import re
import threading
import time
from typing import Dict, List, Optional, Sequence, Tuple
import urllib.request

from config import CLASS_ALIASES
from .detector import ObjectDetector
from .holding_logic import (
    STATUS_HAND_UNAVAILABLE,
    STATUS_HELD,
    STATUS_UNCERTAIN,
    SceneAssessment,
)
from .speech_output import SpeechOutput

try:
    import speech_recognition as sr
except ImportError as exc:  # pragma: no cover - handled cleanly at runtime
    sr = None  # type: ignore[assignment]
    _SR_IMPORT_ERROR: Optional[Exception] = exc
else:
    _SR_IMPORT_ERROR = None


NUMBER_WORDS: Dict[str, int] = {
    "a": 1,
    "an": 1,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
}


@dataclass(frozen=True)
class ParsedIntent:
    """Structured representation of a recognized spoken question or command."""

    kind: str  # exit | help | repeat | status | hand_visibility | list_objects | what_holding | check_holding | check_presence | check_count | unknown
    target_object: Optional[str] = None
    expected_count: Optional[int] = None
    raw_text: str = ""


class SharedDetectionState:
    """Thread-safe container shared between the video loop and voice thread."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._assessment: Optional[SceneAssessment] = None
        self._updated_at: float = 0.0
        self.voice_status: str = "Initializing..."
        self.last_question: str = ""
        self.last_answer: str = ""
        self.exit_requested: bool = False

    def update_assessment(self, assessment: SceneAssessment) -> None:
        with self._lock:
            self._assessment = assessment
            self._updated_at = time.monotonic()

    def get_assessment(self) -> Tuple[Optional[SceneAssessment], float]:
        with self._lock:
            return self._assessment, self._updated_at

    def set_voice_status(self, status: str) -> None:
        with self._lock:
            self.voice_status = status

    def record_exchange(self, question: str, answer: str) -> None:
        with self._lock:
            if question:
                self.last_question = question
            if answer:
                self.last_answer = answer

    def snapshot_ui(self) -> Dict[str, str]:
        with self._lock:
            return {
                "voice_status": self.voice_status,
                "last_question": self.last_question,
                "last_answer": self.last_answer,
            }

    def request_exit(self) -> None:
        with self._lock:
            self.exit_requested = True

    def should_exit(self) -> bool:
        with self._lock:
            return self.exit_requested


def _singularize(word: str) -> str:
    """Simple English singular normalization for common object nouns."""
    w = word.strip().lower()
    if w in {"glasses", "sunglasses", "scissors", "keys", "headphones", "earbuds"}:
        return w
    if len(w) > 3 and w.endswith("ies"):
        return w[:-3] + "y"
    if len(w) > 3 and w.endswith("es") and w.endswith(("ses", "xes", "ches", "shes")):
        return w[:-2]
    if len(w) > 3 and w.endswith("es"):
        return w[:-1]
    if len(w) > 2 and w.endswith("s") and not w.endswith("ss"):
        return w[:-1]
    return w


def _article(noun: str) -> str:
    if noun in {"glasses", "sunglasses", "scissors", "keys", "headphones", "earbuds"}:
        return noun
    prefix = "an" if noun[:1].lower() in "aeiou" else "a"
    return f"{prefix} {noun}"


def _plural(noun: str, count: int) -> str:
    if count == 1:
        return f"1 {noun}"
    if noun in {"glasses", "sunglasses", "scissors", "keys", "headphones", "earbuds"}:
        return f"{count} {noun}"
    if noun.endswith(("s", "x", "z", "ch", "sh")):
        return f"{count} {noun}es"
    if noun.endswith("y") and len(noun) > 1 and noun[-2] not in "aeiou":
        return f"{count} {noun[:-1]}ies"
    return f"{count} {noun}s"


def extract_target_object(
    text: str,
    known_classes: Sequence[str],
    aliases: Dict[str, str] = CLASS_ALIASES,
) -> Optional[str]:
    """Identify an object name mentioned in a user's spoken sentence."""
    cleaned = " ".join(re.sub(r"[^a-z0-9\s]", " ", text.lower()).split())
    if not cleaned:
        return None

    # Build lookup map from known classes + plural variants + aliases (longest match first).
    lookup: Dict[str, str] = {}
    for cls_name in known_classes:
        c = cls_name.lower()
        lookup[c] = c
        lookup[_singularize(c)] = c
        if not c.endswith("s"):
            lookup[c + "s"] = c
            if c.endswith(("s", "x", "ch", "sh")):
                lookup[c + "es"] = c
    for alias, canonical in aliases.items():
        lookup[alias.lower()] = canonical.lower()

    for candidate in sorted(lookup.keys(), key=len, reverse=True):
        if re.search(rf"\b{re.escape(candidate)}\b", cleaned):
            return lookup[candidate]

    # Strip trailing location/filler phrases before extracting an unseen object noun.
    trimmed = re.sub(
        r"\s+(?:right now|now|please|here|there|on screen|on the screen|in the screen|"
        r"in the frame|on camera|in front of you|in front of me|on the desk|on my desk|"
        r"on the table|in my hand)\b.*$",
        "",
        cleaned,
    ).strip()

    pattern = (
        r"\b(?:holding|see|seeing|detect|detecting|find|spot|is there|are there|have)\s+"
        r"(?:(?:a|an|the|my|any|some|\d+|two|three|four|five)\s+)?([a-z][a-z\s]{1,25})$"
    )
    stop_words = {
        "anything",
        "something",
        "nothing",
        "everything",
        "object",
        "objects",
        "item",
        "items",
        "thing",
        "things",
        "stuff",
        "hand",
        "hands",
        "it",
        "this",
        "that",
        "there",
        "screen",
        "camera",
        "frame",
    }
    match = re.search(pattern, trimmed)
    if match:
        noun = _singularize(match.group(1).strip())
        if noun and noun not in stop_words:
            return aliases.get(noun, noun)

    return None


def _extract_expected_count(text: str) -> Optional[int]:
    cleaned = text.lower()
    digit_match = re.search(r"\b(\d+)\b", cleaned)
    if digit_match:
        return int(digit_match.group(1))
    for word, val in NUMBER_WORDS.items():
        if word in {"a", "an"}:
            continue
        if re.search(rf"\b{word}\b", cleaned):
            return val
    return None


def parse_intent(
    text: str,
    known_classes: Sequence[str],
    aliases: Dict[str, str] = CLASS_ALIASES,
    gemini_fallback: bool = False,
    gemini_model: str = "gemini-2.5-flash",
) -> ParsedIntent:
    """Parse spoken text into a deterministic intent (with optional Gemini fallback)."""
    raw = " ".join(text.strip().split())
    low = re.sub(r"[^a-z0-9\s]", " ", raw.lower())
    low = " ".join(low.split())
    if not low:
        return ParsedIntent(kind="unknown", raw_text=raw)

    # 1. Exit command
    if re.search(r"\b(quit|exit|close app|close program|stop program|goodbye|bye|shut down)\b", low):
        return ParsedIntent(kind="exit", raw_text=raw)

    # 2. Help / Repeat
    if re.search(r"\b(help|what can i ask|what commands|what can you do)\b", low):
        return ParsedIntent(kind="help", raw_text=raw)
    if re.search(r"\b(repeat|say that again|say again|what did you say)\b", low):
        return ParsedIntent(kind="repeat", raw_text=raw)

    # 3. Hand visibility (do not steal object-in-hand queries like "can you see a pen in my hand?")
    if (
        re.search(r"\b(hand|hands)\b", low)
        and re.search(r"\b(visible|see|seeing|detect|show|showing|there|how many)\b", low)
        and not re.search(r"\b(holding|hold|in my hand|in hand|grasping|grabbing)\b", low)
    ):
        return ParsedIntent(kind="hand_visibility", raw_text=raw)

    # 4. General status
    if re.search(r"\b(status|summary|report|what is happening|what s happening)\b", low):
        return ParsedIntent(kind="status", raw_text=raw)

    # 5. List all visible objects on screen (broad natural English coverage)
    if re.search(
        r"\b(?:"
        r"(?:what|which)\s+(?:all\s+)?(?:objects?|things?|items?|stuff)\b|"
        r"(?:what|anything|everything)\s+(?:is|are|s)?\s*(?:there\s+)?(?:on|in)\s+(?:the\s+)?(?:screen|camera|frame|view)\b|"
        r"(?:what|anything|everything)\s+(?:is|are|s)\s+(?:there|visible|in front of (?:you|me|the camera))\b|"
        r"(?:what\s+(?:do|can|are)\s+you\s+(?:see|seeing|detect|detecting|spot|finding))|"
        r"(?:tell\s+me|show\s+me|describe)\s+(?:what\s+you\s+see|what\s+is\s+on\s+(?:the\s+)?screen|the\s+screen|the\s+scene)|"
        r"list\s+(?:all\s+)?(?:objects?|items?|things?|everything)|"
        r"(?:can|do)\s+you\s+see\s+(?:anything|something|everything)"
        r")\b",
        low,
    ):
        return ParsedIntent(kind="list_objects", raw_text=raw)

    target_obj = extract_target_object(low, known_classes, aliases=aliases)
    expected_count = _extract_expected_count(low)

    # 6. Holding queries ("am I holding a pen?", "what am I holding?", "is the cup in my hand?")
    if re.search(r"\b(holding|hold|in my hand|in hand|grasping|grabbing)\b", low):
        if target_obj is None:
            return ParsedIntent(kind="what_holding", raw_text=raw)
        return ParsedIntent(kind="check_holding", target_object=target_obj, raw_text=raw)

    # 7. Quantity queries ("are there two pens?", "how many cups?", "how many objects?")
    if re.search(r"\bhow many\b", low) or (expected_count is not None and target_obj is not None):
        if target_obj is None and re.search(r"\b(objects?|items?|things?)\b", low):
            return ParsedIntent(kind="list_objects", raw_text=raw)
        return ParsedIntent(
            kind="check_count",
            target_object=target_obj,
            expected_count=expected_count,
            raw_text=raw,
        )

    # 8. Presence queries ("is there a pen?", "do you see a phone?", "find a bottle")
    if target_obj is not None and re.search(
        r"\b(is there|are there|can you see|do you see|detect|find|spot|look for|see a|see any)\b",
        low,
    ):
        return ParsedIntent(kind="check_presence", target_object=target_obj, raw_text=raw)

    # Even a bare object mention like "pen?" or "cell phone" checks presence.
    if target_obj is not None:
        return ParsedIntent(kind="check_presence", target_object=target_obj, raw_text=raw)

    # 9. Optional Gemini NLU fallback ONLY when rule-based parsing could not classify
    if gemini_fallback and os.environ.get("GEMINI_API_KEY"):
        parsed = _parse_intent_with_gemini(raw, known_classes, model=gemini_model)
        if parsed is not None:
            return parsed

    return ParsedIntent(kind="unknown", raw_text=raw)


def _parse_intent_with_gemini(
    text: str,
    known_classes: Sequence[str],
    model: str = "gemini-2.5-flash",
) -> Optional[ParsedIntent]:
    """Optional natural-language intent classifier using Gemini REST API."""
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        return None
    prompt = (
        "Classify the user's computer-vision question into JSON with keys: "
        "kind (one of: exit, help, repeat, status, hand_visibility, list_objects, what_holding, "
        "check_holding, check_presence, check_count, unknown), "
        "target_object (lowercase string or null), expected_count (int or null). "
        f"Known object classes include: {', '.join(known_classes[:40])}. "
        f"User utterance: {json.dumps(text)}"
    )
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
    payload = {
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0.0, "responseMimeType": "application/json"},
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=4.0) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        candidate_text = body["candidates"][0]["content"]["parts"][0]["text"]
        data = json.loads(candidate_text)
        kind = str(data.get("kind", "unknown"))
        if kind not in {
            "exit",
            "help",
            "repeat",
            "status",
            "hand_visibility",
            "list_objects",
            "what_holding",
            "check_holding",
            "check_presence",
            "check_count",
            "unknown",
        }:
            return None
        target = data.get("target_object")
        target_str = str(target).strip().lower() if isinstance(target, str) and target.strip() else None
        count = data.get("expected_count")
        count_int = int(count) if isinstance(count, int) and count >= 0 else None
        return ParsedIntent(kind=kind, target_object=target_str, expected_count=count_int, raw_text=text)
    except Exception:
        return None


def _format_object_list(counts: Dict[str, int]) -> str:
    if not counts:
        return "no objects"
    items = [_plural(name, cnt) for name, cnt in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))]
    if len(items) == 1:
        return items[0]
    if len(items) == 2:
        return f"{items[0]} and {items[1]}"
    return ", ".join(items[:-1]) + f", and {items[-1]}"


def answer_intent(
    intent: ParsedIntent,
    assessment: Optional[SceneAssessment],
    detector: Optional[ObjectDetector] = None,
    last_answer: str = "",
) -> str:
    """Produce a grounded spoken answer using only the latest live detections."""
    if intent.kind == "exit":
        return "Stopping the detection system. Goodbye."

    if intent.kind == "help":
        return (
            "You can ask: what is on screen, what objects can you see, "
            "am I holding a pen, what am I holding, is my hand visible, or say quit."
        )

    if intent.kind == "repeat":
        return last_answer or "I have not answered any question yet."

    if assessment is None:
        return "The camera is still warming up. Please ask again in a moment."

    if intent.kind == "hand_visibility":
        if not assessment.hand_detector_available:
            return "Hand detection is currently unavailable, so I cannot see your hands."
        count = len(assessment.hands)
        if count == 0:
            return "No, I cannot see your hand right now."
        if count == 1:
            note = " though it looks partially obscured" if assessment.hands[0].partially_obscured else ""
            return f"Yes, I can see one hand{note}."
        return f"Yes, I can see {count} hands."

    if intent.kind == "list_objects":
        if not assessment.detections:
            return "I cannot detect any objects right now."
        return f"I can see {_format_object_list(assessment.object_counts)}."

    if intent.kind == "what_holding":
        if not assessment.hand_detector_available:
            if assessment.detections:
                return (
                    f"I can see {_format_object_list(assessment.object_counts)}, "
                    "but hand detection is unavailable so I cannot tell what you are holding."
                )
            return "Hand detection is unavailable and I cannot detect any objects."
        if assessment.held_objects:
            held_counts: Dict[str, int] = {}
            for r in assessment.held_objects:
                held_counts[r.detection.label] = held_counts.get(r.detection.label, 0) + 1
            return f"You appear to be holding {_format_object_list(held_counts)}."
        if assessment.uncertain_objects:
            labels = sorted({r.detection.label for r in assessment.uncertain_objects})
            joined = " or ".join(_article(l) for l in labels)
            return (
                f"You might be holding {joined}, but your hand or the object is partially obscured, "
                "so I cannot be certain."
            )
        if not assessment.hands:
            return "No, your hand is not visible, so I cannot see you holding anything."
        return "No, you do not appear to be holding any detected object."

    if intent.kind == "check_holding":
        target = intent.target_object or "pen"
        if detector is not None and target not in detector.classes:
            try:
                added, _ = detector.add_class(target)
                if added:
                    return f"I have started scanning for {_article(target)}. Please ask again in a moment."
            except Exception:
                pass

        matches = [r for r in assessment.object_results if r.detection.label == target]
        if not matches:
            return f"No, I cannot detect {_article(target)}."
        if any(r.status == STATUS_HAND_UNAVAILABLE for r in matches):
            return (
                f"I can see {_article(target)}, but hand detection is unavailable, "
                "so I cannot determine whether you are holding it."
            )
        if any(r.status == STATUS_HELD for r in matches):
            return f"Yes, you are holding {_article(target)}."
        if any(r.status == STATUS_UNCERTAIN for r in matches):
            return (
                f"I can see {_article(target)} near your hand, but part of your hand or the {target} "
                "is obscured, so I cannot be sure."
            )
        return f"I can see {_article(target)}, but it does not appear to be held."

    if intent.kind in {"check_presence", "check_count"}:
        target = intent.target_object
        if not target:
            if not assessment.detections:
                return "I cannot detect any objects right now."
            return f"I can see {_format_object_list(assessment.object_counts)}."

        if detector is not None and target not in detector.classes:
            try:
                added, _ = detector.add_class(target)
                if added:
                    return f"I added {_article(target)} to the detector. Please ask again in a moment."
            except Exception:
                pass

        count = assessment.object_counts.get(target, 0)
        if intent.kind == "check_count" and intent.expected_count is not None:
            if count == intent.expected_count:
                return f"Yes, I can see {_plural(target, count)}."
            if count == 0:
                return f"No, I cannot detect any {target}."
            return f"No, I can see {_plural(target, count)} instead of {intent.expected_count}."

        if count == 0:
            return f"No, I cannot detect {_article(target)}."
        if count == 1:
            return f"Yes, I can see {_article(target)}."
        return f"I can see {_plural(target, count)}."

    if intent.kind == "status":
        parts: List[str] = []
        if assessment.detections:
            parts.append(f"I can see {_format_object_list(assessment.object_counts)}")
        else:
            parts.append("No objects detected")

        if not assessment.hand_detector_available:
            parts.append("hand detection is unavailable")
        elif assessment.hands:
            parts.append(f"{len(assessment.hands)} hand{'s' if len(assessment.hands) != 1 else ''} visible")
        else:
            parts.append("no hands visible")

        if assessment.held_objects:
            held_names = ", ".join(sorted({r.detection.label for r in assessment.held_objects}))
            parts.append(f"holding {held_names}")
        elif assessment.uncertain_objects:
            uncertain_names = ", ".join(sorted({r.detection.label for r in assessment.uncertain_objects}))
            parts.append(f"uncertain holding for {uncertain_names}")
        return ". ".join(parts) + "."

    return (
        "Sorry, I did not understand that question. Try asking what is on screen, "
        "whether you are holding a pen or another item, or if your hand is visible."
    )


class VoiceAssistant:
    """Background voice listener using SpeechRecognition and Google STT."""

    def __init__(
        self,
        shared_state: SharedDetectionState,
        speech_output: SpeechOutput,
        detector: Optional[ObjectDetector] = None,
        enabled: bool = True,
        listen_timeout_s: float = 1.0,
        phrase_time_limit_s: float = 6.0,
        ambient_adjust_s: float = 0.6,
        pause_threshold_s: float = 0.6,
        echo_guard_s: float = 0.45,
        enable_gemini_fallback: bool = False,
        gemini_model: str = "gemini-2.5-flash",
    ) -> None:
        self.shared_state = shared_state
        self.speech_output = speech_output
        self.detector = detector
        self.listen_timeout_s = listen_timeout_s
        self.phrase_time_limit_s = phrase_time_limit_s
        self.ambient_adjust_s = ambient_adjust_s
        self.pause_threshold_s = pause_threshold_s
        self.echo_guard_s = echo_guard_s
        self.enable_gemini_fallback = enable_gemini_fallback
        self.gemini_model = gemini_model

        self._enabled = enabled
        self._enabled_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._mic_failed: bool = False
        self.available: bool = False

    @property
    def is_enabled(self) -> bool:
        with self._enabled_lock:
            return self._enabled

    def set_enabled(self, enabled: bool) -> None:
        with self._enabled_lock:
            self._enabled = enabled
        if self._mic_failed:
            return
        if enabled:
            self.shared_state.set_voice_status("Listening..." if self.available else "Starting mic...")
        else:
            self.shared_state.set_voice_status("Muted (Press V)")

    def toggle(self) -> bool:
        new_val = not self.is_enabled
        self.set_enabled(new_val)
        return new_val

    def start(self) -> bool:
        """Start the background speech recognition thread."""
        if self._thread is not None and self._thread.is_alive():
            return self.available

        if sr is None:
            self.available = False
            self._mic_failed = True
            self.shared_state.set_voice_status(f"Unavailable (missing SpeechRecognition: {_SR_IMPORT_ERROR})")
            return False

        self._stop_event.clear()
        self._thread = threading.Thread(target=self._listen_loop, name="voice-assistant", daemon=True)
        self._thread.start()
        return True

    def _listen_loop(self) -> None:
        assert sr is not None
        recognizer = sr.Recognizer()
        recognizer.dynamic_energy_threshold = True
        recognizer.pause_threshold = self.pause_threshold_s
        recognizer.non_speaking_duration = min(0.4, self.pause_threshold_s)

        if not self.is_enabled:
            self.shared_state.set_voice_status("Muted (Press V)")

        while not self._stop_event.is_set():
            if not self.is_enabled:
                time.sleep(0.15)
                continue

            # Keep ONE microphone stream open while listening so words are not
            # clipped every second by closing and reopening PyAudio.
            try:
                microphone = sr.Microphone()
                with microphone as source:
                    self.shared_state.set_voice_status("Calibrating mic...")
                    recognizer.adjust_for_ambient_noise(source, duration=self.ambient_adjust_s)
                    recognizer.energy_threshold = max(120.0, float(recognizer.energy_threshold))
                    self.available = True
                    self._mic_failed = False
                    print(f"[VOICE] Microphone ready (energy threshold: {recognizer.energy_threshold:.0f}).")

                    while not self._stop_event.is_set() and self.is_enabled:
                        # Avoid transcribing our own pyttsx3 audio output.
                        if self.speech_output.is_actively_speaking(self.echo_guard_s):
                            self.shared_state.set_voice_status("Speaking...")
                            time.sleep(0.1)
                            continue

                        self.shared_state.set_voice_status("Listening...")
                        try:
                            audio = recognizer.listen(
                                source,
                                timeout=self.listen_timeout_s,
                                phrase_time_limit=self.phrase_time_limit_s,
                            )
                        except sr.WaitTimeoutError:
                            continue

                        if self._stop_event.is_set() or not self.is_enabled:
                            break
                        if self.speech_output.is_actively_speaking(self.echo_guard_s):
                            continue

                        self._process_audio(recognizer, audio)
            except Exception as exc:
                self.available = False
                self._mic_failed = True
                self.shared_state.set_voice_status(f"Mic unavailable ({type(exc).__name__})")
                print(f"[WARNING] Microphone unavailable: {exc}")
                return

            if not self.is_enabled and not self._stop_event.is_set():
                self.shared_state.set_voice_status("Muted (Press V)")

    def _process_audio(self, recognizer, audio) -> None:
        assert sr is not None
        self.shared_state.set_voice_status("Recognizing...")
        try:
            transcript = recognizer.recognize_google(audio)
        except sr.UnknownValueError:
            return
        except sr.RequestError as exc:
            self.shared_state.set_voice_status("STT offline / API error")
            print(f"[WARNING] Google Speech Recognition unavailable: {exc}")
            time.sleep(1.5)
            return
        except Exception as exc:
            self.shared_state.set_voice_status(f"STT error: {type(exc).__name__}")
            print(f"[WARNING] Speech recognition error: {exc}")
            time.sleep(1.0)
            return

        if transcript:
            self._handle_transcript(transcript)

    def _handle_transcript(self, transcript: str) -> None:
        classes = self.detector.classes if self.detector is not None else ["pen"]
        intent = parse_intent(
            transcript,
            known_classes=classes,
            gemini_fallback=self.enable_gemini_fallback,
            gemini_model=self.gemini_model,
        )
        assessment, _ = self.shared_state.get_assessment()
        prev_answer = self.shared_state.snapshot_ui().get("last_answer", "")
        answer = answer_intent(intent, assessment, detector=self.detector, last_answer=prev_answer)

        print(f"[VOICE Q] {transcript}")
        print(f"[VOICE A] {answer}")

        self.shared_state.record_exchange(transcript, answer)
        signature = assessment.state_fingerprint() if assessment is not None else None
        force_speak = intent.kind in {"exit", "help", "repeat"}
        spoken = self.speech_output.speak(
            answer,
            state_signature=signature,
            question=intent.raw_text.lower(),
            force=force_speak,
        )
        if not spoken:
            print("[VOICE] (Repeat answer suppressed because scene has not changed)")

        if intent.kind == "exit":
            self.shared_state.request_exit()

    def stop(self) -> None:
        """Stop the background voice thread cleanly."""
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        self._thread = None
