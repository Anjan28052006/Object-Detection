(.venv) PS C:\Users\TUF\OneDrive\Desktop\object recognition\Object-Detection-AI> bash ./git_stage_commits.sh
<3>WSL (9 - Relay) ERROR: CreateProcessCommon:735: execvpe(/bin/bash) failed: No such file or directory
(.venv) PS C:\Users\TUF\OneDrive\Desktop\object recognition\Object-Detection-AI> # Real-Time Voice-Controlled Object Detection System

A standalone, modular Python computer vision and voice assistant application that watches a live webcam feed, detects **all everyday objects** (including pens, phones, cups, bottles, notebooks, keys, etc.) using **YOLO-World**, detects hands using **MediaPipe Hands**, evaluates spatial hand–object proximity to tell whether you are actually **holding** an object or merely near it, and answers spoken questions aloud using **SpeechRecognition** and offline **pyttsx3** text-to-speech.

---

## Project Architecture

```text
Object-Detection-AI/
├── main.py                  # CLI entry point and argument parsing
├── config.py                # Central configuration, thresholds, class vocabulary & aliases
├── requirements.txt         # Python dependencies
├── README.md                # Documentation
├── .gitignore
└── src/
    ├── __init__.py
    ├── camera.py            # OpenCV webcam stream (DirectShow/default fallback + safe cleanup)
    ├── detector.py          # Single-load YOLO-World (yolov8s-worldv2.pt) multi-class detector
    ├── hand_detector.py     # MediaPipe Hands wrapper (supports both solutions & Tasks API)
    ├── holding_logic.py     # Pure spatial proximity, occlusion, & scene assessment functions
    ├── speech_output.py     # Dedicated-thread pyttsx3 TTS engine with repeat suppression
    ├── voice_assistant.py   # Background SpeechRecognition listener + intent & grounded answers
    └── application.py       # Real-time OpenCV HUD loop, keyboard controls, & lifecycle glue
```

### Data Flow
1. `WebcamStream` (`src/camera.py`) reads live BGR frames without blocking.
2. `ObjectDetector` (`src/detector.py`) loads `yolov8s-worldv2.pt` once and detects all configured open-vocabulary classes (`DEFAULT_TARGET_CLASSES` in `config.py`, plus any new object requested by voice).
3. `HandDetector` (`src/hand_detector.py`) detects up to 2 hands and extracts 21 pixel-space landmarks per hand.
4. `assess_scene()` (`src/holding_logic.py`) computes fingertip-to-box distances, landmark overlap, and partial-occlusion flags to classify each holdable object as `HELD`, `UNCERTAIN`, `VISIBLE_NOT_HELD`, `HAND_UNAVAILABLE`, or `SCENE_OBJECT`.
5. `ObjectDetectionApp` (`src/application.py`) updates `SharedDetectionState` and renders the OpenCV HUD.
6. `VoiceAssistant` (`src/voice_assistant.py`) listens in a separate daemon thread, maps spoken questions to intents, retrieves the latest `SceneAssessment` from `SharedDetectionState` (never guessing), and queues non-repetitive responses to `SpeechOutput` (`src/speech_output.py`).

---

## Installation (Windows PowerShell)

**Recommended Python:** Python **3.11** (official prebuilt `mediapipe` wheels work out of the box). Python 3.13+ is also supported with `audioop-lts` / `standard-aifc` in `requirements.txt` and MediaPipe's `HandLandmarker` fallback.

```powershell
# 1. Navigate into the project folder
cd "c:\Users\TUF\OneDrive\Desktop\object recognition\Object-Detection-AI"

# 2. Create and activate a virtual environment (Python 3.11 preferred; works on 3.13 too)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 3. Upgrade pip and install dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt
```

> **Note on PyAudio (Windows):** `pip install PyAudio` installs prebuilt wheels on Windows for Python 3.11–3.13. If you encounter an installation error, update `pip` first or install without microphone support and pass `--no-voice`.
> **First launch internet requirement:** On the very first run, Ultralytics downloads `yolov8s-worldv2.pt` and CLIP text encoder assets (and MediaPipe downloads `hand_landmarker.task` if using the newer Tasks API). Subsequent runs use the cached model files.

---

## How to Run

```powershell
# Standard launch (webcam + all-object detection + hands + voice assistant)
python main.py

# Optional flags:
python main.py --camera 0 --conf 0.30 --hold-threshold 60
python main.py --no-voice                  # Start muted (press V in window to enable)
python main.py --classes pen cup phone     # Restrict detection to specific classes
```

### Keyboard Controls (inside the OpenCV window)
| Key | Action |
|---|---|
| **`Q`** | Quit and release webcam/threads cleanly |
| **`V`** | Toggle voice recognition ON / OFF (muted) |
| **`S`** | Show and speak the current detection status |

---

## Testing Voice Commands

Once the window opens and the HUD shows `Voice: Listening...`, speak clearly into your microphone:

| Example Question | Grounded Response Behavior |
|---|---|
| *"What is on screen?"* / *"What are there on screen?"* / *"What objects can you see?"* | Lists all detected objects and their counts (e.g., *"I can see 1 pen, 1 cell phone, and 1 person."*) |
| *"Am I holding a pen?"* | Answers *"Yes, you are holding a pen."* ONLY when a pen is spatially associated with an unobstructed hand; otherwise says *"I can see a pen, but it does not appear to be held."* or *"No, I cannot detect a pen."* |
| *"What am I holding?"* | Reports whichever holdable object(s) are currently in your hand. |
| *"Am I holding my phone?"* | Checks `cell phone` holding status (using spoken aliases in `config.py`). |
| *"Is there a pen?"* / *"Is there a cup?"* | Reports whether the requested object is visible. |
| *"Are there two pens?"* / *"How many bottles?"* | Checks exact object count in the latest frame. |
| *"Is my hand visible?"* | Reports how many hands MediaPipe currently sees. |
| *"What is the status?"* | Summarizes objects, hand visibility, and held items. |
| *"Help"* / *"Repeat"* | Lists example voice questions or repeats the last spoken answer. |
| *"Quit"* / *"Exit"* | Speaks goodbye and shuts down cleanly. |

> **Dynamic Open-Vocabulary Lookup:** If you ask about an item not yet in `DEFAULT_TARGET_CLASSES` (for example, *"Can you see a stapler?"* or *"Do you see a banana?"*), the assistant dynamically registers that class on the running YOLO-World detector so subsequent frames detect it.

---

## How Hand–Object Spatial Association Works

A visible object is **never** assumed to be held just because it is in the camera frame:

1. **Non-holdable Scene Filtering:** Large scene classes (`person`, `chair`, `desk`, `dining table`, `couch`, `monitor`, etc.) or bounding boxes covering more than `45%` of the frame are classified as `SCENE_OBJECT` so your hand in front of your own torso or desk isn't misclassified as "holding a person".
2. **Distance to Hand Landmarks:** For every holdable object bounding box `(x1, y1, x2, y2)`, `holding_logic.py` computes the Euclidean pixel distance from all 21 MediaPipe hand landmarks (and specifically the **5 fingertips**: thumb `#4`, index `#8`, middle `#12`, ring `#16`, pinky `#20`) to the box boundary (`0.0` px when inside the box), plus box overlap ratio.
3. **Configurable Threshold:** If the closest fingertip distance is within `holding_distance_threshold_px` (default `55.0` px), or at least 2 landmarks sit inside the box, it qualifies as a holding candidate.
4. **Partial-Occlusion & Uncertainty Guard:** If either the hand or object touches the frame edge (`edge_occlusion_margin_px`), has borderline confidence (`< 0.35` for objects or `< 0.65` for hands), or sits in the borderline margin zone (`55–75` px), the verdict is **`UNCERTAIN`** instead of claiming a definite `"Yes"`.

---

## Known Limitations

- **Google Speech Recognition requires internet access:** `SpeechRecognition`'s `recognize_google()` sends audio snippets to Google's web STT endpoint. If offline, video detection continues working and the HUD displays `Voice: STT offline / API error`.
- **2D monocular depth ambiguity:** Because a standard webcam has no depth sensor, placing an object on a table directly behind your hand in 2D image space can visually overlap the hand landmarks and appear close in pixel distance.
- **CPU speed with large class lists:** Running YOLO-World on CPU at `640` px across ~65 classes runs comfortably at interactive frame rates on modern CPUs, though FPS will be lower than GPU inference. Use `--classes` to narrow the list if you want higher FPS on slower hardware.
- **MediaPipe Python version differences:** Python 3.11 uses `mp.solutions.hands` directly. On Python 3.13+, `mediapipe` may require the newer `HandLandmarker` Tasks API (which automatically downloads `hand_landmarker.task` into `models/` on first launch).

---

## Troubleshooting

| Issue | Solution |
|---|---|
| **`Unable to access webcam at index 0`** | Close other apps using the camera (Zoom, Teams, Camera app), check Windows **Settings → Privacy & security → Camera**, or try `python main.py --camera 1`. |
| **`Mic unavailable` or `PyAudio` error** | Ensure your microphone is plugged in and permitted under Windows **Settings → Privacy & security → Microphone**. Reinstall `pip install PyAudio` or run `python main.py --no-voice`. |
| **`No module named 'audioop'` on Python 3.13** | Run `pip install audioop-lts standard-aifc` (already included in `requirements.txt` for Python ≥ 3.13). |
| **`Hand detection unavailable`** | Verify `mediapipe` installed cleanly (`python -c "import mediapipe"`). On Python 3.13, verify internet access on the first run so `hand_landmarker.task` can download into `models/`. |
| **YOLO-World fails to load** | Verify internet access on the first run so Ultralytics can download `yolov8s-worldv2.pt` and CLIP weights. |
| **No spoken audio on Windows** | Make sure Windows volume is up and `pywin32` is installed (`pip install pywin32`), which `pyttsx3` uses for SAPI5 speech synthesis. |
