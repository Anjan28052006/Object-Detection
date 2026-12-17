# Real-Time Voice-Controlled Object Detection System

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
├── tests/                   # Automated pytest unit test suite
└── src/
    ├── __init__.py
    ├── camera.py            # OpenCV webcam stream (Windows MSMF/DirectShow fallback + cleanup)
    ├── color_detector.py    # Fast HSV color classification with background-ring subtraction
    ├── detector.py          # Single-load YOLO-World (yolov8m-worldv2.pt) multi-class detector
    ├── hand_detector.py     # MediaPipe Hands wrapper (VIDEO mode / solutions fallback)
    ├── holding_logic.py     # Resolution-independent HELD / NOT_HELD / UNKNOWN holding logic
    ├── speech_output.py     # Dedicated-thread pyttsx3 TTS engine with repeat suppression
    ├── voice_assistant.py   # Background SpeechRecognition listener + intent & grounded answers
    └── application.py       # Real-time OpenCV HUD loop, keyboard controls, & lifecycle glue
```

### Data Flow
1. `WebcamStream` (`src/camera.py`) reads live BGR frames with `BUFFERSIZE = 1` without blocking.
2. `ObjectDetector` (`src/detector.py`) loads `yolov8m-worldv2.pt` once and detects all configured open-vocabulary classes (`DEFAULT_TARGET_CLASSES` in `config.py`, plus any new object requested by voice).
3. `annotate_detection_colors()` (`src/color_detector.py`) estimates dominant object color in HSV with outer-ring background subtraction, and `DetectionStabilizer` smooths bounding boxes and color votes.
4. `HandDetector` (`src/hand_detector.py`) downscales frames up to `hand_inference_max_width` (`640` px), runs MediaPipe Hands (`RunningMode.VIDEO` with monotonic timestamps when supported), and projects 21 landmarks back to original frame pixels.
5. `assess_scene()` (`src/holding_logic.py`) computes hand-size-normalized landmark distances, grip geometry, and partial-occlusion guards to produce explicit **`HELD`**, **`NOT_HELD`**, or **`UNKNOWN`** outcomes.
6. `ObjectDetectionApp` (`src/application.py`) updates `SharedDetectionState` asynchronously and renders the OpenCV HUD using single-copy ROI blending (`render_hud`).
7. `VoiceAssistant` (`src/voice_assistant.py`) listens in a dedicated thread, parses single/multi-word/compound color queries, reads the latest `SceneAssessment` (never guessing), and sends non-repetitive answers to `SpeechOutput` (`src/speech_output.py`).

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
> **First launch internet requirement:** On the very first run, Ultralytics downloads `yolov8m-worldv2.pt` and CLIP text encoder assets (and MediaPipe downloads `hand_landmarker.task` if using the newer Tasks API). Subsequent runs use the cached model files.

---

## How to Run

```powershell
# Standard launch (webcam + all-object detection + hands + voice assistant)
python main.py

# Optional flags:
python main.py --camera 0 --width 1280 --height 720 --imgsz 640 --conf 0.14
python main.py --hand-conf 0.55 --hold-norm 0.35 --mic-index 0
python main.py --fullscreen                # Launch directly in full-screen display mode
python main.py --no-voice                  # Start muted (press V in window to enable)
python main.py --no-color                  # Disable HSV color prefixing
python main.py --classes pen cup bottle    # Restrict detection to specific classes
```

## Configuration Options

All runtime settings live in `AppConfig` (`config.py`), with key settings exposed in `main.py`:

| Setting / CLI Flag | Default | Purpose |
|---|---|---|
| `yolo_model_name` / `--model` | `"yolov8m-worldv2.pt"` | Open-vocabulary YOLO-World weights path |
| `yolo_image_size` / `--imgsz` | `640` | YOLO input image size (smaller = higher FPS) |
| `confidence_threshold` / `--conf` | `0.14` | Base object confidence (`0.05`–`0.95`; `0.22` normal, `0.34` phones/scene) |
| `frame_width`, `frame_height` / `--width`, `--height` | `1280`, `720` | Requested webcam capture resolution |
| `fullscreen` / `--fullscreen` | `False` | Start in full-screen display (`F` toggles anytime; resizable window by default) |
| `min_hand_detection_confidence` / `--hand-conf` | `0.5` | Minimum MediaPipe hand confidence |
| `holding_norm_threshold` / `--hold-norm` | `0.35` | Hand-size-normalized grip distance limit |
| `holding_distance_threshold_px` / `--hold-threshold` | `55.0` | Holding sensitivity scale around baseline `55.0` |
| `voice_mic_device_index` / `--mic-index` | `None` | Optional microphone device index |
| `voice_enabled_on_start` / `--no-voice` | `True` | Start with microphone listener active/muted |
| `enable_color_detection` / `--no-color` | `True` | Attach HSV object colors & color focus matching |

### Keyboard & HUD Controls (inside the OpenCV window)
| Control | Action |
|---|---|
| **`Q`** | Quit and release webcam/threads cleanly |
| **`V`** | Toggle voice recognition ON / OFF (muted) |
| **`S`** | Show and speak the current detection status |
| **`C`** / **`Esc`** / click **`[X] Remove Focus`** | Remove active color/object focus and show all objects normally |
| **`F`** | Toggle Fullscreen / Resizable Window |

---

## Testing Voice Commands

Once the window opens and the HUD shows `Voice: Listening...`, speak clearly into your microphone:

| Example Question | Grounded Response Behavior |
|---|---|
| *"Focus on the red pen"* / *"Only track blue"* | Highlights matching items brightly, dims all other objects in gray, and scopes follow-ups (*"Am I holding it?"*) |
| *"Show all"* / *"Clear focus"* / *"Remove focus"* | Removes the focus filter and restores normal display |
| *"What colors do you see?"* / *"What color is the pen?"* | Reports detected colors of visible or held items |
| *"Am I holding the blue pen?"* | Checks holding specifically on that color + object (multi-word targets supported, e.g., *"red cell phone"*) |
| *"What is on screen?"* / *"What are there on screen?"* / *"What objects can you see?"* | Lists all detected objects with color and counts (e.g., *"I can see 1 red pen, 1 blue pen, and 1 person."*) |
| *"Am I holding a pen?"* | Answers *"Yes, you are holding a pen."* ONLY when a pen is spatially associated with an unobstructed hand; otherwise says *"I can see a pen, but it does not appear to be held."* or *"No, I cannot detect a pen."* |
| *"What am I holding?"* | Reports whichever holdable object(s) are currently in your hand. |
| *"Am I holding my phone?"* | Checks `cell phone` holding status (using spoken aliases in `config.py`). |
| *"Is there a pen?"* / *"Is there a cup?"* | Reports whether the requested object is visible. |
| *"Are there two pens?"* / *"How many pens can you see?"* | Checks exact object count or lists matching items in the latest frame. |
| *"Is there a red pen and a blue pen?"* | Checks compound multi-color queries individually without guessing. |
| *"Is my hand visible?"* | Reports how many hands MediaPipe currently sees. |
| *"What is the status?"* | Summarizes objects, hand visibility, and held items. |
| *"Help"* / *"Repeat"* | Lists example voice questions or repeats the last spoken answer. |
| *"Quit"* / *"Exit"* | Speaks goodbye and shuts down cleanly. |

> **Dynamic Open-Vocabulary Lookup:** If you ask about an item not yet in `DEFAULT_TARGET_CLASSES` (for example, *"Can you see a stapler?"* or *"Do you see a banana?"*), the assistant dynamically registers that class on the running YOLO-World detector so subsequent frames detect it.

---

## How Hand–Object Spatial Association Works

A visible object is **never** assumed to be held just because its bounding box is near a hand. Every detected object receives an explicit three-state holding verdict (`HELD`, `NOT_HELD`, or `UNKNOWN`):

1. **Non-holdable Scene Filtering:** Large scene classes (`person`, `chair`, `desk`, `dining table`, `couch`, `monitor`, etc.) or bounding boxes covering more than `45%` of the frame are classified as `SCENE_OBJECT` (`NOT_HELD`).
2. **Resolution-Independent Hand Scale:** `compute_hand_reference_size()` computes each hand's geometric span in pixels using the wrist-to-middle-MCP palm distance and hand bounding box, then normalizes all landmark-to-box distances by that hand span so thresholds behave consistently across `480p`, `720p`, and `1080p` streams as well as near vs. far hands.
3. **Grip Geometry (`HELD`):** An unobstructed object is marked **`HELD`** only when landmark geometry shows active engagement within `holding_norm_threshold` (default `0.35`): thumb-to-finger pinch (`#4` + another fingertip), two or more fingertips gripping near the box, or at least 2 landmarks inside the box with a fingertip close by.
4. **Insufficient Evidence or Occlusion (`UNKNOWN`):** If the object is near a hand without grip evidence (e.g., an open palm resting beside a pen on a table), if either the hand or object touches the resolution-scaled frame border or has borderline confidence (`< 0.20` for objects or `< 0.65` for hands), or if hand tracking is unavailable, the verdict is **`UNKNOWN`** and voice Q&A never reports `"Yes"`.
5. **Separated / No Hand (`NOT_HELD`):** When no hand is visible or all hands are outside the uncertainty margin, the verdict is **`NOT_HELD`**.

---

## Automated Tests

Install `pytest` inside your `.venv` (if not already present) and run the offline test suite (no webcam or microphone needed):

```powershell
pip install pytest
pytest -v
```

---

## Known Limitations

- **Google Speech Recognition requires internet access:** `SpeechRecognition`'s `recognize_google()` sends audio snippets to Google's web STT endpoint. If offline, video detection continues working and the HUD displays `Voice: STT offline / API error`.
- **2D monocular depth ambiguity:** Because a standard webcam has no depth sensor, placing a hand directly in front of or behind a pen resting on a table in 2D image space can still align fingertips with the box and appear held or `UNKNOWN`.
- **Dynamic lighting & HSV colors:** Strong warm/yellow indoor lighting or heavy glare on glossy plastics can shift HSV color classifications; dimming/focus thresholds assume typical neutral indoor lighting.
- **CPU speed with large class lists:** Running YOLO-World (`yolov8m-worldv2.pt`) on CPU at `640` px across `55` pruned classes runs at ~5–6 inference FPS while the camera display stays smooth, though lower-spec CPUs may benefit from `--classes pen cup bottle` or `--imgsz 448`.
- **MediaPipe Python version differences:** Python 3.11 uses `mp.solutions.hands` directly. On Python 3.13+, `mediapipe` uses the newer `HandLandmarker` Tasks API (`RunningMode.VIDEO` with automatic fallback to `IMAGE`, downloading `hand_landmarker.task` into `models/` on first launch).

---

## Troubleshooting

| Issue | Solution |
|---|---|
| **`Unable to access webcam at index 0`** | Close other apps using the camera (Zoom, Teams, Camera app), check Windows **Settings → Privacy & security → Camera**, or try `python main.py --camera 1`. |
| **`Mic unavailable` or `PyAudio` error** | Ensure your microphone is plugged in and permitted under Windows **Settings → Privacy & security → Microphone**. Reinstall `pip install PyAudio` or run `python main.py --no-voice`. |
| **`No module named 'audioop'` on Python 3.13** | Run `pip install audioop-lts standard-aifc` (already included in `requirements.txt` for Python ≥ 3.13). |
| **`Hand detection unavailable`** | Verify `mediapipe` installed cleanly (`python -c "import mediapipe"`). On Python 3.13, verify internet access on the first run so `hand_landmarker.task` can download into `models/`. |
| **YOLO-World fails to load** | Verify internet access on the first run so Ultralytics can download `yolov8m-worldv2.pt` and CLIP weights. |
| **No spoken audio on Windows** | Make sure Windows volume is up and `pywin32` is installed (`pip install pywin32`), which `pyttsx3` uses for SAPI5 speech synthesis. |
