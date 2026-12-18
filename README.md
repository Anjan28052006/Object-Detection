# Object-Detection & Sankalpa — Unified Voice, Vision & Desktop Assistant

A unified workspace combining **real-time webcam object/hand-holding detection** (`Object-Detection-AI/`) with the **Sankalpa always-on wake-word voice assistant** (`sankalpa-main/`).

Say **"Sankalpa"** from anywhere on your computer to control desktop apps via Freefall, ask about what's on your screen, or launch and query your live webcam over a local TCP bridge (`127.0.0.1:47614`).

---

## Repository Structure

```text
Object-Detection/
├── README.md                  # You are here (unified overview & setup guide)
├── Object-Detection-AI/       # Real-time webcam detection, hand-holding logic, color focus & training
│   ├── main.py                # Webcam app + loopback IPC bridge (--bridge-port 47614)
│   ├── config.py              # Thresholds, everyday class list, color & holding configuration
│   ├── requirements.txt       # Python dependencies
│   ├── README.md              # Detailed Object-Detection-AI documentation
│   ├── src/                   # Camera, detector, CIELAB/HSV color, MediaPipe hands, voice & bridge
│   ├── training/              # Webcam data collector, dataset prep, pen/pencil booster & YOLO trainer
│   └── tests/                 # Offline pytest suite
└── sankalpa-main/             # Rust wake-word listener (whisper.cpp) + Freefall desktop automation
    ├── rs/                    # Sankalpa Rust CLI, listener, overlay, toast & vision bridge client
    ├── config/                # listener.toml (wake word, VAD, tracker) & config.toml (Gemini/Freefall)
    ├── src/tracker.py         # Local screen object tracker daemon
    ├── windows/               # Windows installer (install.ps1) & launchers (start-sankalpa.cmd)
    ├── README.md              # Full Sankalpa documentation
    └── windows/README.md      # Windows-specific details & debugging
```

---

## How the Two Subsystems Work Together

```text
Microphone ──▶ Sankalpa (sankalpa.exe, local whisper.cpp "base")
                  │
                  ├─▶ Camera / holding / focus / count / color queries
                  │      └─▶ TCP 127.0.0.1:47614 (rs/src/vision.rs ↔ src/vision_bridge.py)
                  │             └─▶ Object-Detection-AI (YOLO-World / custom YOLO + MediaPipe Hands + Lab/HSV color)
                  │
                  ├─▶ "Track <object>" ──▶ Local screen tracker daemon (src/tracker.py + overlay)
                  │
                  └─▶ Desktop actions & screen Q&A ──▶ Freefall (gemini:gemini-3.1-flash-lite + freefall-windows.exe)
```

---

## Prerequisites (Windows 10 / 11, 64-bit)

- **Git**
- **Python 3.11–3.13** (`3.12` recommended; `py` launcher on `PATH`)
- **Webcam & Microphone** (enabled in Windows *Settings → Privacy & security*)
- **For `sankalpa-main` native builds:**
  - **Rust** (`rustup` / `cargo`)
  - **Visual Studio 2022 Build Tools** (Desktop development with C++ + Windows 10/11 SDK)
  - **CMake** and **LLVM** (`libclang.dll` for building `whisper.cpp`)
- **Gemini API key** (or OpenRouter key; see `sankalpa-main/config/config.toml`)

---

## Quick Setup (Windows PowerShell)

> **Important:** Always clone this repository into a **fresh folder** (do not `git pull` inside an older standalone `Object-Detection-AI` clone, because the repo root now contains both `Object-Detection-AI/` and `sankalpa-main/`).

### 1. Clone the repository

```powershell
git clone https://github.com/Anjan28052006/Object-Detection.git
cd Object-Detection
```

### 2. Set up `Object-Detection-AI`

```powershell
cd Object-Detection-AI
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
deactivate
cd ..
```

*(Optional — NVIDIA GPU acceleration inside `Object-Detection-AI\.venv`:)*
```powershell
.\Object-Detection-AI\.venv\Scripts\pip.exe install --force-reinstall --no-deps --index-url https://download.pytorch.org/whl/cu126 torch torchvision
```

### 3. Set your API key & build `sankalpa-main`

Set your Gemini API key once in a PowerShell window, then open a **new** PowerShell window so the variable is loaded:

```powershell
setx GEMINI_API_KEY "YOUR_GEMINI_API_KEY"
```

Then build Sankalpa, Freefall, and the tracker environment:

```powershell
cd sankalpa-main
powershell -ExecutionPolicy Bypass -File windows\install.ps1
```

> **Tip if C: drive is low on space or tools are installed on D: drive:**
> Redirect temp/cache/Rust target directories to `D:` before running `install.ps1`:
> ```powershell
> $env:TEMP = "D:\path\to\temp"
> $env:TMP = "D:\path\to\temp"
> $env:PIP_CACHE_DIR = "D:\path\to\pip-cache"
> $env:CARGO_TARGET_DIR = "D:\path\to\ft"
> $env:LIBCLANG_PATH = "D:\path\to\llvm\bin"
> ```
> If `cargo` reports `link.exe` or `kernel32.lib` not found, load `vcvars64.bat` from your Visual Studio Build Tools installation first and ensure a Windows 10/11 SDK is installed.

---

## Running the Project

### Option A: Start the Unified Voice Assistant (`Sankalpa`) — Recommended

```powershell
cd sankalpa-main
.\windows\start-sankalpa.cmd
```

On the first start, `sankalpa.exe` downloads the Whisper `"base"` speech model (~141 MB). Once you see:

```text
model ready in ... — listening for keyword "Sankalpa"
```

Speak naturally into your microphone:

| Category | Example Voice Commands |
|---|---|
| **Webcam Lifecycle** | *"Sankalpa, open my camera"*, *"Sankalpa, start object detection"*, *"Sankalpa, close my camera"* |
| **Holding & Hands** | *"Sankalpa, am I holding a pen?"*, *"Sankalpa, what am I holding?"*, *"Sankalpa, is my hand visible?"* |
| **Scene & Counts** | *"Sankalpa, what do you see?"*, *"Sankalpa, how many pens can you see?"*, *"Sankalpa, is there a watch?"* |
| **Color & Focus** | *"Sankalpa, focus on the blue pen"*, *"Sankalpa, what color is the bottle?"*, *"Sankalpa, clear focus"* |
| **Desktop & Screen** | *"Sankalpa, what is on my screen?"*, *"Sankalpa, open Notepad and type hello"*, *"Sankalpa, track the pen"* |

### Option B: Run `Object-Detection-AI` Standalone

```powershell
cd Object-Detection-AI
.\.venv\Scripts\python.exe main.py
```

Useful flags:
- `--width 640 --height 480` — lower frame memory on 8 GB systems
- `--model yolov8s-worldv2.pt` — lighter/faster model than default `yolov8m-worldv2.pt`
- `--detector-mode auto|hybrid|custom|yolo-world` — switch between custom weights, YOLO-World, or both
- `--no-color`, `--no-small-roi`, `--fullscreen`

**Webcam Window Controls:**
- **`Q`** — Quit cleanly
- **`V`** — Mute / unmute voice listener
- **`S`** — Show & speak current status
- **`C`** / **`Esc`** — Clear active color/object focus
- **`F`** — Toggle fullscreen / windowed mode

---

## Custom Training (Improving Small-Object Detection like Pens & Pencils)

`Object-Detection-AI` uses pretrained YOLO-World out of the box (since `*.pt` and `models/` are gitignored). To train dedicated 3-class weights (`pen`, `pencil`, `marker` → `models/writing_tools_best.pt`) or everyday custom weights:

```powershell
cd Object-Detection-AI
.\.venv\Scripts\Activate.ps1

# 1. Capture & label webcam frames of your own pens/pencils/markers
python training/collect_webcam.py --preset writing_tools

# 2. Build the unified training dataset
python training/prepare_datasets.py --preset writing_tools --cleanup-cache

# 3. (Optional) Generate zoomed/rotated/occluded crops for thin pens
python training/boost_pen_pencil.py --dataset-dir datasets/writing_tools

# 4. Fine-tune YOLO (auto-detects CUDA / ROCm / MPS / CPU)
python training/train_custom.py --preset writing_tools --epochs 20
```

Once `Object-Detection-AI/models/writing_tools_best.pt` exists, `Object-Detection-AI` automatically loads in **`hybrid` mode**.

---

## Further Documentation

- [`Object-Detection-AI/README.md`](Object-Detection-AI/README.md) — full CLI flags, holding geometry details, CIELAB color pipeline, and troubleshooting
- [`sankalpa-main/README.md`](sankalpa-main/README.md) — Sankalpa architecture, Freefall modes, and live tracking
- [`sankalpa-main/windows/README.md`](sankalpa-main/windows/README.md) — Windows installation walkthrough and troubleshooting
