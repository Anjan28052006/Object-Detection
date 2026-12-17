"""Configuration settings for the Real-Time Voice-Controlled Object Detection System."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Tuple


BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"


# Broad everyday vocabulary for YOLO-World open-vocabulary object detection.
# Combines common household/office items with handheld objects (including "pen")
# so the system detects all everyday objects rather than only a single class.
DEFAULT_TARGET_CLASSES: Tuple[str, ...] = (
    # Handheld & desk objects
    "pen",
    "pencil",
    "marker",
    "highlighter",
    "notebook",
    "book",
    "paper",
    "scissors",
    "stapler",
    "ruler",
    "eraser",
    "calculator",
    "glasses",
    "keys",
    "wallet",
    "watch",
    "card",
    "coin",
    # Electronics & accessories
    "cell phone",
    "laptop",
    "computer mouse",
    "keyboard",
    "monitor",
    "tv",
    "remote",
    "headphones",
    "earbuds",
    "charger",
    "cable",
    "usb drive",
    "camera",
    "flashlight",
    # Kitchen & drinkware
    "bottle",
    "cup",
    "mug",
    "bowl",
    "plate",
    "spoon",
    "fork",
    "knife",
    "apple",
    "banana",
    "orange",
    # Bags, wearables & furniture / scene context
    "backpack",
    "handbag",
    "suitcase",
    "umbrella",
    "hat",
    "shoe",
    "chair",
    "couch",
    "desk",
    "dining table",
    "bed",
    "clock",
    "vase",
    "potted plant",
    "toothbrush",
    "teddy bear",
    "sports ball",
    "person",
)


# Classes that represent people, large furniture, or background fixtures rather
# than handheld objects. They are still detected and counted in the scene, but
# excluded from being labeled as "held" simply because a hand overlaps them.
NON_HOLDABLE_CLASSES: frozenset[str] = frozenset(
    {
        "person",
        "chair",
        "couch",
        "desk",
        "dining table",
        "bed",
        "tv",
        "monitor",
        "backpack",
        "suitcase",
    }
)


# Friendly spoken-word aliases normalized to our active vocabulary labels.
CLASS_ALIASES: dict[str, str] = {
    "phone": "cell phone",
    "smartphone": "cell phone",
    "mobile": "cell phone",
    "mobile phone": "cell phone",
    "iphone": "cell phone",
    "android": "cell phone",
    "water bottle": "bottle",
    "mouse": "computer mouse",
    "specs": "glasses",
    "eyeglasses": "glasses",
    "sunglasses": "glasses",
    "spectacles": "glasses",
    "earphones": "earbuds",
    "headset": "headphones",
    "coffee mug": "mug",
    "coffee cup": "cup",
    "teacup": "cup",
    "glass": "cup",
    "id card": "card",
    "ballpoint": "pen",
    "ballpoint pen": "pen",
    "fountain pen": "pen",
    "sharpie": "marker",
    "notepad": "notebook",
    "table": "dining table",
    "television": "tv",
    "computer screen": "monitor",
    "laptop screen": "monitor",
    "key": "keys",
    "keychain": "keys",
    "remote control": "remote",
    "bag": "backpack",
    "wire": "cable",
    "cord": "cable",
}


@dataclass
class AppConfig:
    """Central runtime configuration for camera, models, holding logic, and voice."""

    # Webcam settings
    camera_index: int = 0
    frame_width: int = 1280
    frame_height: int = 720
    camera_fps: int = 30
    window_name: str = "Real-Time Voice-Controlled Object Detection"

    # YOLO-World detector settings
    yolo_model_name: str = "yolov8s-worldv2.pt"
    confidence_threshold: float = 0.25
    yolo_image_size: int = 480
    target_classes: Tuple[str, ...] = field(default_factory=lambda: DEFAULT_TARGET_CLASSES)

    # Temporal stabilization settings (prevents flickering boxes & holding status)
    stabilizer_iou_threshold: float = 0.30
    stabilizer_max_missed_frames: int = 3
    stabilizer_min_confirm_frames: int = 2
    stabilizer_immediate_confidence: float = 0.45
    stabilizer_bbox_alpha: float = 0.55
    holding_grace_frames: int = 2

    # MediaPipe Hands settings
    max_num_hands: int = 2
    min_hand_detection_confidence: float = 0.5
    min_hand_tracking_confidence: float = 0.5
    hand_landmarker_task_path: Path = MODELS_DIR / "hand_landmarker.task"
    hand_landmarker_model_url: str = (
        "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
        "hand_landmarker/float16/1/hand_landmarker.task"
    )

    # Spatial holding threshold & occlusion settings
    holding_distance_threshold_px: float = 55.0
    uncertain_distance_margin_px: float = 20.0
    min_certain_object_confidence: float = 0.35
    edge_occlusion_margin_px: int = 8
    max_holdable_frame_area_ratio: float = 0.45

    # Voice recognition & speech output settings
    voice_enabled_on_start: bool = True
    voice_listen_timeout_s: float = 1.0
    voice_phrase_time_limit_s: float = 6.0
    voice_ambient_adjust_s: float = 0.6
    voice_pause_threshold_s: float = 0.6
    voice_echo_guard_s: float = 0.45
    speech_rate: int = 175
    speech_volume: float = 1.0
    repeat_speech_cooldown_s: float = 4.0
    enable_gemini_fallback: bool = False  # Optional; basic answers never depend on Gemini
    gemini_model: str = "gemini-2.5-flash"

    # Display colors (BGR for OpenCV)
    box_color_bgr: Tuple[int, int, int] = (0, 255, 0)
    held_box_color_bgr: Tuple[int, int, int] = (0, 220, 0)
    uncertain_box_color_bgr: Tuple[int, int, int] = (0, 200, 255)
    hand_landmark_color_bgr: Tuple[int, int, int] = (255, 180, 0)
    hand_connection_color_bgr: Tuple[int, int, int] = (255, 255, 255)
