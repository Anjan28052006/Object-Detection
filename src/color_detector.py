"""Per-detection HSV color estimation with background-ring subtraction.

Separating object detection (YOLO-World) from color classification keeps
inference fast on CPU and handles thin or similar items of different colors
(e.g., red, blue, and black pens on a desk) far more reliably than multiplying
every class prompt by every color name.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any, FrozenSet, List, Optional, Sequence, Tuple

from config import CANONICAL_COLORS, COLOR_ALIASES, COLOR_SKIP_CLASSES

try:
    import numpy as np
except ImportError:
    np = None  # type: ignore[assignment]

try:
    import cv2
except ImportError:
    cv2 = None  # type: ignore[assignment]


_CHROMATIC_COLORS: FrozenSet[str] = frozenset(
    {"red", "orange", "yellow", "green", "blue", "purple", "pink"}
)
_COLOR_TO_IDX = {name: idx for idx, name in enumerate(CANONICAL_COLORS)}


def normalize_color_name(color: Optional[str]) -> str:
    """Normalize a user or model color word to a canonical color name."""
    if not color:
        return ""
    c = " ".join(str(color).strip().lower().split())
    c = COLOR_ALIASES.get(c, c)
    return c if c in _COLOR_TO_IDX else ""


def _pixels_to_color_hist(bgr_pixels: Any) -> Any:
    """Map an (N, 3) uint8 BGR pixel array to a normalized 11-bin color histogram."""
    assert cv2 is not None and np is not None
    if bgr_pixels.size == 0:
        return np.zeros(len(CANONICAL_COLORS), dtype=np.float32)

    hsv = cv2.cvtColor(bgr_pixels.reshape(-1, 1, 3), cv2.COLOR_BGR2HSV).reshape(-1, 3)
    h = hsv[:, 0].astype(np.int16)
    s = hsv[:, 1].astype(np.int16)
    v = hsv[:, 2].astype(np.int16)

    total = float(len(h))
    hist = np.zeros(len(CANONICAL_COLORS), dtype=np.float32)

    # Chromatic vs neutral split preserves colored items under dim/soft webcam lighting
    # while keeping neutral gray walls/white highlights (low saturation) in achromatic buckets.
    is_vivid = (s >= 58) & (v >= 38)
    is_soft_color = (s >= 38) & (v >= 85)
    is_chromatic = is_vivid | is_soft_color

    is_black = (~is_chromatic) & ((v < 65) | ((v < 85) & (s < 42)))
    is_white = (~is_chromatic) & (~is_black) & (s < 38) & (v >= 178)
    is_gray = (~is_chromatic) & (~is_black) & (~is_white) & (s < 38)
    # Muted warm low-saturation dark/tan regions fall into brown
    is_muted_warm = (~is_chromatic) & (~is_black) & (~is_white) & (~is_gray)

    # Sub-classify chromatic pixels by OpenCV Hue (0..179).
    # Distinguish orange/brown and red/pink using saturation & value.
    red_mask = is_chromatic & ((h <= 8) | (h >= 167))
    pink_from_red = red_mask & (s < 120) & (v >= 155)
    red_mask = red_mask & (~pink_from_red)

    orange_range = is_chromatic & (h >= 9) & (h <= 22)
    brown_mask = (orange_range & ((v < 140) | (s < 135))) | is_muted_warm
    orange_mask = orange_range & (~brown_mask)

    yellow_mask = is_chromatic & (h >= 23) & (h <= 35)
    green_mask = is_chromatic & (h >= 36) & (h <= 84)
    blue_mask = is_chromatic & (h >= 85) & (h <= 128)
    purple_range = is_chromatic & (h >= 129) & (h <= 148)
    pink_range = is_chromatic & (h >= 149) & (h <= 166)

    dark_pink = pink_range & (v < 115)
    purple_mask = purple_range | dark_pink
    pink_mask = (pink_range & (~dark_pink)) | pink_from_red

    masks = {
        "red": red_mask,
        "orange": orange_mask,
        "yellow": yellow_mask,
        "green": green_mask,
        "blue": blue_mask,
        "purple": purple_mask,
        "pink": pink_mask,
        "brown": brown_mask,
        "black": is_black,
        "white": is_white,
        "gray": is_gray,
    }
    for name, mask in masks.items():
        hist[_COLOR_TO_IDX[name]] = float(np.count_nonzero(mask)) / total

    return hist


def _sample_inner_and_ring(
    frame: Any,
    bbox: Tuple[int, int, int, int],
    crop_margin_ratio: float = 0.16,
) -> Tuple[Any, Any]:
    """Extract subsampled BGR pixels from inside `bbox` and from a thin outer background ring."""
    assert cv2 is not None and np is not None
    frame_h, frame_w = frame.shape[:2]
    x1, y1, x2, y2 = bbox
    x1 = max(0, min(frame_w - 1, x1))
    y1 = max(0, min(frame_h - 1, y1))
    x2 = max(x1 + 1, min(frame_w, x2))
    y2 = max(y1 + 1, min(frame_h, y2))

    bw = x2 - x1
    bh = y2 - y1

    # Trim less along the thinner axis so slim objects (pens, cables, forks) keep signal.
    mx = int(bw * (crop_margin_ratio * 0.5 if bw < bh * 0.6 else crop_margin_ratio))
    my = int(bh * (crop_margin_ratio * 0.5 if bh < bw * 0.6 else crop_margin_ratio))
    ix1, iy1 = x1 + mx, y1 + my
    ix2, iy2 = x2 - mx, y2 - my
    if ix2 - ix1 < 4 or iy2 - iy1 < 4:
        ix1, iy1, ix2, iy2 = x1, y1, x2, y2

    inner = frame[iy1:iy2, ix1:ix2]
    if inner.size == 0:
        return np.empty((0, 3), dtype=np.uint8), np.empty((0, 3), dtype=np.uint8)

    # Cap crop dimensions for sub-millisecond evaluation.
    if inner.shape[0] > 48 or inner.shape[1] > 48:
        inner = cv2.resize(inner, (min(48, inner.shape[1]), min(48, inner.shape[0])), interpolation=cv2.INTER_AREA)
    inner_pixels = inner.reshape(-1, 3)

    # Outer border ring (just outside the detected bbox) estimates desk/wall background.
    pad = max(6, min(20, int(0.15 * min(bw, bh))))
    ox1 = max(0, x1 - pad)
    oy1 = max(0, y1 - pad)
    ox2 = min(frame_w, x2 + pad)
    oy2 = min(frame_h, y2 + pad)

    ring_slices: List[Any] = []
    if oy1 < y1:
        ring_slices.append(frame[oy1:y1, ox1:ox2].reshape(-1, 3))
    if y2 < oy2:
        ring_slices.append(frame[y2:oy2, ox1:ox2].reshape(-1, 3))
    if ox1 < x1:
        ring_slices.append(frame[y1:y2, ox1:x1].reshape(-1, 3))
    if x2 < ox2:
        ring_slices.append(frame[y1:y2, x2:ox2].reshape(-1, 3))

    if ring_slices:
        ring_pixels = np.concatenate(ring_slices, axis=0)
        if len(ring_pixels) > 2500:
            step = max(1, len(ring_pixels) // 2500)
            ring_pixels = ring_pixels[::step]
    else:
        ring_pixels = np.empty((0, 3), dtype=np.uint8)

    return inner_pixels, ring_pixels


def classify_bgr_crop(
    frame: Any,
    bbox: Tuple[int, int, int, int],
    crop_margin_ratio: float = 0.16,
) -> Tuple[str, float]:
    """Estimate dominant color of an object inside `bbox`.

    Subtracts a damped outer-ring background distribution and prioritizes clear
    chromatic foreground pixels so thin or diagonal items (such as pens on a
    table) keep their true body color instead of picking up desk color.
    Returns `(color_name, confidence_0_to_1)` or `("", 0.0)` if indeterminate.
    """
    if np is None or cv2 is None or frame is None or getattr(frame, "size", 0) == 0:
        return "", 0.0

    inner_px, ring_px = _sample_inner_and_ring(frame, bbox, crop_margin_ratio=crop_margin_ratio)
    if inner_px.size == 0:
        return "", 0.0

    p_in = _pixels_to_color_hist(inner_px)
    p_bg = _pixels_to_color_hist(ring_px) if ring_px.size > 0 else np.zeros_like(p_in)

    excess = np.maximum(0.0, p_in - 0.95 * p_bg)
    scores = np.zeros(len(CANONICAL_COLORS), dtype=np.float32)
    for idx, cname in enumerate(CANONICAL_COLORS):
        in_share = float(p_in[idx])
        fg_gain = float(excess[idx])
        if in_share < 0.05 or fg_gain < 0.045:
            continue
        salience = 1.35 if cname in _CHROMATIC_COLORS else 1.0
        scores[idx] = fg_gain * salience

    best_idx = int(np.argmax(scores))
    best_score = float(scores[best_idx])

    raw_top_idx = int(np.argmax(p_in))
    raw_top_share = float(p_in[raw_top_idx])

    # Avoid letting a small specular white highlight steal a large solid colored object
    if best_score > 0.0 and CANONICAL_COLORS[best_idx] == "white" and float(p_in[best_idx]) < 0.15 and raw_top_share >= 0.45:
        best_score = 0.0

    if best_score < 0.045:
        # Fallback cleanly when object fills frame or shares color with surroundings.
        best_idx = raw_top_idx
        best_score = raw_top_share
        if best_score < 0.12:
            return "", 0.0

    denom = float(np.sum(scores)) if float(np.sum(scores)) > 0 else max(1.0, float(np.sum(p_in)))
    conf = min(1.0, max(0.0, best_score / max(denom, best_score)))
    return CANONICAL_COLORS[best_idx], conf


def annotate_detection_colors(
    frame: Any,
    detections: Sequence[Any],
    enabled: bool = True,
    crop_margin_ratio: float = 0.16,
    skip_classes: FrozenSet[str] = COLOR_SKIP_CLASSES,
) -> List[Any]:
    """Attach estimated color metadata to each Detection object without mutating originals."""
    if not enabled or frame is None or cv2 is None or np is None:
        return list(detections)

    annotated: List[Any] = []
    for det in detections:
        if det.label.lower() in skip_classes:
            annotated.append(replace(det, color="", color_confidence=0.0))
            continue
        color, color_conf = classify_bgr_crop(
            frame=frame,
            bbox=det.bbox,
            crop_margin_ratio=crop_margin_ratio,
        )
        annotated.append(replace(det, color=color, color_confidence=color_conf))
    return annotated
