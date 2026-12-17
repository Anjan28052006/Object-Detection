"""Open-vocabulary object detection using Ultralytics YOLO-World."""

from __future__ import annotations

from dataclasses import dataclass, field
import gc
from pathlib import Path
import threading
from typing import Any, Dict, FrozenSet, Iterable, List, Optional, Sequence, Tuple

from config import (
    BASE_DIR,
    DETECTION_LABEL_ALIASES,
    HIGH_CONFIDENCE_CLASSES,
    HIGH_CONFIDENCE_MIN_SCORE,
    NORMAL_OBJECT_MIN_SCORE,
    OVERLAP_CONFLICT_GROUPS,
    SMALL_HANDHELD_CLASSES,
)

try:
    import numpy as np
except ImportError:
    np = None  # type: ignore[assignment]

try:
    import cv2
except ImportError:
    cv2 = None  # type: ignore[assignment]

try:
    from ultralytics import YOLOWorld
except ImportError as exc:  # pragma: no cover - surfaced cleanly at runtime
    YOLOWorld = None  # type: ignore[assignment]
    _ULTRALYTICS_IMPORT_ERROR: Optional[Exception] = exc
else:
    _ULTRALYTICS_IMPORT_ERROR = None


class DetectorError(RuntimeError):
    """Raised when the YOLO-World model cannot be loaded or queried."""


@dataclass(frozen=True)
class Detection:
    """Single detected object in image pixel coordinates."""

    label: str
    confidence: float
    bbox: Tuple[int, int, int, int]  # (x1, y1, x2, y2)
    color: str = ""
    color_confidence: float = 0.0

    @property
    def display_name(self) -> str:
        """Human-friendly label prefixed with color when available."""
        return f"{self.color} {self.label}" if self.color else self.label

    @property
    def center(self) -> Tuple[float, float]:
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)

    @property
    def width(self) -> int:
        return max(0, self.bbox[2] - self.bbox[0])

    @property
    def height(self) -> int:
        return max(0, self.bbox[3] - self.bbox[1])

    @property
    def area(self) -> int:
        return self.width * self.height


def normalize_class_list(classes: Sequence[str]) -> List[str]:
    """Return deduplicated, lowercased, non-empty class labels preserving order."""
    seen: set[str] = set()
    cleaned: List[str] = []
    for raw in classes:
        label = " ".join(str(raw).strip().lower().split())
        if label and label not in seen:
            seen.add(label)
            cleaned.append(label)
    return cleaned


def _same_conflict_group(
    label_a: str,
    label_b: str,
    conflict_groups: Sequence[FrozenSet[str]],
) -> bool:
    if label_a == label_b:
        return True
    return any(label_a in grp and label_b in grp for grp in conflict_groups)


def extract_detections(
    results: Sequence,
    class_names: Sequence[str],
    confidence_threshold: float = 0.25,
    label_aliases: Optional[Dict[str, str]] = None,
    same_label_nms_iou: float = 0.50,
    high_conf_classes: Optional[Sequence[str] | FrozenSet[str]] = None,
    high_conf_min_score: float = 0.28,
    small_classes: Optional[Sequence[str] | FrozenSet[str]] = None,
    normal_min_score: float = 0.18,
    conflict_groups: Sequence[FrozenSet[str]] = OVERLAP_CONFLICT_GROUPS,
) -> List[Detection]:
    """Convert Ultralytics prediction output into structured Detection objects.

    Separated from the model instance so detection parsing can be unit-tested
    independently without downloading weights.
    """
    if not results:
        return []

    first = results[0]
    boxes = getattr(first, "boxes", None)
    if boxes is None or len(boxes) == 0:
        return []

    # Ultralytics exposes tensors or arrays via .xyxy, .conf, .cls.
    xyxy_raw = boxes.xyxy.cpu().numpy() if hasattr(boxes.xyxy, "cpu") else np.asarray(boxes.xyxy)
    conf_raw = boxes.conf.cpu().numpy() if hasattr(boxes.conf, "cpu") else np.asarray(boxes.conf)
    cls_raw = boxes.cls.cpu().numpy() if hasattr(boxes.cls, "cpu") else np.asarray(boxes.cls)

    names_map = getattr(first, "names", None)
    detections: List[Detection] = []

    for coords, conf_val, cls_val in zip(xyxy_raw, conf_raw, cls_raw):
        conf = float(conf_val)
        if conf < confidence_threshold:
            continue
        cls_idx = int(cls_val)
        if isinstance(names_map, dict) and cls_idx in names_map:
            label = str(names_map[cls_idx]).lower()
        elif 0 <= cls_idx < len(class_names):
            label = str(class_names[cls_idx]).lower()
        else:
            label = f"class_{cls_idx}"

        if label_aliases:
            label = label_aliases.get(label, label)

        if high_conf_classes and label in high_conf_classes:
            if conf < max(confidence_threshold, high_conf_min_score):
                continue
        elif small_classes is not None and label not in small_classes:
            if conf < max(confidence_threshold, normal_min_score):
                continue

        x1, y1, x2, y2 = (int(round(v)) for v in coords[:4])
        if x2 <= x1 or y2 <= y1:
            continue
        detections.append(Detection(label=label, confidence=conf, bbox=(x1, y1, x2, y2)))

    detections.sort(key=lambda d: d.confidence, reverse=True)
    if (label_aliases or conflict_groups) and len(detections) > 1:
        # Collapse duplicate detections from synonym prompts or same-box stick lookalikes.
        deduped: List[Detection] = []
        for det in detections:
            if any(
                _same_conflict_group(kept.label, det.label, conflict_groups)
                and bbox_iou(kept.bbox, det.bbox) >= same_label_nms_iou
                for kept in deduped
            ):
                continue
            deduped.append(det)
        return deduped
    return detections


def summarize_detections(detections: Sequence[Detection]) -> Dict[str, int]:
    """Count detections per base object label."""
    counts: Dict[str, int] = {}
    for det in detections:
        counts[det.label] = counts.get(det.label, 0) + 1
    return counts


def summarize_colored_detections(detections: Sequence[Detection]) -> Dict[str, int]:
    """Count detections per color-qualified display name (e.g., 'red pen')."""
    counts: Dict[str, int] = {}
    for det in detections:
        key = det.display_name
        counts[key] = counts.get(key, 0) + 1
    return counts


def bbox_iou(box_a: Tuple[int, int, int, int], box_b: Tuple[int, int, int, int]) -> float:
    """Compute Intersection-over-Union between two (x1, y1, x2, y2) boxes."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = float((ix2 - ix1) * (iy2 - iy1))
    area_a = max(1.0, float((ax2 - ax1) * (ay2 - ay1)))
    area_b = max(1.0, float((bx2 - bx1) * (by2 - by1)))
    return inter / (area_a + area_b - inter)


@dataclass
class _TrackedObject:
    label: str
    confidence: float
    bbox: Tuple[float, float, float, float]
    hits: int = 1
    missed: int = 0
    color_votes: Dict[str, float] = field(default_factory=dict)

    def add_color_vote(self, color: str, confidence: float) -> None:
        for key in list(self.color_votes.keys()):
            self.color_votes[key] *= 0.72
            if self.color_votes[key] < 0.05:
                del self.color_votes[key]
        if color:
            weight = max(0.25, float(confidence))
            self.color_votes[color] = self.color_votes.get(color, 0.0) + weight

    @property
    def best_color(self) -> Tuple[str, float]:
        if not self.color_votes:
            return "", 0.0
        total = sum(self.color_votes.values())
        best_name, best_weight = max(self.color_votes.items(), key=lambda kv: kv[1])
        return best_name, (best_weight / total if total > 0 else 0.0)


class DetectionStabilizer:
    """Smooths bounding boxes, color tags, and suppresses brief 1-frame flickers."""

    def __init__(
        self,
        iou_threshold: float = 0.30,
        max_missed_frames: int = 3,
        min_confirm_frames: int = 2,
        immediate_confidence: float = 0.45,
        bbox_alpha: float = 0.55,
    ) -> None:
        self.iou_threshold = iou_threshold
        self.max_missed_frames = max_missed_frames
        self.min_confirm_frames = min_confirm_frames
        self.immediate_confidence = immediate_confidence
        self.bbox_alpha = bbox_alpha
        self._tracks: List[_TrackedObject] = []

    def update(self, detections: Sequence[Detection]) -> List[Detection]:
        """Match current frame detections to active tracks and return stabilized detections."""
        matched_tracks: set[int] = set()
        unmatched_dets: List[Detection] = []

        # Greedy matching by highest confidence detection to best matching same-label track.
        for det in detections:
            best_idx: Optional[int] = None
            best_score = -1.0
            det_cx, det_cy = det.center
            det_thin = min(det.width, det.height) <= 60
            for t_idx, tr in enumerate(self._tracks):
                if t_idx in matched_tracks or tr.label != det.label:
                    continue
                tr_box = (int(round(tr.bbox[0])), int(round(tr.bbox[1])), int(round(tr.bbox[2])), int(round(tr.bbox[3])))
                iou = bbox_iou(det.bbox, tr_box)
                tr_thin = min(tr_box[2] - tr_box[0], tr_box[3] - tr_box[1]) <= 60
                if iou < self.iou_threshold:
                    # Thin/long handheld objects (e.g. horizontal pens) shift across frames;
                    # scale center-distance tolerance to object length instead of a fixed 48 px.
                    if not (det_thin or tr_thin):
                        continue
                    tr_w = tr_box[2] - tr_box[0]
                    tr_h = tr_box[3] - tr_box[1]
                    max_shift = max(64.0, 0.45 * max(det.width, det.height, tr_w, tr_h))
                    tr_cx = (tr_box[0] + tr_box[2]) / 2.0
                    tr_cy = (tr_box[1] + tr_box[3]) / 2.0
                    dist_sq = (det_cx - tr_cx) ** 2 + (det_cy - tr_cy) ** 2
                    if dist_sq > max_shift * max_shift:
                        continue
                    match_score = 0.05 * (1.0 - min(1.0, (dist_sq ** 0.5) / max_shift))
                else:
                    match_score = iou
                # Slightly prefer tracks sharing the same color when similar boxes overlap.
                tr_color, _ = tr.best_color
                tie_boost = 0.05 if (det.color and tr_color == det.color) else 0.0
                score = match_score + tie_boost
                if score > best_score:
                    best_score = score
                    best_idx = t_idx

            if best_idx is not None:
                matched_tracks.add(best_idx)
                tr = self._tracks[best_idx]
                a = self.bbox_alpha
                tr.bbox = (
                    a * det.bbox[0] + (1.0 - a) * tr.bbox[0],
                    a * det.bbox[1] + (1.0 - a) * tr.bbox[1],
                    a * det.bbox[2] + (1.0 - a) * tr.bbox[2],
                    a * det.bbox[3] + (1.0 - a) * tr.bbox[3],
                )
                tr.confidence = a * det.confidence + (1.0 - a) * tr.confidence
                tr.add_color_vote(det.color, det.color_confidence)
                tr.hits += 1
                tr.missed = 0
            else:
                unmatched_dets.append(det)

        for t_idx, tr in enumerate(self._tracks):
            if t_idx not in matched_tracks:
                tr.missed += 1

        for det in unmatched_dets:
            tr = _TrackedObject(
                label=det.label,
                confidence=det.confidence,
                bbox=(float(det.bbox[0]), float(det.bbox[1]), float(det.bbox[2]), float(det.bbox[3])),
            )
            tr.add_color_vote(det.color, det.color_confidence)
            self._tracks.append(tr)

        self._tracks = [tr for tr in self._tracks if tr.missed <= self.max_missed_frames]

        stabilized: List[Detection] = []
        for tr in self._tracks:
            confirmed = tr.hits >= self.min_confirm_frames or tr.confidence >= self.immediate_confidence
            if not confirmed:
                continue
            x1, y1, x2, y2 = (int(round(v)) for v in tr.bbox)
            if x2 > x1 and y2 > y1:
                best_color, best_color_conf = tr.best_color
                stabilized.append(
                    Detection(
                        label=tr.label,
                        confidence=tr.confidence,
                        bbox=(x1, y1, x2, y2),
                        color=best_color,
                        color_confidence=best_color_conf,
                    )
                )

        stabilized.sort(key=lambda d: d.confidence, reverse=True)
        return stabilized

    def reset(self) -> None:
        self._tracks.clear()


def draw_detections(
    frame: Any,
    detections: Sequence[Detection],
    status_tags: Optional[Dict[int, str]] = None,
    box_color: Tuple[int, int, int] = (0, 255, 0),
    uncertain_color: Tuple[int, int, int] = (0, 200, 255),
    dimmed_color: Tuple[int, int, int] = (115, 115, 115),
    focused_color: Optional[Tuple[int, int, int]] = None,
    copy: bool = True,
) -> Any:
    """Draw bounding boxes, color-qualified labels, and confidence scores onto a BGR frame."""
    if cv2 is None:
        raise RuntimeError("OpenCV is required to draw detections.")

    output = frame.copy() if copy else frame
    status_tags = status_tags or {}

    # Draw dimmed background items first so focused/held targets always stand out on top.
    draw_order = sorted(
        enumerate(detections),
        key=lambda item: 0 if status_tags.get(item[0], "") == "DIMMED" else 1,
    )

    for idx, det in draw_order:
        x1, y1, x2, y2 = det.bbox
        tag = status_tags.get(idx, "")

        if tag == "DIMMED":
            color = dimmed_color
            thickness = 1
            font_scale = 0.44
            text_color = (185, 185, 185)
            badge_bg = (48, 48, 52)
            caption = f"{det.display_name} {det.confidence:.2f}"
        else:
            if tag in {"UNCERTAIN", "UNKNOWN"}:
                color = uncertain_color
            elif tag == "FOCUSED" and focused_color is not None:
                color = focused_color
            else:
                color = box_color
            thickness = 3 if tag in {"HELD", "FOCUSED"} else 2
            font_scale = 0.55
            text_color = (0, 0, 0)
            badge_bg = color
            caption = f"{det.display_name} {det.confidence:.2f}"
            if tag:
                caption = f"{caption} [{tag}]"

        cv2.rectangle(output, (x1, y1), (x2, y2), color, thickness)

        (text_w, text_h), baseline = cv2.getTextSize(caption, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness if tag != "DIMMED" else 1)
        label_y = max(text_h + 8, y1)
        cv2.rectangle(
            output,
            (x1, label_y - text_h - 8),
            (x1 + text_w + 8, label_y + baseline - 2),
            badge_bg,
            -1,
        )
        cv2.putText(
            output,
            caption,
            (x1 + 4, label_y - 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            text_color,
            1 if tag == "DIMMED" else 2,
            cv2.LINE_AA,
        )

    return output


class ObjectDetector:
    """Loads YOLO-World once and runs thread-safe open-vocabulary inference."""

    def __init__(
        self,
        model_name: str = "yolov8s-worldv2.pt",
        target_classes: Sequence[str] = ("pen",),
        confidence_threshold: float = 0.25,
        image_size: int = 640,
    ) -> None:
        self.model_name = model_name
        self.confidence_threshold = confidence_threshold
        self.image_size = image_size
        self._classes: List[str] = normalize_class_list(target_classes) or ["pen"]
        self._model = None
        self._lock = threading.Lock()

    @property
    def classes(self) -> List[str]:
        with self._lock:
            return list(self._classes)

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def load(self) -> None:
        """Load the YOLO-World model exactly once and encode the active class prompts."""
        with self._lock:
            if self._model is not None:
                return
            if YOLOWorld is None:
                raise DetectorError(
                    "Ultralytics is not installed. Run 'pip install ultralytics'. "
                    f"Original error: {_ULTRALYTICS_IMPORT_ERROR}"
                )
            try:
                model_path = Path(self.model_name)
                if not model_path.is_absolute() and (BASE_DIR / model_path).is_file():
                    resolved_model = str(BASE_DIR / model_path)
                else:
                    resolved_model = self.model_name
                model = YOLOWorld(resolved_model)
                model.set_classes(list(self._classes))
                gc.collect()
                self._model = model
            except Exception as exc:
                raise DetectorError(
                    f"Failed to load YOLO-World model '{self.model_name}'. "
                    "If this is the first run, verify your internet connection so weights "
                    f"and text embeddings can be downloaded. Details: {exc}"
                ) from exc

    def set_classes(self, classes: Iterable[str]) -> List[str]:
        """Update the active YOLO-World vocabulary dynamically."""
        cleaned = normalize_class_list(list(classes))
        if not cleaned:
            raise ValueError("At least one target object class must be provided.")
        with self._lock:
            self._classes = cleaned
            if self._model is not None:
                try:
                    self._model.set_classes(list(self._classes))
                    gc.collect()
                except Exception as exc:
                    raise DetectorError(f"Failed to update YOLO-World classes: {exc}") from exc
            return list(self._classes)

    def add_class(self, label: str) -> Tuple[bool, List[str]]:
        """Add a new class label to the vocabulary if not already present.

        Returns (added_now, updated_class_list).
        """
        normalized = normalize_class_list([label])
        if not normalized:
            return False, self.classes
        target = normalized[0]
        with self._lock:
            if target in self._classes:
                return False, list(self._classes)
            updated = [*self._classes, target]
            if self._model is not None:
                try:
                    self._model.set_classes(list(updated))
                    gc.collect()
                except Exception as exc:
                    raise DetectorError(f"Failed to register class '{target}': {exc}") from exc
            self._classes = updated
            return True, list(self._classes)

    def detect(self, frame: Any) -> List[Detection]:
        """Run object detection on one BGR frame."""
        if frame is None or frame.size == 0:
            return []
        if not self.is_loaded:
            self.load()

        with self._lock:
            assert self._model is not None
            classes_snapshot = list(self._classes)
            try:
                results = self._model.predict(
                    source=frame,
                    conf=self.confidence_threshold,
                    imgsz=self.image_size,
                    iou=0.45,
                    max_det=100,
                    verbose=False,
                )
            except Exception as exc:
                raise DetectorError(f"YOLO-World inference error: {exc}") from exc

        return extract_detections(
            results=results,
            class_names=classes_snapshot,
            confidence_threshold=self.confidence_threshold,
            label_aliases=DETECTION_LABEL_ALIASES,
            high_conf_classes=HIGH_CONFIDENCE_CLASSES,
            high_conf_min_score=HIGH_CONFIDENCE_MIN_SCORE,
            small_classes=SMALL_HANDHELD_CLASSES,
            normal_min_score=NORMAL_OBJECT_MIN_SCORE,
        )
