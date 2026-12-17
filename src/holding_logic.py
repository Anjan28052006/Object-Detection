"""Spatial association logic between detected objects and MediaPipe hand landmarks."""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
from typing import Dict, FrozenSet, List, Optional, Sequence, Tuple

from config import NON_HOLDABLE_CLASSES
from .detector import Detection, bbox_iou, summarize_detections
from .hand_detector import HandDetection


# Holding verdict labels
STATUS_HELD = "HELD"
STATUS_UNCERTAIN = "UNCERTAIN"
STATUS_VISIBLE_NOT_HELD = "VISIBLE_NOT_HELD"
STATUS_HAND_UNAVAILABLE = "HAND_UNAVAILABLE"
STATUS_SCENE_OBJECT = "SCENE_OBJECT"


@dataclass(frozen=True)
class ObjectHoldingResult:
    """Holding assessment for a single detected object."""

    detection_index: int
    detection: Detection
    status: str  # HELD | UNCERTAIN | VISIBLE_NOT_HELD | HAND_UNAVAILABLE | SCENE_OBJECT
    min_distance_px: Optional[float]
    min_fingertip_distance_px: Optional[float]
    landmarks_inside: int
    hand_index: Optional[int]
    partially_obscured: bool
    reason: str


@dataclass(frozen=True)
class SceneAssessment:
    """Complete snapshot of object detections, hands, and holding status for one frame."""

    detections: Tuple[Detection, ...]
    hands: Tuple[HandDetection, ...]
    hand_detector_available: bool
    hand_detector_error: str
    object_results: Tuple[ObjectHoldingResult, ...]
    object_counts: Dict[str, int]
    status_tags: Dict[int, str]

    @property
    def held_objects(self) -> List[ObjectHoldingResult]:
        return [r for r in self.object_results if r.status == STATUS_HELD]

    @property
    def uncertain_objects(self) -> List[ObjectHoldingResult]:
        return [r for r in self.object_results if r.status == STATUS_UNCERTAIN]

    @property
    def visible_not_held_objects(self) -> List[ObjectHoldingResult]:
        return [r for r in self.object_results if r.status == STATUS_VISIBLE_NOT_HELD]

    @property
    def pen_count(self) -> int:
        return self.object_counts.get("pen", 0)

    @property
    def pen_detected(self) -> bool:
        return self.pen_count > 0

    @property
    def holding_pen(self) -> bool:
        return any(r.detection.label == "pen" and r.status == STATUS_HELD for r in self.object_results)

    @property
    def holding_pen_uncertain(self) -> bool:
        return any(r.detection.label == "pen" and r.status == STATUS_UNCERTAIN for r in self.object_results)

    def state_fingerprint(self) -> Tuple:
        """Compact comparable signature used to avoid repeating identical voice answers."""
        counts_key = tuple(sorted(self.object_counts.items()))
        held_key = tuple(sorted(r.detection.label for r in self.held_objects))
        uncertain_key = tuple(sorted(r.detection.label for r in self.uncertain_objects))
        return (
            counts_key,
            len(self.hands),
            self.hand_detector_available,
            held_key,
            uncertain_key,
        )


def point_to_box_distance(px: float, py: float, bbox: Tuple[int, int, int, int]) -> float:
    """Compute Euclidean distance in pixels from point (px, py) to an axis-aligned bbox.

    Returns 0.0 when the point lies inside or on the boundary of the box.
    """
    x1, y1, x2, y2 = bbox
    dx = max(x1 - px, 0.0, px - x2)
    dy = max(y1 - py, 0.0, py - y2)
    return math.hypot(dx, dy)


def box_overlap_ratio(box_a: Tuple[int, int, int, int], box_b: Tuple[int, int, int, int]) -> float:
    """Return intersection area divided by the smaller box's area (0.0 to 1.0)."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter_area = float((ix2 - ix1) * (iy2 - iy1))
    area_a = max(1.0, float((ax2 - ax1) * (ay2 - ay1)))
    area_b = max(1.0, float((bx2 - bx1) * (by2 - by1)))
    return inter_area / min(area_a, area_b)


def is_object_partially_obscured(
    detection: Detection,
    frame_shape: Tuple[int, int],
    edge_margin_px: int = 8,
    min_certain_confidence: float = 0.35,
) -> bool:
    """Return True when an object appears clipped at the frame edge or low-confidence."""
    height, width = frame_shape[:2]
    x1, y1, x2, y2 = detection.bbox
    touches_edge = (
        x1 <= edge_margin_px
        or y1 <= edge_margin_px
        or x2 >= width - 1 - edge_margin_px
        or y2 >= height - 1 - edge_margin_px
    )
    if touches_edge:
        return True
    if detection.confidence < min_certain_confidence:
        return True
    return False


def is_holdable_object(
    detection: Detection,
    frame_shape: Tuple[int, int],
    non_holdable_classes: FrozenSet[str] = NON_HOLDABLE_CLASSES,
    max_frame_area_ratio: float = 0.45,
) -> bool:
    """Filter out scene fixtures and full-body detections from 'held' classification."""
    if detection.label.lower() in non_holdable_classes:
        return False
    height, width = frame_shape[:2]
    frame_area = max(1, height * width)
    if (detection.area / float(frame_area)) > max_frame_area_ratio:
        return False
    return True


def evaluate_object_hand_proximity(
    detection_index: int,
    detection: Detection,
    hands: Sequence[HandDetection],
    frame_shape: Tuple[int, int],
    hand_detector_available: bool = True,
    holding_threshold_px: float = 55.0,
    uncertain_margin_px: float = 20.0,
    min_certain_confidence: float = 0.35,
    edge_margin_px: int = 8,
    non_holdable_classes: FrozenSet[str] = NON_HOLDABLE_CLASSES,
    max_frame_area_ratio: float = 0.45,
) -> ObjectHoldingResult:
    """Determine whether one detected object is held by, near, or separate from any hand."""
    if not is_holdable_object(
        detection,
        frame_shape=frame_shape,
        non_holdable_classes=non_holdable_classes,
        max_frame_area_ratio=max_frame_area_ratio,
    ):
        return ObjectHoldingResult(
            detection_index=detection_index,
            detection=detection,
            status=STATUS_SCENE_OBJECT,
            min_distance_px=None,
            min_fingertip_distance_px=None,
            landmarks_inside=0,
            hand_index=None,
            partially_obscured=False,
            reason="scene/background object",
        )

    if not hand_detector_available:
        return ObjectHoldingResult(
            detection_index=detection_index,
            detection=detection,
            status=STATUS_HAND_UNAVAILABLE,
            min_distance_px=None,
            min_fingertip_distance_px=None,
            landmarks_inside=0,
            hand_index=None,
            partially_obscured=True,
            reason="hand detection unavailable",
        )

    if not hands:
        return ObjectHoldingResult(
            detection_index=detection_index,
            detection=detection,
            status=STATUS_VISIBLE_NOT_HELD,
            min_distance_px=None,
            min_fingertip_distance_px=None,
            landmarks_inside=0,
            hand_index=None,
            partially_obscured=is_object_partially_obscured(
                detection, frame_shape, edge_margin_px, min_certain_confidence
            ),
            reason="no hands visible",
        )

    best_hand_idx: Optional[int] = None
    best_min_dist = float("inf")
    best_tip_dist = float("inf")
    best_inside = 0
    best_overlap = 0.0

    for h_idx, hand in enumerate(hands):
        if not hand.landmarks:
            continue
        all_dists = [point_to_box_distance(px, py, detection.bbox) for px, py in hand.landmarks]
        min_dist = min(all_dists)
        tip_pts = hand.fingertips
        tip_dist = (
            min(point_to_box_distance(px, py, detection.bbox) for px, py in tip_pts)
            if tip_pts
            else min_dist
        )
        inside_count = sum(1 for d in all_dists if d == 0.0)
        overlap = box_overlap_ratio(detection.bbox, hand.bbox)

        # Rank primarily by fingertip proximity, breaking ties with overall landmark distance.
        if (tip_dist, min_dist) < (best_tip_dist, best_min_dist):
            best_tip_dist = tip_dist
            best_min_dist = min_dist
            best_inside = inside_count
            best_overlap = overlap
            best_hand_idx = h_idx

    if best_hand_idx is None:
        return ObjectHoldingResult(
            detection_index=detection_index,
            detection=detection,
            status=STATUS_VISIBLE_NOT_HELD,
            min_distance_px=None,
            min_fingertip_distance_px=None,
            landmarks_inside=0,
            hand_index=None,
            partially_obscured=False,
            reason="no valid hand landmarks",
        )

    matched_hand = hands[best_hand_idx]
    obj_obscured = is_object_partially_obscured(
        detection, frame_shape, edge_margin_px, min_certain_confidence
    )
    obscured = obj_obscured or matched_hand.partially_obscured

    within_strict = (
        best_tip_dist <= holding_threshold_px
        or best_min_dist <= holding_threshold_px * 0.75
        or best_inside >= 2
        or best_overlap >= 0.25
    )
    within_uncertain = best_min_dist <= (holding_threshold_px + uncertain_margin_px)

    if within_strict:
        if obscured:
            return ObjectHoldingResult(
                detection_index=detection_index,
                detection=detection,
                status=STATUS_UNCERTAIN,
                min_distance_px=best_min_dist,
                min_fingertip_distance_px=best_tip_dist,
                landmarks_inside=best_inside,
                hand_index=best_hand_idx,
                partially_obscured=True,
                reason="close to hand, but hand or object is partially obscured or low-confidence",
            )
        return ObjectHoldingResult(
            detection_index=detection_index,
            detection=detection,
            status=STATUS_HELD,
            min_distance_px=best_min_dist,
            min_fingertip_distance_px=best_tip_dist,
            landmarks_inside=best_inside,
            hand_index=best_hand_idx,
            partially_obscured=False,
            reason=f"fingertip distance {best_tip_dist:.1f}px <= {holding_threshold_px:.1f}px",
        )

    if within_uncertain:
        return ObjectHoldingResult(
            detection_index=detection_index,
            detection=detection,
            status=STATUS_UNCERTAIN,
            min_distance_px=best_min_dist,
            min_fingertip_distance_px=best_tip_dist,
            landmarks_inside=best_inside,
            hand_index=best_hand_idx,
            partially_obscured=obscured,
            reason=f"borderline proximity ({best_min_dist:.1f}px)",
        )

    return ObjectHoldingResult(
        detection_index=detection_index,
        detection=detection,
        status=STATUS_VISIBLE_NOT_HELD,
        min_distance_px=best_min_dist,
        min_fingertip_distance_px=best_tip_dist,
        landmarks_inside=best_inside,
        hand_index=best_hand_idx,
        partially_obscured=obscured,
        reason=f"too far from hand ({best_min_dist:.1f}px > {holding_threshold_px:.1f}px)",
    )


def assess_scene(
    detections: Sequence[Detection],
    hands: Sequence[HandDetection],
    frame_shape: Tuple[int, int],
    hand_detector_available: bool = True,
    hand_detector_error: str = "",
    holding_threshold_px: float = 55.0,
    uncertain_margin_px: float = 20.0,
    min_certain_confidence: float = 0.35,
    edge_margin_px: int = 8,
    non_holdable_classes: FrozenSet[str] = NON_HOLDABLE_CLASSES,
    max_frame_area_ratio: float = 0.45,
) -> SceneAssessment:
    """Assess all detections in a frame against detected hand landmarks."""
    results: List[ObjectHoldingResult] = []
    status_tags: Dict[int, str] = {}

    for idx, det in enumerate(detections):
        item = evaluate_object_hand_proximity(
            detection_index=idx,
            detection=det,
            hands=hands,
            frame_shape=frame_shape,
            hand_detector_available=hand_detector_available,
            holding_threshold_px=holding_threshold_px,
            uncertain_margin_px=uncertain_margin_px,
            min_certain_confidence=min_certain_confidence,
            edge_margin_px=edge_margin_px,
            non_holdable_classes=non_holdable_classes,
            max_frame_area_ratio=max_frame_area_ratio,
        )
        results.append(item)
        if item.status == STATUS_HELD:
            status_tags[idx] = "HELD"
        elif item.status == STATUS_UNCERTAIN:
            status_tags[idx] = "UNCERTAIN"

    return SceneAssessment(
        detections=tuple(detections),
        hands=tuple(hands),
        hand_detector_available=hand_detector_available,
        hand_detector_error=hand_detector_error,
        object_results=tuple(results),
        object_counts=summarize_detections(detections),
        status_tags=status_tags,
    )


@dataclass
class _HeldMemory:
    label: str
    bbox: Tuple[int, int, int, int]
    grace_left: int


class HoldingHysteresis:
    """Prevents brief 1-2 frame hand-landmark dropouts from flickering HELD status."""

    def __init__(self, grace_frames: int = 2, iou_threshold: float = 0.30) -> None:
        self.grace_frames = max(0, grace_frames)
        self.iou_threshold = iou_threshold
        self._held_memory: List[_HeldMemory] = []

    def stabilize(self, assessment: SceneAssessment) -> SceneAssessment:
        if self.grace_frames <= 0 or not assessment.hand_detector_available:
            return assessment

        updated_results: List[ObjectHoldingResult] = []
        updated_tags: Dict[int, str] = {}
        new_memory: List[_HeldMemory] = []

        for res in assessment.object_results:
            if res.status == STATUS_HELD:
                updated_results.append(res)
                updated_tags[res.detection_index] = "HELD"
                new_memory.append(
                    _HeldMemory(
                        label=res.detection.label,
                        bbox=res.detection.bbox,
                        grace_left=self.grace_frames,
                    )
                )
                continue

            # Only bridge brief misses when hand detection dropped for a moment
            # (not when a hand is clearly visible far away from the object).
            can_bridge = (
                res.status in {STATUS_VISIBLE_NOT_HELD, STATUS_UNCERTAIN}
                and len(assessment.hands) == 0
            )
            matched_mem = None
            if can_bridge:
                for mem in self._held_memory:
                    if mem.label == res.detection.label and bbox_iou(res.detection.bbox, mem.bbox) >= self.iou_threshold:
                        matched_mem = mem
                        break

            if matched_mem is not None and matched_mem.grace_left > 0:
                bridged = replace(
                    res,
                    status=STATUS_HELD,
                    reason="stabilized across brief hand-tracking dropout",
                )
                updated_results.append(bridged)
                updated_tags[res.detection_index] = "HELD"
                new_memory.append(
                    _HeldMemory(
                        label=res.detection.label,
                        bbox=res.detection.bbox,
                        grace_left=matched_mem.grace_left - 1,
                    )
                )
            else:
                updated_results.append(res)
                if res.status == STATUS_UNCERTAIN:
                    updated_tags[res.detection_index] = "UNCERTAIN"

        self._held_memory = new_memory
        return SceneAssessment(
            detections=assessment.detections,
            hands=assessment.hands,
            hand_detector_available=assessment.hand_detector_available,
            hand_detector_error=assessment.hand_detector_error,
            object_results=tuple(updated_results),
            object_counts=assessment.object_counts,
            status_tags=updated_tags,
        )
