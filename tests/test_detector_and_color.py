"""Unit tests for YOLO detection extraction, stabilization, HSV color, and rendering."""

from types import SimpleNamespace
import cv2
import numpy as np

from src.color_detector import annotate_detection_colors, normalize_color_name
from src.detector import (
    Detection,
    DetectionStabilizer,
    draw_detections,
    extract_detections,
    summarize_colored_detections,
)
from src.holding_logic import FocusTarget, assess_scene
from tests.test_holding_logic import _make_hand


class _FakeBoxes:
    def __init__(self, xyxy, conf, cls) -> None:
        self.xyxy = xyxy
        self.conf = conf
        self.cls = cls

    def __len__(self) -> int:
        return len(self.xyxy)


def test_extract_detections_filters_and_sorts() -> None:
    fake_boxes = _FakeBoxes(
        xyxy=np.array([[10, 10, 50, 50], [100, 100, 200, 200], [5, 5, 20, 20]], dtype=float),
        conf=np.array([0.40, 0.85, 0.15], dtype=float),
        cls=np.array([0, 1, 0], dtype=float),
    )
    fake_res = [SimpleNamespace(boxes=fake_boxes, names={0: "pen", 1: "cup"})]
    dets = extract_detections(fake_res, ["pen", "cup"], confidence_threshold=0.25)

    assert len(dets) == 2
    assert dets[0].label == "cup" and dets[0].confidence == 0.85
    assert dets[1].label == "pen" and dets[1].confidence == 0.40


def test_high_conf_filter_suppresses_low_conf_phone_hallucinations() -> None:
    import config as cfg_mod

    fake_boxes = _FakeBoxes(
        xyxy=np.array([[10, 10, 80, 120], [120, 120, 200, 210], [220, 200, 380, 218]], dtype=float),
        conf=np.array([0.24, 0.27, 0.18], dtype=float),
        cls=np.array([0, 1, 2], dtype=float),
    )
    fake_res = [SimpleNamespace(boxes=fake_boxes, names={0: "cell phone", 1: "glasses", 2: "pen"})]
    dets = extract_detections(
        fake_res,
        ["cell phone", "glasses", "pen"],
        confidence_threshold=0.14,
        high_conf_classes=cfg_mod.HIGH_CONFIDENCE_CLASSES,
        high_conf_min_score=cfg_mod.HIGH_CONFIDENCE_MIN_SCORE,
        small_classes=cfg_mod.SMALL_HANDHELD_CLASSES,
        normal_min_score=cfg_mod.NORMAL_OBJECT_MIN_SCORE,
    )
    assert [d.label for d in dets] == ["pen"]


def test_cross_class_conflict_suppresses_pen_vs_marker_duplicate_and_tracks_horizontal() -> None:
    fake_boxes = _FakeBoxes(
        xyxy=np.array([[100, 200, 300, 222], [102, 200, 298, 223]], dtype=float),
        conf=np.array([0.34, 0.24], dtype=float),
        cls=np.array([0, 1], dtype=float),
    )
    fake_res = [SimpleNamespace(boxes=fake_boxes, names={0: "pen", 1: "marker"})]
    dets = extract_detections(fake_res, ["pen", "marker"], confidence_threshold=0.14)
    assert len(dets) == 1 and dets[0].label == "pen"

    # Horizontal 200px wide pen moving 75px between frames should remain tracked cleanly
    stab = DetectionStabilizer(iou_threshold=0.20, max_missed_frames=3, min_confirm_frames=2, immediate_confidence=0.22)
    out1 = stab.update([Detection("pen", 0.20, (100, 200, 300, 222))])
    assert out1 == []
    out2 = stab.update([Detection("pen", 0.21, (175, 202, 375, 224))])
    assert len(out2) == 1 and out2[0].label == "pen"


def test_color_classifier_separates_thin_diagonal_pens_and_skips_person() -> None:
    desk = np.full((480, 640, 3), (125, 165, 200), dtype=np.uint8)
    cv2.line(desk, (60, 80), (150, 220), (20, 20, 220), 12)   # red
    cv2.line(desk, (240, 80), (330, 220), (220, 50, 20), 12)  # blue
    cv2.line(desk, (420, 80), (510, 220), (35, 180, 35), 12)  # green
    cv2.line(desk, (80, 280), (170, 400), (20, 20, 20), 12)   # black
    cv2.line(desk, (260, 280), (350, 400), (105, 78, 55), 12)  # dimly-lit muted blue

    raw = [
        Detection("pen", 0.85, (55, 75, 155, 225)),
        Detection("pen", 0.82, (235, 75, 335, 225)),
        Detection("pen", 0.80, (415, 75, 515, 225)),
        Detection("pen", 0.78, (75, 275, 175, 405)),
        Detection("pen", 0.76, (255, 275, 355, 405)),
        Detection("person", 0.90, (55, 75, 155, 225)),
    ]
    colored = annotate_detection_colors(desk, raw)
    assert [d.color for d in colored] == ["red", "blue", "green", "black", "blue", ""]
    assert normalize_color_name("grey") == "gray"
    assert normalize_color_name("navy") == "blue"


def test_stabilizer_smooths_color_votes_and_focus_dims_non_matches() -> None:
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    stab = DetectionStabilizer(max_missed_frames=2, min_confirm_frames=2, immediate_confidence=0.45)

    p_red = Detection("pen", 0.85, (100, 100, 180, 140), color="red", color_confidence=0.9)
    p_blue = Detection("pen", 0.83, (300, 100, 380, 140), color="blue", color_confidence=0.9)
    out1 = stab.update([p_red, p_blue])
    assert len(out1) == 2

    # Inject a 1-frame gray color glitch on the blue pen -> decaying vote keeps blue
    p_blue_glitch = Detection("pen", 0.81, (302, 101, 382, 141), color="gray", color_confidence=0.3)
    out2 = stab.update([p_red, p_blue_glitch])
    assert sorted((d.display_name) for d in out2) == ["blue pen", "red pen"]
    assert summarize_colored_detections(out2) == {"red pen": 1, "blue pen": 1}

    hand = _make_hand((140, 210), span=160.0)
    scene = assess_scene(
        out2,
        [hand],
        (480, 640),
        hand_detector_available=True,
        focus_target=FocusTarget(color="red", label="pen"),
    )
    assert len(scene.focused_results) == 1 and scene.focused_results[0].detection.color == "red"
    assert len(scene.dimmed_results) == 1 and scene.status_tags[scene.dimmed_results[0].detection_index] == "DIMMED"

    canvas = frame.copy()
    drawn = draw_detections(canvas, scene.detections, scene.status_tags, copy=False)
    assert drawn is canvas and drawn.shape == frame.shape
