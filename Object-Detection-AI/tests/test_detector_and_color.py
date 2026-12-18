"""Unit tests for YOLO detection extraction, stabilization, HSV color, and rendering."""

from types import SimpleNamespace
from pathlib import Path
import cv2
import numpy as np

import src.detector as detector_mod
from src.color_detector import annotate_detection_colors, normalize_color_name
from src.detector import (
    Detection,
    DetectionStabilizer,
    ObjectDetector,
    draw_detections,
    extract_detections,
    merge_hybrid_detections,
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
        xyxy=np.array(
            [
                [10, 10, 80, 120],
                [120, 120, 200, 210],
                [220, 200, 380, 218],
                [400, 50, 456, 438],   # skinny 6.9:1 vertical stick falsely scored 0.60 phone
                [500, 100, 660, 390],  # genuine ~1.8:1 rectangular phone at 0.60
            ],
            dtype=float,
        ),
        conf=np.array([0.44, 0.27, 0.18, 0.60, 0.60], dtype=float),
        cls=np.array([0, 1, 2, 0, 0], dtype=float),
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
        strict_classes=cfg_mod.STRICT_WORLD_CLASSES,
        strict_min_score=cfg_mod.STRICT_WORLD_MIN_SCORE,
        aspect_capped_classes=cfg_mod.ASPECT_CAPPED_FLAT_CLASSES,
        max_aspect_ratio=cfg_mod.FLAT_CLASS_MAX_ASPECT_RATIO,
    )
    assert [(d.label, d.bbox) for d in dets] == [("cell phone", (500, 100, 660, 390)), ("pen", (220, 200, 380, 218))]


def test_merge_hybrid_detections_suppresses_overlapping_false_phone_and_keeps_context() -> None:
    custom_pen = Detection("pen", 0.52, (120, 200, 280, 222))
    world_false_phone = Detection("cell phone", 0.54, (115, 175, 285, 290))
    world_marker_dup = Detection("marker", 0.56, (122, 199, 278, 223))
    world_notebook = Detection("notebook", 0.68, (80, 160, 420, 400))
    world_person = Detection("person", 0.91, (40, 20, 580, 470))

    merged = merge_hybrid_detections(
        [custom_pen],
        [world_false_phone, world_marker_dup, world_notebook, world_person],
    )
    assert [d.label for d in merged] == ["person", "notebook", "pen"]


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


def test_color_classifier_handles_low_light_sensor_noise_glare_and_skin_surround() -> None:
    # Simulate dim indoor skin/wall surround where low-light black pens pick up slight
    # BGR noise (BGR 22, 34, 24) and glossy overhead specular white glare.
    scene = np.full((320, 480, 3), (138, 168, 205), dtype=np.uint8)
    # 1. Noisy dark matte black pen held near skin-toned face/neck
    cv2.line(scene, (90, 40), (96, 260), (22, 34, 24), 16)
    cv2.line(scene, (92, 95), (94, 155), (210, 212, 215), 2)  # glossy highlight line
    # 2. Bright yellow marker diagonally across surround
    cv2.line(scene, (200, 60), (310, 210), (20, 225, 235), 14)
    # 3. Purple pen diagonally across surround
    cv2.line(scene, (340, 60), (430, 220), (185, 40, 145), 14)

    dets = [
        Detection("pen", 0.90, (78, 35, 110, 265)),
        Detection("marker", 0.88, (192, 54, 318, 218)),
        Detection("pen", 0.86, (332, 54, 438, 228)),
    ]
    out = annotate_detection_colors(scene, dets)
    assert [d.color for d in out] == ["black", "yellow", "purple"]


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


def test_object_detector_hybrid_routes_custom_and_open_vocab(tmp_path, monkeypatch) -> None:
    weights_file = tmp_path / "custom_best.pt"
    weights_file.write_bytes(b"fake-weights")

    world_calls = []

    class _FakeCustomYOLO:
        def __init__(self, _path: str) -> None:
            self.names = {0: "pen", 1: "keys", 2: "glasses"}

        def predict(self, **_kwargs):
            boxes = _FakeBoxes(
                xyxy=np.array([[100, 120, 220, 140]], dtype=float),
                conf=np.array([0.62], dtype=float),
                cls=np.array([0], dtype=float),
            )
            return [SimpleNamespace(boxes=boxes, names=self.names)]

    class _FakeWorldYOLO:
        def __init__(self, _path: str) -> None:
            self.classes_set: list[str] = []
            self.names: dict[int, str] = {}

        def set_classes(self, classes) -> None:
            self.classes_set = list(classes)
            self.names = {i: c for i, c in enumerate(self.classes_set)}

        def predict(self, **_kwargs):
            world_calls.append(list(self.classes_set))
            idx = self.classes_set.index("bottle") if "bottle" in self.classes_set else 0
            boxes = _FakeBoxes(
                xyxy=np.array([[300, 150, 380, 320]], dtype=float),
                conf=np.array([0.55], dtype=float),
                cls=np.array([idx], dtype=float),
            )
            return [SimpleNamespace(boxes=boxes, names=self.names)]

    monkeypatch.setattr(detector_mod, "YOLO", _FakeCustomYOLO)
    monkeypatch.setattr(detector_mod, "YOLOWorld", _FakeWorldYOLO)

    det = ObjectDetector(
        model_name="yolov8m-worldv2.pt",
        target_classes=("pen", "keys", "bottle", "glasses"),
        confidence_threshold=0.14,
        device="cpu",
        custom_model_path=weights_file,
        custom_confidence_threshold=0.15,
        detector_mode="auto",
        open_vocab_fallback_stride=2,
    )
    det.load()
    assert det.active_mode == "hybrid" and det.active_device == "cpu"
    # 'glasses' stays custom-only while 'pen' and 'keys' remain in dual YOLO-World ensemble
    assert det._model.classes_set == ["pen", "keys", "bottle"]

    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    out1 = det.detect(frame)
    out2 = det.detect(frame)
    assert len(world_calls) == 1
    assert sorted(d.label for d in out1) == ["bottle", "pen"]
    assert sorted(d.label for d in out2) == ["bottle", "pen"]

    added, updated_classes = det.add_class("stapler")
    assert added is True and "stapler" in updated_classes
    assert "stapler" in det._model.classes_set
    added_pen, _ = det.add_class("pen")
    assert added_pen is False


def test_hand_roi_zoom_recovers_small_object_only_when_needed(monkeypatch) -> None:
    weights_file = Path("tests")  # dummy sentinel patched via monkeypatch
    calls = []

    class _FakeSmallCustomYOLO:
        def __init__(self, _path: str) -> None:
            self.names = {0: "pen"}

        def predict(self, source=None, **_kwargs):
            h, w = source.shape[:2]
            calls.append((w, h))
            # Miss on full 1280x720 frame, hit cleanly inside zoomed hand ROI
            if w >= 1000:
                boxes = _FakeBoxes(np.empty((0, 4)), np.empty((0,)), np.empty((0,)))
            else:
                boxes = _FakeBoxes(
                    xyxy=np.array([[40, 60, 120, 180]], dtype=float),
                    conf=np.array([0.22], dtype=float),
                    cls=np.array([0], dtype=float),
                )
            return [SimpleNamespace(boxes=boxes, names=self.names)]

    monkeypatch.setattr(detector_mod, "YOLO", _FakeSmallCustomYOLO)
    from src.device_utils import DeviceInfo

    det = ObjectDetector(
        custom_model_path=weights_file,
        detector_mode="custom",
        device="cuda:0",
        custom_confidence_threshold=0.12,
        enable_small_hand_roi=True,
    )
    det._custom_model = _FakeSmallCustomYOLO("fake")
    det._custom_class_list = ["pen"]
    det._custom_classes = frozenset({"pen"})
    det._classes = ["pen"]
    det._active_mode = "custom"
    det.device_info = DeviceInfo(device="cuda:0", backend="cuda", name="MockGPU", vram_gb=4.0, is_gpu=True)

    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    roi_box = det._compute_hand_roi_box([(500, 300, 640, 460)], 1280, 720)
    assert roi_box is not None
    # Hand-ROI runs on non-world cadence (or standalone custom mode where run_world=False)
    dets = det.detect(frame, hand_boxes=[(500, 300, 640, 460)])
    assert len(calls) == 2  # full frame + 1 zoomed hand ROI
    assert len(dets) == 1 and dets[0].label == "pen"
    assert dets[0].bbox == (roi_box[0] + 40, roi_box[1] + 60, roi_box[0] + 120, roi_box[1] + 180)
