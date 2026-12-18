"""Tests for CLI options, config defaults, and module import integrity."""

import importlib

import config
import main


def test_cli_parses_all_practical_options() -> None:
    parser = main.build_parser()
    args = parser.parse_args(
        [
            "--camera", "1",
            "--width", "640",
            "--height", "480",
            "--model", "custom.pt",
            "--custom-model", "models/my_best.pt",
            "--detector-mode", "hybrid",
            "--device", "cpu",
            "--custom-conf", "0.30",
            "--imgsz", "320",
            "--conf", "0.35",
            "--hand-conf", "0.60",
            "--hold-threshold", "70",
            "--hold-norm", "0.42",
            "--mic-index", "2",
            "--no-voice",
            "--no-color",
            "--fullscreen",
            "--classes", "pen", "cup",
        ]
    )
    assert args.camera == 1
    assert (args.width, args.height) == (640, 480)
    assert args.model == "custom.pt"
    assert str(args.custom_model).replace("\\", "/") == "models/my_best.pt"
    assert args.detector_mode == "hybrid"
    assert args.device == "cpu"
    assert args.custom_conf == 0.30
    assert args.imgsz == 320
    assert args.conf == 0.35
    assert args.hand_conf == 0.60
    assert args.hold_threshold == 70.0
    assert args.hold_norm == 0.42
    assert args.mic_index == 2
    assert args.no_voice is True
    assert args.no_color is True
    assert args.fullscreen is True
    assert args.classes == ["pen", "cup"]


def test_cli_rejects_invalid_bounds() -> None:
    assert main.main(["--conf", "1.5"]) == 2
    assert main.main(["--custom-conf", "0.01"]) == 2
    assert main.main(["--hand-conf", "0.01"]) == 2
    assert main.main(["--imgsz", "64"]) == 2
    assert main.main(["--hold-norm", "-1"]) == 2


def test_all_modules_import_and_app_config_valid() -> None:
    modules = (
        "config",
        "main",
        "src.application",
        "src.camera",
        "src.color_detector",
        "src.detector",
        "src.device_utils",
        "src.hand_detector",
        "src.holding_logic",
        "src.speech_output",
        "src.vision_bridge",
        "src.voice_assistant",
    )
    for mod in modules:
        importlib.import_module(mod)

    cfg = config.AppConfig()
    assert "pen" in cfg.target_classes
    assert 0.05 <= cfg.confidence_threshold <= 0.95
    assert cfg.holding_norm_threshold > 0


def test_main_startup_wires_app_config_cleanly(monkeypatch) -> None:
    captured = {}

    class _FakeApp:
        def __init__(self, cfg) -> None:
            captured["cfg"] = cfg

        def run(self) -> int:
            return 0

    monkeypatch.setattr(main, "ObjectDetectionApp", _FakeApp)
    rc = main.main(["--no-voice", "--no-small-roi", "--voice-lang", "en-IN"])
    assert rc == 0
    assert captured["cfg"].voice_enabled_on_start is False
    assert captured["cfg"].enable_small_hand_roi is False
    assert captured["cfg"].voice_language == "en-IN"
