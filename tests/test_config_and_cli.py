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
        "src.hand_detector",
        "src.holding_logic",
        "src.speech_output",
        "src.voice_assistant",
    )
    for mod in modules:
        importlib.import_module(mod)

    cfg = config.AppConfig()
    assert "pen" in cfg.target_classes
    assert 0.05 <= cfg.confidence_threshold <= 0.95
    assert cfg.holding_norm_threshold > 0
