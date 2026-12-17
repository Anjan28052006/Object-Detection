"""Entry point for the Real-Time Voice-Controlled Object Detection System."""

from __future__ import annotations

import argparse
import sys
from typing import List, Optional

from config import AppConfig, DEFAULT_TARGET_CLASSES
from src.application import ObjectDetectionApp


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Real-time webcam object & hand-holding detection with voice Q&A."
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=0,
        help="OpenCV webcam index (default: 0).",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.25,
        help="YOLO-World confidence threshold between 0.05 and 0.95 (default: 0.25).",
    )
    parser.add_argument(
        "--hold-threshold",
        type=float,
        default=55.0,
        help="Max pixel distance between hand landmarks and object box to count as held (default: 55.0).",
    )
    parser.add_argument(
        "--no-voice",
        action="store_true",
        help="Start with voice recognition muted (press V anytime to enable).",
    )
    parser.add_argument(
        "--classes",
        nargs="+",
        default=None,
        help="Optional custom list of object classes (defaults to broad everyday objects including pen).",
    )
    parser.add_argument(
        "--gemini-fallback",
        action="store_true",
        help="Enable optional Gemini NLU fallback when GEMINI_API_KEY is set for unusual phrasing.",
    )
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)

    if not 0.05 <= args.conf <= 0.95:
        print("[ERROR] --conf must be between 0.05 and 0.95.", file=sys.stderr)
        return 2
    if args.hold_threshold <= 0:
        print("[ERROR] --hold-threshold must be a positive number of pixels.", file=sys.stderr)
        return 2

    cfg = AppConfig(
        camera_index=args.camera,
        confidence_threshold=args.conf,
        holding_distance_threshold_px=args.hold_threshold,
        voice_enabled_on_start=not args.no_voice,
        target_classes=tuple(args.classes) if args.classes else DEFAULT_TARGET_CLASSES,
        enable_gemini_fallback=args.gemini_fallback,
    )

    app = ObjectDetectionApp(cfg)
    return app.run()


if __name__ == "__main__":
    raise SystemExit(main())
