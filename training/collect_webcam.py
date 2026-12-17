"""Interactive webcam image collector and lightweight bounding-box labeler.

Lets users capture frames from their actual webcam and save YOLO-format labels
into `datasets/webcam_custom/` (including empty background negatives and
horizontal / finger-gripped pen poses) to adapt fine-tuning to real room lighting.
"""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
import sys
import time
from typing import List, Optional, Sequence, Tuple

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None  # type: ignore[assignment]

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from config import AppConfig, BASE_DIR  # noqa: E402
from src.camera import WebcamStream  # noqa: E402
from training.prepare_datasets import CUSTOM_TRAIN_CLASSES  # noqa: E402


class _BoxAnnotator:
    """Minimal mouse-driven bounding box labeler for a single OpenCV window."""

    def __init__(self, frame) -> None:
        self.base = frame
        self.h, self.w = frame.shape[:2]
        self.active_cls: int = 0
        self.boxes: List[Tuple[int, int, int, int, int]] = []  # (cls_id, x1, y1, x2, y2)
        self._dragging = False
        self._start_pt = (0, 0)
        self._cur_pt = (0, 0)

    def mouse_cb(self, event: int, x: int, y: int, _flags: int, _param) -> None:
        assert cv2 is not None
        cx = max(0, min(self.w - 1, x))
        cy = max(0, min(self.h - 1, y))
        if event == cv2.EVENT_LBUTTONDOWN:
            self._dragging = True
            self._start_pt = (cx, cy)
            self._cur_pt = (cx, cy)
        elif event == cv2.EVENT_MOUSEMOVE and self._dragging:
            self._cur_pt = (cx, cy)
        elif event == cv2.EVENT_LBUTTONUP and self._dragging:
            self._dragging = False
            x1 = min(self._start_pt[0], cx)
            y1 = min(self._start_pt[1], cy)
            x2 = max(self._start_pt[0], cx)
            y2 = max(self._start_pt[1], cy)
            if (x2 - x1) >= 6 and (y2 - y1) >= 6:
                self.boxes.append((self.active_cls, x1, y1, x2, y2))

    def render(self):
        assert cv2 is not None
        canvas = self.base.copy()
        for cls_id, x1, y1, x2, y2 in self.boxes:
            cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 230, 0), 2)
            cv2.putText(
                canvas,
                CUSTOM_TRAIN_CLASSES[cls_id],
                (x1, max(22, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2,
            )
        if self._dragging:
            cv2.rectangle(canvas, self._start_pt, self._cur_pt, (0, 200, 255), 2)

        cv2.rectangle(canvas, (0, 0), (self.w, 64), (20, 20, 24), -1)
        cls_name = CUSTOM_TRAIN_CLASSES[self.active_cls]
        cv2.putText(
            canvas,
            f"Labeling Class [{self.active_cls}]: {cls_name}  |  Boxes: {len(self.boxes)}",
            (14, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            (0, 255, 160),
            2,
        )
        cv2.putText(
            canvas,
            "Drag mouse to box | [0-9 / N / P] Class | [Z] Undo | [X] Clear | [Enter/S] Save | [Esc] Skip",
            (14, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (220, 220, 220),
            1,
        )
        return canvas

    def to_yolo_lines(self) -> List[str]:
        lines: List[str] = []
        for cls_id, x1, y1, x2, y2 in self.boxes:
            cx = ((x1 + x2) / 2.0) / self.w
            cy = ((y1 + y2) / 2.0) / self.h
            bw = (x2 - x1) / float(self.w)
            bh = (y2 - y1) / float(self.h)
            lines.append(f"{cls_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
        return lines


def _annotate_frame(frame, win_name: str) -> Optional[List[str]]:
    assert cv2 is not None
    editor = _BoxAnnotator(frame)
    cv2.setMouseCallback(win_name, editor.mouse_cb)
    try:
        while True:
            cv2.imshow(win_name, editor.render())
            key = cv2.waitKey(20) & 0xFF
            if key in (13, 10, ord("s"), ord("S")):
                return editor.to_yolo_lines()
            if key in (27, ord("q"), ord("Q")):
                return None
            if key in (ord("n"), ord("N")):
                editor.active_cls = (editor.active_cls + 1) % len(CUSTOM_TRAIN_CLASSES)
            elif key in (ord("p"), ord("P")):
                editor.active_cls = (editor.active_cls - 1) % len(CUSTOM_TRAIN_CLASSES)
            elif ord("0") <= key <= ord("9"):
                idx = key - ord("0")
                if idx < len(CUSTOM_TRAIN_CLASSES):
                    editor.active_cls = idx
            elif key in (ord("z"), ord("Z")) and editor.boxes:
                editor.boxes.pop()
            elif key in (ord("x"), ord("X")):
                editor.boxes.clear()
    finally:
        cv2.setMouseCallback(win_name, lambda *args: None)


def collect_from_webcam(
    output_dir: Path,
    camera_index: int = 0,
    width: int = 1280,
    height: int = 720,
    quick_burst: int = 0,
) -> int:
    """Open webcam capture UI or grab frames cleanly into `datasets/webcam_custom/`."""
    if cv2 is None:
        print("[ERROR] OpenCV is required for webcam collection.")
        return 1

    img_dir = output_dir / "images"
    lbl_dir = output_dir / "labels"
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "classes.txt").write_text("\n".join(CUSTOM_TRAIN_CLASSES) + "\n", encoding="utf-8")

    cam = WebcamStream(camera_index=camera_index, width=width, height=height, fps=30)
    cam.open()
    print(f"[INFO] Webcam ready at {cam.actual_width}x{cam.actual_height}.")

    saved = 0
    if quick_burst > 0:
        try:
            for idx in range(quick_burst):
                ok, frame = cam.read_frame()
                if ok and frame is not None:
                    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
                    cv2.imwrite(str(img_dir / f"cam_{stamp}_{idx:02d}.jpg"), frame)
                    (lbl_dir / f"cam_{stamp}_{idx:02d}.txt").write_text("", encoding="utf-8")
                    saved += 1
                time.sleep(0.12)
        finally:
            cam.release()
        print(f"[DONE] Saved {saved} unannotated/background burst frames to {output_dir}")
        return 0

    win_name = "Webcam Dataset Collector (Space: Capture & Box | B: Save Empty Background | Q: Quit)"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    cv2.resizeWindow(win_name, cam.actual_width, cam.actual_height)

    try:
        while True:
            ok, frame = cam.read_frame()
            if not ok or frame is None:
                if (cv2.waitKey(10) & 0xFF) in (ord("q"), ord("Q")):
                    break
                continue

            preview = frame.copy()
            cv2.rectangle(preview, (0, 0), (preview.shape[1], 48), (20, 20, 24), -1)
            cv2.putText(
                preview,
                f"Saved: {saved}  |  [Space] Snap & Label  |  [B] Snap Background  |  [Q] Quit",
                (14, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.62,
                (0, 255, 160),
                2,
            )
            cv2.imshow(win_name, preview)
            key = cv2.waitKey(15) & 0xFF

            if key in (ord("q"), ord("Q"), 27):
                break
            if key in (ord("b"), ord("B")):
                stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
                cv2.imwrite(str(img_dir / f"bg_{stamp}.jpg"), frame)
                (lbl_dir / f"bg_{stamp}.txt").write_text("", encoding="utf-8")
                saved += 1
                print(f"[SAVED] Negative background sample #{saved}")
            elif key == ord(" "):
                lines = _annotate_frame(frame, win_name)
                if lines is not None:
                    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
                    cv2.imwrite(str(img_dir / f"cam_{stamp}.jpg"), frame)
                    (lbl_dir / f"cam_{stamp}.txt").write_text("\n".join(lines), encoding="utf-8")
                    saved += 1
                    print(f"[SAVED] Labeled sample #{saved} ({len(lines)} boxes)")

            if cv2.getWindowProperty(win_name, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        cam.release()
        cv2.destroyAllWindows()

    print(f"[DONE] Collected {saved} frames in {output_dir}")
    return 0


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    defaults = AppConfig()
    parser = argparse.ArgumentParser(description="Capture & label webcam frames for YOLO training.")
    parser.add_argument("--output-dir", type=Path, default=BASE_DIR / "datasets" / "webcam_custom")
    parser.add_argument("--camera", type=int, default=defaults.camera_index)
    parser.add_argument("--width", type=int, default=defaults.frame_width)
    parser.add_argument("--height", type=int, default=defaults.frame_height)
    parser.add_argument("--burst-background", type=int, default=0, help="Non-interactive capture of N background frames.")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    return collect_from_webcam(
        output_dir=args.output_dir,
        camera_index=args.camera,
        width=args.width,
        height=args.height,
        quick_burst=args.burst_background,
    )


if __name__ == "__main__":
    raise SystemExit(main())
