"""Webcam capture wrapper built on OpenCV."""

from __future__ import annotations

import platform
import time
from typing import Any, Optional, Tuple

try:
    import numpy as np
except ImportError as exc:
    np = None  # type: ignore[assignment]
    _NUMPY_IMPORT_ERROR: Optional[Exception] = exc
else:
    _NUMPY_IMPORT_ERROR = None

try:
    import cv2
except ImportError as exc:  # pragma: no cover - surfaced cleanly at runtime
    cv2 = None  # type: ignore[assignment]
    _CV2_IMPORT_ERROR: Optional[Exception] = exc
else:
    _CV2_IMPORT_ERROR = None


class CameraError(RuntimeError):
    """Raised when the webcam cannot be opened, permitted, or read."""


class WebcamStream:
    """Manages an OpenCV webcam stream with safe startup and cleanup."""

    def __init__(
        self,
        camera_index: int = 0,
        width: int = 1280,
        height: int = 720,
        fps: int = 30,
    ) -> None:
        self.camera_index = camera_index
        self.width = width
        self.height = height
        self.fps = fps
        self.actual_width = width
        self.actual_height = height
        self._capture = None

    @property
    def is_open(self) -> bool:
        return self._capture is not None and bool(self._capture.isOpened())

    def open(self) -> None:
        """Open the webcam and configure capture resolution and frame rate."""
        if np is None:
            raise CameraError(
                "NumPy is not installed. Run 'pip install -r requirements.txt'. "
                f"Original error: {_NUMPY_IMPORT_ERROR}"
            )
        if cv2 is None:
            raise CameraError(
                "OpenCV (opencv-python) is not installed. "
                f"Original error: {_CV2_IMPORT_ERROR}"
            )

        if self.is_open:
            return

        # On Windows, prefer Media Foundation (CAP_MSMF) first because it typically delivers
        # full 15-30 FPS HD streams with better auto-exposure, falling back to CAP_DSHOW
        # if MSMF fails to deliver frames cleanly on this driver.
        backends = (
            [cv2.CAP_MSMF, cv2.CAP_DSHOW, cv2.CAP_ANY]
            if platform.system() == "Windows"
            else [cv2.CAP_ANY]
        )

        cap = None
        last_shape: Tuple[int, int] = (self.height, self.width)
        for backend in backends:
            candidate = cv2.VideoCapture(self.camera_index, backend)
            if candidate is not None and candidate.isOpened():
                # Configure resolution before initial read so capture does not stay locked
                # on 640x480 defaults. Do not force MJPG after width/height on DSHOW, as
                # some Windows camera drivers emit all-zero black frames in that mode.
                candidate.set(cv2.CAP_PROP_FRAME_WIDTH, float(self.width))
                candidate.set(cv2.CAP_PROP_FRAME_HEIGHT, float(self.height))
                candidate.set(cv2.CAP_PROP_FPS, float(self.fps))
                candidate.set(cv2.CAP_PROP_BUFFERSIZE, 1)

                ok = False
                test_frame = None
                for _ in range(10):
                    ok, frame_candidate = candidate.read()
                    if (
                        ok
                        and frame_candidate is not None
                        and frame_candidate.size > 0
                        and int(frame_candidate.max()) > 0
                    ):
                        test_frame = frame_candidate
                        break
                    ok = False
                    time.sleep(0.05)

                if ok and test_frame is not None and test_frame.size > 0:
                    cap = candidate
                    last_shape = test_frame.shape[:2]
                    break
            if candidate is not None:
                candidate.release()

        if cap is None:
            raise CameraError(
                f"Unable to access webcam at index {self.camera_index}. "
                "Check that a camera is connected, not used by another application, "
                "and that camera permissions are enabled in OS Privacy Settings."
            )

        actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0) or int(last_shape[1])
        actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0) or int(last_shape[0])
        if actual_w > 0 and actual_h > 0:
            self.actual_width = actual_w
            self.actual_height = actual_h
        self._capture = cap

    def read_frame(self) -> Tuple[bool, Optional[Any]]:
        """Read one BGR frame from the webcam."""
        if not self.is_open or self._capture is None:
            return False, None
        ok, frame = self._capture.read()
        if not ok or frame is None or frame.size == 0:
            return False, None
        return True, frame

    def release(self) -> None:
        """Release the webcam handle safely."""
        if self._capture is not None:
            try:
                self._capture.release()
            finally:
                self._capture = None

    def __enter__(self) -> "WebcamStream":
        self.open()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.release()
