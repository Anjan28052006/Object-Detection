"""Webcam capture wrapper built on OpenCV."""

from __future__ import annotations

import platform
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

        # On Windows, try DirectShow first for faster startup and fewer MSMF hangs,
        # then fall back to the default backend if DirectShow cannot open it.
        backends = [cv2.CAP_DSHOW, cv2.CAP_ANY] if platform.system() == "Windows" else [cv2.CAP_ANY]

        cap = None
        for backend in backends:
            candidate = cv2.VideoCapture(self.camera_index, backend)
            if candidate is not None and candidate.isOpened():
                # Verify that a real frame can be read (detects camera permission blocks).
                ok, test_frame = candidate.read()
                if ok and test_frame is not None and test_frame.size > 0:
                    cap = candidate
                    break
            if candidate is not None:
                candidate.release()

        if cap is None:
            raise CameraError(
                f"Unable to access webcam at index {self.camera_index}. "
                "Check that a camera is connected, not used by another application, "
                "and that camera permissions are enabled in OS Privacy Settings."
            )

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(self.width))
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(self.height))
        cap.set(cv2.CAP_PROP_FPS, float(self.fps))
        # Minimize driver buffering so detection always sees the newest frame.
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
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
