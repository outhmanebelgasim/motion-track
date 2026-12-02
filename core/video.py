"""Video reading, frame preparation, and object selection."""

import math
import os
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from config import DISPLAY_MAX_HEIGHT, DISPLAY_MAX_WIDTH


class VideoError(Exception):
    """A video cannot be opened, decoded, or positioned."""


class ROISelectionCancelled(VideoError):
    """The user closed or cancelled object selection."""


@dataclass(frozen=True)
class VideoMetadata:
    filename: str
    width: int
    height: int
    fps: float | None
    frame_count: int | None
    duration_seconds: float | None


@dataclass(frozen=True)
class ROI:
    x: int
    y: int
    width: int
    height: int


def validate_frame(frame: np.ndarray) -> np.ndarray:
    """Accept a nonempty uint8 grayscale or BGR frame."""
    if not isinstance(frame, np.ndarray) or frame.dtype != np.uint8:
        raise ValueError("Frame must be a uint8 NumPy array.")
    if frame.ndim == 2:
        height, width = frame.shape
    elif frame.ndim == 3 and frame.shape[2] == 3:
        height, width = frame.shape[:2]
    else:
        raise ValueError("Frame must have one grayscale or three BGR channels.")
    if height == 0 or width == 0:
        raise ValueError("Frame must not be empty.")
    return frame


def to_grayscale(frame: np.ndarray) -> np.ndarray:
    """Convert BGR to grayscale; copy an already grayscale frame."""
    validate_frame(frame)
    if frame.ndim == 2:
        return frame.copy()
    return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)


def validate_roi(roi: ROI, frame: np.ndarray) -> ROI:
    """Ensure an integer rectangle lies wholly inside the original frame."""
    validate_frame(frame)
    if not isinstance(roi, ROI):
        raise ValueError("ROI must be an ROI instance.")
    values = (roi.x, roi.y, roi.width, roi.height)
    if any(type(value) is not int for value in values):
        raise ValueError("ROI coordinates must be integers.")
    height, width = frame.shape[:2]
    if (
        roi.x < 0
        or roi.y < 0
        or roi.width <= 0
        or roi.height <= 0
        or roi.x + roi.width > width
        or roi.y + roi.height > height
    ):
        raise ValueError("ROI must be nonempty and inside the frame.")
    return roi


def extract_roi(frame: np.ndarray, roi: ROI) -> np.ndarray:
    """Return a copy of the selected object at original resolution."""
    validate_roi(roi, frame)
    return frame[roi.y : roi.y + roi.height, roi.x : roi.x + roi.width].copy()


def create_roi_mask(frame: np.ndarray, roi: ROI) -> np.ndarray:
    """Return a single-channel 0/255 mask at original resolution."""
    validate_roi(roi, frame)
    mask = np.zeros(frame.shape[:2], dtype=np.uint8)
    mask[roi.y : roi.y + roi.height, roi.x : roi.x + roi.width] = 255
    return mask


def resize_for_display(
    frame: np.ndarray,
    max_width: int = DISPLAY_MAX_WIDTH,
    max_height: int = DISPLAY_MAX_HEIGHT,
) -> np.ndarray:
    """Resize a display copy, preserving the frame used for calculations."""
    validate_frame(frame)
    if max_width <= 0 or max_height <= 0:
        raise ValueError("Display bounds must be positive.")
    height, width = frame.shape[:2]
    scale = min(1.0, max_width / width, max_height / height)
    if scale == 1.0:
        return frame.copy()
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    return cv2.resize(frame, size, interpolation=cv2.INTER_AREA)


def map_display_roi(roi: ROI, display_frame: np.ndarray, frame: np.ndarray) -> ROI:
    """Map a display-space rectangle into original-frame coordinates."""
    validate_roi(roi, display_frame)
    validate_frame(frame)
    display_height, display_width = display_frame.shape[:2]
    height, width = frame.shape[:2]
    x0 = math.floor(roi.x * width / display_width)
    y0 = math.floor(roi.y * height / display_height)
    x1 = math.ceil((roi.x + roi.width) * width / display_width)
    y1 = math.ceil((roi.y + roi.height) * height / display_height)
    mapped = ROI(x0, y0, x1 - x0, y1 - y0)
    return validate_roi(mapped, frame)


def graphical_preview_available() -> bool:
    """Check for a display and an OpenCV HighGUI backend."""
    return bool(
        os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")
    ) and bool(cv2.currentUIFramework())


def select_roi_opencv(frame: np.ndarray) -> ROI:
    """Select one rectangle in a temporary OpenCV window."""
    validate_frame(frame)
    if not graphical_preview_available():
        raise VideoError(
            "OpenCV ROI selection requires a graphical display and HighGUI."
        )
    display_frame = resize_for_display(frame, DISPLAY_MAX_WIDTH, DISPLAY_MAX_HEIGHT)
    title = "MotionTrack - selectionner un objet (Entree / Espace, Echap pour annuler)"
    try:
        try:
            x, y, width, height = cv2.selectROI(title, display_frame, False, False)
        except cv2.error as exc:
            raise VideoError("OpenCV ROI selection failed.") from exc
    finally:
        try:
            cv2.destroyWindow(title)
        except cv2.error:
            pass  # The preview may already have been closed by the user.
    if width <= 0 or height <= 0:
        raise ROISelectionCancelled("Object selection was cancelled or empty.")
    return map_display_roi(ROI(x, y, width, height), display_frame, frame)


class VideoReader:
    """Own one OpenCV capture and cache its decoded first frame."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        if not self.path.is_file():
            raise VideoError(f"Video file does not exist: {self.path}")
        self._capture = cv2.VideoCapture(str(self.path))
        if not self._capture.isOpened():
            self._capture.release()
            raise VideoError(f"Cannot open video: {self.path}")
        ok, frame = self._capture.read()
        if not ok or frame is None:
            self._capture.release()
            raise VideoError(f"Cannot decode first frame: {self.path}")
        try:
            validate_frame(frame)
        except ValueError as exc:
            self._capture.release()
            raise VideoError(f"Invalid first frame: {self.path}") from exc
        self._first_frame = frame.copy()
        self._pending_first = True
        self._frames_read = 0

        fps = self._capture.get(cv2.CAP_PROP_FPS)
        count = self._capture.get(cv2.CAP_PROP_FRAME_COUNT)
        valid_fps = float(fps) if math.isfinite(fps) and fps > 0 else None
        valid_count = (
            int(count)
            if math.isfinite(count) and count >= 1 and count.is_integer()
            else None
        )
        self.metadata = VideoMetadata(
            filename=self.path.name,
            width=frame.shape[1],
            height=frame.shape[0],
            fps=valid_fps,
            frame_count=valid_count,
            duration_seconds=(
                valid_count / valid_fps if valid_count and valid_fps else None
            ),
        )

    def first_frame(self) -> np.ndarray:
        """Return the decoded first frame without moving playback."""
        return self._first_frame.copy()

    def read_frame(self) -> np.ndarray | None:
        """Return the next frame, or None at end of stream."""
        if not self._capture.isOpened():
            raise VideoError("Video reader is closed.")
        if self._pending_first:
            self._pending_first = False
            self._frames_read += 1
            return self._first_frame.copy()
        try:
            ok, frame = self._capture.read()
        except cv2.error as exc:
            raise VideoError("Video decoding failed.") from exc
        if not ok or frame is None:
            if (
                self.metadata.frame_count
                and self._frames_read < self.metadata.frame_count
            ):
                raise VideoError("Video ended before its reported frame count.")
            return None
        try:
            validated = validate_frame(frame)
        except ValueError as exc:
            raise VideoError("Decoded frame is invalid.") from exc
        self._frames_read += 1
        return validated

    def reset(self) -> None:
        """Seek to the beginning when the decoder supports it."""
        if not self._capture.isOpened():
            raise VideoError("Video reader is closed.")
        if not self._capture.set(cv2.CAP_PROP_POS_FRAMES, 0):
            raise VideoError("Video decoder cannot reset playback.")
        ok, frame = self._capture.read()
        if not ok or frame is None:
            raise VideoError("Video decoder could not read after reset.")
        validate_frame(frame)
        self._first_frame = frame.copy()
        self._pending_first = True
        self._frames_read = 0

    def close(self) -> None:
        """Release the underlying video resource."""
        self._capture.release()

    def __enter__(self) -> "VideoReader":
        return self

    def __exit__(self, _exc_type: object, _exc: object, _tb: object) -> None:
        self.close()
