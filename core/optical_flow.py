"""Single-object sparse and dense optical-flow measurements."""

from dataclasses import dataclass

import cv2
import numpy as np

import config
from core.video import ROI, create_roi_mask, validate_frame


@dataclass(frozen=True)
class SparseFlowResult:
    previous_points: np.ndarray  # (N, 2), original image coordinates
    current_points: np.ndarray  # (N, 2)
    vectors: np.ndarray  # (N, 2), current minus previous
    input_points: int
    forward_valid_points: int
    valid_points: int
    status: str  # "ok" or "insufficient_points"


@dataclass(frozen=True)
class TranslationResult:
    dx: float | None
    dy: float | None
    magnitude: float | None
    valid_vectors: int
    status: str  # "ok" or "insufficient_vectors"


def _validate_gray_pair(previous: np.ndarray, current: np.ndarray) -> None:
    for frame in (previous, current):
        validate_frame(frame)
        if frame.ndim != 2:
            raise ValueError("Optical flow requires uint8 grayscale frames.")
    if previous.shape != current.shape:
        raise ValueError("Consecutive frames must have identical dimensions.")


def _validate_mask(mask: np.ndarray, shape: tuple[int, int]) -> None:
    if not isinstance(mask, np.ndarray) or mask.shape != shape:
        raise ValueError("ROI mask must match the grayscale frame dimensions.")
    if mask.dtype != np.uint8 or not np.all((mask == 0) | (mask == 255)):
        raise ValueError("ROI mask must contain only uint8 values 0 and 255.")


def detect_features(gray: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Detect Shi–Tomasi corners inside a binary object mask only."""
    validate_frame(gray)
    if gray.ndim != 2:
        raise ValueError("Feature detection requires a uint8 grayscale frame.")
    _validate_mask(mask, gray.shape)
    if not np.any(mask):
        return np.empty((0, 2), dtype=np.float32)
    points = cv2.goodFeaturesToTrack(
        gray,
        maxCorners=config.FEATURE_MAX_CORNERS,
        qualityLevel=config.FEATURE_QUALITY_LEVEL,
        minDistance=config.FEATURE_MIN_DISTANCE,
        mask=mask,
        blockSize=config.FEATURE_BLOCK_SIZE,
    )
    if points is None:
        return np.empty((0, 2), dtype=np.float32)
    coordinates = points.reshape(-1, 2)
    height, width = gray.shape
    valid = (
        np.isfinite(coordinates).all(axis=1)
        & (coordinates[:, 0] >= 0)
        & (coordinates[:, 0] < width)
        & (coordinates[:, 1] >= 0)
        & (coordinates[:, 1] < height)
    )
    coordinates = coordinates[valid]
    inside_mask = mask[coordinates[:, 1].astype(int), coordinates[:, 0].astype(int)] > 0
    return coordinates[inside_mask].astype(np.float32, copy=True)


def _inside(points: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    height, width = shape
    return (
        np.isfinite(points).all(axis=1)
        & (points[:, 0] >= 0)
        & (points[:, 0] < width)
        & (points[:, 1] >= 0)
        & (points[:, 1] < height)
    )


def track_lucas_kanade(
    previous: np.ndarray,
    current: np.ndarray,
    points: np.ndarray,
    *,
    forward_backward: bool = config.LK_FORWARD_BACKWARD,
    fb_threshold: float = config.LK_FB_THRESHOLD,
    min_valid_points: int = config.MIN_VALID_VECTORS,
) -> SparseFlowResult:
    """Track object features and reject failed or inconsistent correspondences."""
    _validate_gray_pair(previous, current)
    if not isinstance(points, np.ndarray) or points.ndim != 2 or points.shape[1] != 2:
        raise ValueError("Feature points must have shape (N, 2).")
    if not (
        np.issubdtype(points.dtype, np.integer)
        or np.issubdtype(points.dtype, np.floating)
    ):
        raise ValueError("Feature points must be numeric.")
    if fb_threshold < 0 or not np.isfinite(fb_threshold) or min_valid_points < 1:
        raise ValueError("Invalid tracking thresholds.")
    input_count = len(points)
    source = points[_inside(points, previous.shape)].astype(np.float32)
    empty = np.empty((0, 2), dtype=np.float32)
    if len(source) == 0:
        return SparseFlowResult(
            empty, empty, empty, input_count, 0, 0, "insufficient_points"
        )

    lk_options = dict(
        winSize=config.LK_WINDOW_SIZE,
        maxLevel=config.LK_MAX_LEVEL,
        criteria=config.LK_CRITERIA,
    )
    try:
        tracked, status, _ = cv2.calcOpticalFlowPyrLK(
            previous, current, source.reshape(-1, 1, 2), None, **lk_options
        )
    except cv2.error:
        tracked, status = None, None
    if tracked is None or status is None:
        return SparseFlowResult(
            empty, empty, empty, input_count, 0, 0, "insufficient_points"
        )
    destination = tracked.reshape(-1, 2)
    valid = (status.reshape(-1) == 1) & _inside(destination, current.shape)
    source, destination = source[valid], destination[valid]
    forward_count = len(source)

    if forward_backward and forward_count:
        try:
            returned, back_status, _ = cv2.calcOpticalFlowPyrLK(
                current, previous, destination.reshape(-1, 1, 2), None, **lk_options
            )
        except cv2.error:
            returned, back_status = None, None
        if returned is None or back_status is None:
            source, destination = empty, empty
        else:
            returned = returned.reshape(-1, 2)
            back_valid = (
                (back_status.reshape(-1) == 1)
                & _inside(returned, previous.shape)
                & (np.linalg.norm(returned - source, axis=1) <= fb_threshold)
            )
            source, destination = source[back_valid], destination[back_valid]

    vectors = destination - source
    count = len(vectors)
    status_text = "ok" if count >= min_valid_points else "insufficient_points"
    return SparseFlowResult(
        source.copy(),
        destination.copy(),
        vectors.copy(),
        input_count,
        forward_count,
        count,
        status_text,
    )


def calculate_farneback(previous: np.ndarray, current: np.ndarray) -> np.ndarray:
    """Compute (horizontal, vertical) displacement at every full-frame pixel."""
    _validate_gray_pair(previous, current)
    try:
        flow = cv2.calcOpticalFlowFarneback(
            previous,
            current,
            None,
            pyr_scale=config.FB_PYR_SCALE,
            levels=config.FB_LEVELS,
            winsize=config.FB_WINDOW_SIZE,
            iterations=config.FB_ITERATIONS,
            poly_n=config.FB_POLY_N,
            poly_sigma=config.FB_POLY_SIGMA,
            flags=config.FB_FLAGS,
        )
    except cv2.error as exc:
        raise ValueError("Farnebäck could not estimate optical flow.") from exc
    if (
        flow is None
        or flow.shape != (*previous.shape, 2)
        or not np.isfinite(flow).all()
    ):
        raise ValueError("Farnebäck produced an invalid displacement field.")
    return flow


def extract_flow_vectors(flow: np.ndarray, region: ROI | np.ndarray) -> np.ndarray:
    """Collect finite dense vectors inside an original-frame ROI or mask."""
    if not isinstance(flow, np.ndarray) or flow.ndim != 3 or flow.shape[2] != 2:
        raise ValueError("Dense flow must have shape (height, width, 2).")
    if not np.issubdtype(flow.dtype, np.floating) or 0 in flow.shape[:2]:
        raise ValueError("Dense flow must be a nonempty floating-point field.")
    if isinstance(region, ROI):
        mask = create_roi_mask(np.zeros(flow.shape[:2], dtype=np.uint8), region)
    else:
        mask = region
        _validate_mask(mask, flow.shape[:2])
    vectors = flow[mask > 0]
    return vectors[np.isfinite(vectors).all(axis=1)].copy()


def estimate_translation(
    vectors: np.ndarray, min_valid_vectors: int = config.MIN_VALID_VECTORS
) -> TranslationResult:
    """Estimate translation by component-wise median of finite vectors."""
    if (
        not isinstance(vectors, np.ndarray)
        or vectors.ndim != 2
        or vectors.shape[1] != 2
    ):
        raise ValueError("Displacement vectors must have shape (N, 2).")
    if (
        not (
            np.issubdtype(vectors.dtype, np.integer)
            or np.issubdtype(vectors.dtype, np.floating)
        )
        or min_valid_vectors < 1
    ):
        raise ValueError("Invalid vectors or minimum count.")
    valid = vectors[np.isfinite(vectors).all(axis=1)]
    count = len(valid)
    if count < min_valid_vectors:
        return TranslationResult(None, None, None, count, "insufficient_vectors")
    dx, dy = np.median(valid, axis=0)
    return TranslationResult(float(dx), float(dy), float(np.hypot(dx, dy)), count, "ok")
