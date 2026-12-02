"""Incremental, GUI-independent full-video tracking of one rigid object."""

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

import config
from core.motion_analysis import (
    AnalysisResult,
    MotionMeasurement,
    Position,
    displacement_magnitude,
    global_displacement,
    instantaneous_speed,
    movement_direction,
    speed_statistics,
    update_position,
)
from core.optical_flow import (
    calculate_farneback,
    detect_features,
    estimate_translation,
    extract_flow_vectors,
    track_lucas_kanade,
)
from core.video import (
    ROI,
    VideoError,
    VideoMetadata,
    VideoReader,
    create_roi_mask,
    to_grayscale,
    validate_roi,
)


@dataclass
class _TrackerState:
    algorithm: str
    roi: ROI
    center: Position
    points: np.ndarray
    measurements: list[MotionMeasurement] = field(default_factory=list)
    trajectory: list[Position | None] = field(default_factory=list)
    cumulative_distance: float = 0.0
    tracking_failures: int = 0
    status: str = "active"


def _time_for_frame(index: int, metadata: VideoMetadata) -> float | None:
    """Use source FPS only; processing speed never supplies timestamps."""
    return index / metadata.fps if metadata.fps is not None else None


def _roi_at_position(initial_roi: ROI, initial: Position, center: Position) -> ROI:
    return ROI(
        initial_roi.x + round(center[0] - initial[0]),
        initial_roi.y + round(center[1] - initial[1]),
        initial_roi.width,
        initial_roi.height,
    )


def _central_roi(roi: ROI) -> ROI:
    """Reduce the influence of background near a rectangular ROI's edges."""
    margin_x = round(roi.width * config.DENSE_ROI_INSET_FRACTION)
    margin_y = round(roi.height * config.DENSE_ROI_INSET_FRACTION)
    margin_x = min(margin_x, (roi.width - 1) // 2)
    margin_y = min(margin_y, (roi.height - 1) // 2)
    return ROI(
        roi.x + margin_x,
        roi.y + margin_y,
        roi.width - 2 * margin_x,
        roi.height - 2 * margin_y,
    )


def _appearance_matches(
    previous: np.ndarray, current: np.ndarray, roi: ROI, dx: float, dy: float
) -> bool:
    """Check that the translated central patch still resembles the object."""
    inside = _central_roi(roi)
    shifted = ROI(
        inside.x + round(dx), inside.y + round(dy), inside.width, inside.height
    )
    try:
        validate_roi(shifted, current)
    except ValueError:
        return False
    old_patch = previous[
        inside.y : inside.y + inside.height, inside.x : inside.x + inside.width
    ]
    new_patch = current[
        shifted.y : shifted.y + shifted.height,
        shifted.x : shifted.x + shifted.width,
    ]
    difference = np.mean(np.abs(old_patch.astype(np.float32) - new_patch))
    return bool(difference <= config.DENSE_MAX_MEAN_ABS_DIFFERENCE)


def _record_failure(
    state: _TrackerState,
    index: int,
    timestamp: float | None,
    reason: str,
    valid_vectors: int = 0,
) -> None:
    if state.status == "active":
        state.status = reason
        state.tracking_failures += 1
    state.trajectory.append(None)
    state.measurements.append(
        MotionMeasurement(
            state.algorithm,
            index,
            timestamp,
            None,
            None,
            None,
            None,
            None,
            None,
            state.cumulative_distance,
            reason,
            valid_vectors,
        )
    )


def _advance(
    state: _TrackerState,
    previous: np.ndarray,
    current: np.ndarray,
    initial_roi: ROI,
    initial_center: Position,
    index: int,
    timestamp: float | None,
    fps: float | None,
) -> None:
    if state.status != "active":
        _record_failure(state, index, timestamp, "unavailable")
        return

    try:
        if state.algorithm == "lucas-kanade":
            sparse = track_lucas_kanade(previous, current, state.points)
            vectors = sparse.vectors
            new_points = sparse.current_points
            reliable = sparse.status == "ok"
        else:
            flow = calculate_farneback(previous, current)
            vectors = extract_flow_vectors(flow, _central_roi(state.roi))
            new_points = state.points
            reliable = True
    except ValueError:
        _record_failure(state, index, timestamp, "tracking_lost")
        return

    try:
        translation = estimate_translation(vectors)
    except ValueError:
        _record_failure(state, index, timestamp, "tracking_lost")
        return
    if not reliable or translation.status != "ok":
        _record_failure(
            state, index, timestamp, "tracking_lost", translation.valid_vectors
        )
        return

    dx, dy = translation.dx, translation.dy
    new_center = update_position(state.center, dx, dy)
    new_roi = _roi_at_position(initial_roi, initial_center, new_center)
    try:
        validate_roi(new_roi, current)
    except ValueError:
        _record_failure(state, index, timestamp, "object_out_of_frame", len(vectors))
        return
    if state.algorithm == "farneback" and not _appearance_matches(
        previous, current, state.roi, dx, dy
    ):
        _record_failure(state, index, timestamp, "tracking_lost", len(vectors))
        return

    magnitude = displacement_magnitude(dx, dy)
    state.cumulative_distance += magnitude
    state.center, state.roi = new_center, new_roi
    state.trajectory.append(new_center)
    state.measurements.append(
        MotionMeasurement(
            state.algorithm,
            index,
            timestamp,
            new_center,
            dx,
            dy,
            magnitude,
            instantaneous_speed(magnitude, 1 / fps if fps is not None else None),
            movement_direction(dx, dy),
            state.cumulative_distance,
            "ok",
            len(vectors),
        )
    )
    if state.algorithm == "lucas-kanade":
        inside = (
            (new_points[:, 0] >= new_roi.x)
            & (new_points[:, 0] < new_roi.x + new_roi.width)
            & (new_points[:, 1] >= new_roi.y)
            & (new_points[:, 1] < new_roi.y + new_roi.height)
        )
        state.points = new_points[inside]
        if len(state.points) < config.MIN_VALID_VECTORS:
            state.points = detect_features(current, create_roi_mask(current, new_roi))


def analyze_video(
    path: str | Path,
    roi: ROI,
    algorithm: str = "both",
    *,
    progress: Callable[[int, int | None], None] | None = None,
    cancelled: Callable[[], bool] | None = None,
) -> dict[str, AnalysisResult]:
    """Analyze one video frame at a time with independent algorithm states."""
    if algorithm not in ("lucas-kanade", "farneback", "both"):
        raise ValueError("Unknown optical-flow algorithm.")
    names = ("lucas-kanade", "farneback") if algorithm == "both" else (algorithm,)
    with VideoReader(path) as reader:
        first = reader.read_frame()
        validate_roi(roi, first)
        previous = to_grayscale(first)
        initial_center = (roi.x + roi.width / 2, roi.y + roi.height / 2)
        points = (
            detect_features(previous, create_roi_mask(first, roi))
            if "lucas-kanade" in names
            else np.empty((0, 2), np.float32)
        )
        states = {
            name: _TrackerState(name, roi, initial_center, points.copy())
            for name in names
        }
        if "lucas-kanade" in states and len(points) < config.MIN_VALID_VECTORS:
            states["lucas-kanade"].status = "insufficient_features"
            states["lucas-kanade"].tracking_failures = 1
        for state in states.values():
            state.trajectory.append(initial_center)
            state.measurements.append(
                MotionMeasurement(
                    state.algorithm,
                    0,
                    _time_for_frame(0, reader.metadata),
                    initial_center,
                    None,
                    None,
                    None,
                    None,
                    None,
                    0.0,
                    "initial",
                    0,
                )
            )
        index = 0
        last_frame = first
        if progress:
            progress(1, reader.metadata.frame_count)
        while True:
            if cancelled and cancelled():
                for state in states.values():
                    if state.status == "active":
                        state.status = "cancelled"
                break
            try:
                current_frame = reader.read_frame()
            except VideoError:
                for state in states.values():
                    if state.status == "active":
                        state.status = "video_error"
                break
            if current_frame is None:
                break
            index += 1
            last_frame = current_frame
            current = to_grayscale(current_frame)
            timestamp = _time_for_frame(index, reader.metadata)
            if current.shape != previous.shape:
                for state in states.values():
                    _record_failure(state, index, timestamp, "invalid_frame")
            else:
                for state in states.values():
                    _advance(
                        state,
                        previous,
                        current,
                        roi,
                        initial_center,
                        index,
                        timestamp,
                        reader.metadata.fps,
                    )
            previous = current
            if progress:
                progress(index + 1, reader.metadata.frame_count)

        results = {}
        for state in states.values():
            speeds = [measurement.speed for measurement in state.measurements]
            average, maximum = speed_statistics(speeds)
            status = "completed" if state.status == "active" else state.status
            results[state.algorithm] = AnalysisResult(
                algorithm=state.algorithm,
                metadata=reader.metadata,
                measurements=state.measurements,
                trajectory=state.trajectory,
                processed_frames=index + 1,
                valid_measurements=sum(m.status == "ok" for m in state.measurements),
                tracking_failures=state.tracking_failures,
                average_speed=average,
                maximum_speed=maximum,
                traveled_distance=state.cumulative_distance,
                global_displacement=global_displacement(state.trajectory),
                status=status,
                final_roi=state.roi if state.trajectory[-1] is not None else None,
                last_frame=last_frame.copy(),
            )
        return results
