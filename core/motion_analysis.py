"""Kinematics and trajectory records for one tracked object."""

import math
from dataclasses import dataclass, field

import numpy as np

from core.video import ROI, VideoMetadata

Position = tuple[float, float]
Displacement = tuple[float, float]


def displacement_components(previous: Position, current: Position) -> Displacement:
    """Return horizontal and vertical image-coordinate displacement."""
    return current[0] - previous[0], current[1] - previous[1]


def displacement_magnitude(dx: float, dy: float) -> float:
    """Return Euclidean displacement in pixels."""
    if not math.isfinite(dx) or not math.isfinite(dy):
        raise ValueError("Displacement must be finite.")
    return math.hypot(dx, dy)


def instantaneous_speed(distance: float, delta_time: float | None) -> float | None:
    """Return pixels per second, or None without a reliable time interval."""
    if not math.isfinite(distance) or distance < 0:
        raise ValueError("Distance must be finite and nonnegative.")
    if delta_time is None:
        return None
    if not math.isfinite(delta_time) or delta_time <= 0:
        raise ValueError("Time interval must be finite and positive.")
    return distance / delta_time


def movement_direction(dx: float, dy: float) -> float | None:
    """Return degrees counterclockwise from image-right; None at rest."""
    magnitude = displacement_magnitude(dx, dy)
    if magnitude == 0:
        return None
    return math.degrees(math.atan2(-dy, dx)) % 360.0


def update_position(previous: Position, dx: float, dy: float) -> Position:
    """Advance an object center in original image coordinates."""
    displacement_magnitude(dx, dy)
    if not all(math.isfinite(value) for value in previous):
        raise ValueError("Previous position must be finite.")
    return previous[0] + dx, previous[1] + dy


def reconstruct_trajectory(
    initial: Position, displacements: list[Displacement | None]
) -> list[Position | None]:
    """Stop reconstruction at the first unknown displacement."""
    trajectory: list[Position | None] = [initial]
    for displacement in displacements:
        previous = trajectory[-1]
        if previous is None or displacement is None:
            trajectory.append(None)
        else:
            trajectory.append(update_position(previous, *displacement))
    return trajectory


def total_traveled_distance(displacements: list[Displacement | None]) -> float:
    """Sum consecutive known distances, stopping at an unknown gap."""
    distance = 0.0
    for item in displacements:
        if item is None:
            break
        distance += displacement_magnitude(*item)
    return distance


def global_displacement(trajectory: list[Position | None]) -> float | None:
    """Measure initial-to-final distance only when the final position is known."""
    if not trajectory or trajectory[0] is None or trajectory[-1] is None:
        return None
    return displacement_magnitude(
        *displacement_components(trajectory[0], trajectory[-1])
    )


def speed_statistics(speeds: list[float | None]) -> tuple[float | None, float | None]:
    """Return mean and maximum valid speed, or unavailable values."""
    valid = [speed for speed in speeds if speed is not None]
    if any(not math.isfinite(speed) or speed < 0 for speed in valid):
        raise ValueError("Speeds must be finite and nonnegative.")
    if not valid:
        return None, None
    return sum(valid) / len(valid), max(valid)


@dataclass(frozen=True)
class MotionMeasurement:
    algorithm: str
    frame_index: int
    timestamp: float | None
    center: Position | None
    dx: float | None
    dy: float | None
    magnitude: float | None
    speed: float | None
    direction: float | None
    cumulative_distance: float
    status: str
    valid_vectors: int


@dataclass(frozen=True)
class AnalysisResult:
    algorithm: str
    metadata: VideoMetadata
    measurements: list[MotionMeasurement]
    trajectory: list[Position | None]
    processed_frames: int
    valid_measurements: int
    tracking_failures: int
    average_speed: float | None
    maximum_speed: float | None
    traveled_distance: float
    global_displacement: float | None
    status: str
    final_roi: ROI | None
    last_frame: np.ndarray = field(repr=False)

    @property
    def initial_position(self) -> Position:
        return self.trajectory[0]

    @property
    def final_position(self) -> Position | None:
        return self.trajectory[-1]
