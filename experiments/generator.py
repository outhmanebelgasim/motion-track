"""Reproducible single-object videos and exact rigid-motion ground truth."""

import csv
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np

from core.motion_analysis import displacement_magnitude, movement_direction
from core.video import ROI, VideoReader


@dataclass(frozen=True)
class SyntheticConfig:
    width: int = 128
    height: int = 128
    fps: float = 30.0
    frame_count: int = 8
    object_width: int = 48
    object_height: int = 48
    initial_x: int = 40
    initial_y: int = 40
    dx: float = 3.0
    dy: float = 2.0
    speed_factors: tuple[float, ...] | None = None
    brightness_offsets: tuple[int, ...] | None = None
    deformable: bool = False
    seed: int = 17

    @property
    def direction_degrees(self) -> float | None:
        """Direction implied by the configured translation vector."""
        return movement_direction(self.dx, self.dy)


@dataclass(frozen=True)
class GroundTruthRow:
    frame_index: int
    timestamp: float
    center_x: float
    center_y: float
    dx: float | None
    dy: float | None
    displacement: float | None
    speed: float | None
    direction: float | None
    cumulative_distance: float
    roi: ROI


@dataclass(frozen=True)
class GeneratedVideo:
    path: Path
    parameters_path: Path
    ground_truth_path: Path | None
    initial_roi: ROI
    ground_truth: list[GroundTruthRow] | None
    config: SyntheticConfig


def rendered_positions(config: SyntheticConfig) -> list[tuple[int, int]]:
    """Validate and return the exact integer positions that will be rendered."""
    integers = (
        config.width,
        config.height,
        config.frame_count,
        config.object_width,
        config.object_height,
        config.initial_x,
        config.initial_y,
        config.seed,
    )
    numbers = (config.fps, config.dx, config.dy)
    if any(type(value) is not int for value in integers) or any(
        type(value) not in (int, float) for value in numbers
    ):
        raise ValueError("Synthetic dimensions and motion settings have invalid types.")
    if (
        config.width < 2
        or config.height < 2
        or config.width % 2
        or config.height % 2
        or config.frame_count < 2
        or config.object_width < 16
        or config.object_height < 16
        or not math.isfinite(config.fps)
        or config.fps <= 0
        or not all(math.isfinite(value) for value in (config.dx, config.dy))
        or not all(type(value) is int for value in (config.initial_x, config.initial_y))
    ):
        raise ValueError("Invalid synthetic video dimensions, FPS, or motion.")
    factors = (
        config.speed_factors
        if config.speed_factors is not None
        else (1.0,) * (config.frame_count - 1)
    )
    offsets = (
        config.brightness_offsets
        if config.brightness_offsets is not None
        else (0,) * config.frame_count
    )
    if not isinstance(factors, (tuple, list)) or not isinstance(offsets, (tuple, list)):
        raise ValueError("Speed and brightness schedules must be sequences.")
    if (
        len(factors) != config.frame_count - 1
        or any(
            type(value) not in (int, float) or not math.isfinite(value) or value < 0
            for value in factors
        )
        or len(offsets) != config.frame_count
        or any(type(value) is not int or abs(value) > 255 for value in offsets)
        or type(config.seed) is not int
        or config.seed < 0
    ):
        raise ValueError("Invalid speed, illumination, or random-seed settings.")
    positions = [(config.initial_x, config.initial_y)]
    cumulative_x = float(config.initial_x)
    cumulative_y = float(config.initial_y)
    for factor in factors:
        cumulative_x += config.dx * factor
        cumulative_y += config.dy * factor
        positions.append((round(cumulative_x), round(cumulative_y)))
    margin = 3 if config.deformable else 0
    for x, y in positions:
        if (
            x - margin < 0
            or y < 0
            or x + config.object_width + margin > config.width
            or y + config.object_height > config.height
        ):
            raise ValueError("Synthetic object would leave the video frame.")
    return positions


def build_ground_truth(config: SyntheticConfig) -> list[GroundTruthRow] | None:
    """Describe rendered rigid positions; deformable motion has no rigid GT."""
    if config.deformable:
        rendered_positions(config)
        return None
    positions = rendered_positions(config)
    rows = []
    traveled = 0.0
    for index, (x, y) in enumerate(positions):
        if index:
            dx = x - positions[index - 1][0]
            dy = y - positions[index - 1][1]
            distance = displacement_magnitude(dx, dy)
            traveled += distance
            speed = distance * config.fps
            direction = movement_direction(dx, dy)
        else:
            dx = dy = distance = speed = direction = None
        rows.append(
            GroundTruthRow(
                frame_index=index,
                timestamp=index / config.fps,
                center_x=x + config.object_width / 2,
                center_y=y + config.object_height / 2,
                dx=dx,
                dy=dy,
                displacement=distance,
                speed=speed,
                direction=direction,
                cumulative_distance=traveled,
                roi=ROI(x, y, config.object_width, config.object_height),
            )
        )
    return rows


def _write_ground_truth(path: Path, rows: list[GroundTruthRow]) -> None:
    fields = (
        "frame_index",
        "timestamp",
        "center_x",
        "center_y",
        "dx",
        "dy",
        "displacement",
        "speed",
        "direction",
        "cumulative_distance",
        "roi_x",
        "roi_y",
        "roi_width",
        "roi_height",
    )
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            values = asdict(row)
            roi = values.pop("roi")
            values.update({f"roi_{key}": value for key, value in roi.items()})
            writer.writerow(
                {key: "NA" if value is None else value for key, value in values.items()}
            )


def generate_video(config: SyntheticConfig, directory: str | Path) -> GeneratedVideo:
    """Write a validated MJPG video, parameters, and rigid ground truth."""
    positions = rendered_positions(config)
    ground_truth = build_ground_truth(config)
    directory = Path(directory)
    video_path = directory / "video.avi"
    parameters_path = directory / "parameters.json"
    ground_truth_path = directory / "ground_truth.csv"
    targets = [video_path, parameters_path]
    if ground_truth is not None:
        targets.append(ground_truth_path)
    if any(path.exists() for path in targets):
        raise FileExistsError(
            "Experiment outputs already exist; choose a new directory."
        )
    directory.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(config.seed)
    texture = rng.integers(
        40, 220, (config.object_height, config.object_width), dtype=np.uint8
    )
    offsets = (
        config.brightness_offsets
        if config.brightness_offsets is not None
        else (0,) * config.frame_count
    )
    writer = cv2.VideoWriter(
        str(video_path),
        cv2.VideoWriter_fourcc(*"MJPG"),
        config.fps,
        (config.width, config.height),
    )
    if not writer.isOpened():
        writer.release()
        raise ValueError("OpenCV MJPG writer could not open the synthetic video.")
    try:
        for index, (x, y) in enumerate(positions):
            gray = np.full((config.height, config.width), 20, dtype=np.uint8)
            if config.deformable:
                for row in range(config.object_height):
                    shift = round(
                        3 * math.sin(2 * math.pi * row / config.object_height + index)
                    )
                    gray[y + row, x + shift : x + shift + config.object_width] = (
                        texture[row]
                    )
            else:
                gray[y : y + config.object_height, x : x + config.object_width] = (
                    texture
                )
            if offsets[index]:
                gray = np.clip(gray.astype(np.int32) + offsets[index], 0, 255).astype(
                    np.uint8
                )
            writer.write(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR))
    finally:
        writer.release()

    with VideoReader(video_path) as reader:
        decoded = 0
        while reader.read_frame() is not None:
            decoded += 1
    if decoded != config.frame_count:
        raise ValueError(
            f"Synthetic video decoded {decoded}/{config.frame_count} frames."
        )

    parameters = asdict(config)
    parameters.update(
        {
            "direction_degrees": config.direction_degrees,
            "codec": "MJPG",
            "background_intensity": 20,
            "brightness_rule": "clip(base_intensity + offset[frame], 0, 255)",
            "position_rounding": "Python round of cumulative subpixel position",
            "deformation": (
                "per-row horizontal shift: round(3*sin(2*pi*row/object_height + frame))"
                if config.deformable
                else None
            ),
        }
    )
    with parameters_path.open("w", encoding="utf-8") as stream:
        json.dump(parameters, stream, indent=2, ensure_ascii=False)
    if ground_truth is not None:
        _write_ground_truth(ground_truth_path, ground_truth)
    return GeneratedVideo(
        video_path,
        parameters_path,
        ground_truth_path if ground_truth is not None else None,
        ROI(
            config.initial_x - (3 if config.deformable else 0),
            config.initial_y,
            config.object_width + (6 if config.deformable else 0),
            config.object_height,
        ),
        ground_truth,
        config,
    )
