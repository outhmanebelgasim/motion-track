"""Synthetic rendering and exact rigid-motion ground truth."""

import csv
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from core.video import VideoReader, to_grayscale
from experiments.generator import SyntheticConfig, generate_video, rendered_positions


def _frames(path: Path) -> list[np.ndarray]:
    with VideoReader(path) as reader:
        frames = []
        while (frame := reader.read_frame()) is not None:
            frames.append(to_grayscale(frame))
    return frames


def test_reproducible_rendering_and_seed(tmp_path: Path) -> None:
    settings = SyntheticConfig(frame_count=4, seed=8)
    first = generate_video(settings, tmp_path / "first")
    second = generate_video(settings, tmp_path / "second")
    assert first.ground_truth == second.ground_truth
    assert all(
        np.array_equal(a, b) for a, b in zip(_frames(first.path), _frames(second.path))
    )
    changed = generate_video(replace(settings, seed=9), tmp_path / "third")
    assert not np.array_equal(_frames(first.path)[0], _frames(changed.path)[0])
    with pytest.raises(FileExistsError):
        generate_video(settings, tmp_path / "first")


def test_ground_truth_matches_rendered_positions_and_csv(tmp_path: Path) -> None:
    settings = SyntheticConfig(frame_count=4, dx=2.5, dy=-1, initial_y=50)
    generated = generate_video(settings, tmp_path / "diagonal")
    positions = rendered_positions(settings)
    assert positions == [(40, 50), (42, 49), (45, 48), (48, 47)]
    rows = generated.ground_truth
    assert [(row.roi.x, row.roi.y) for row in rows] == positions
    assert [(row.center_x, row.center_y) for row in rows] == [
        (x + 24, y + 24) for x, y in positions
    ]
    assert [(row.dx, row.dy) for row in rows[1:]] == [(2, -1), (3, -1), (3, -1)]
    assert rows[1].speed == pytest.approx(30 * np.hypot(2, 1))
    assert rows[0].direction is None
    assert rows[-1].cumulative_distance == pytest.approx(
        np.hypot(2, 1) + 2 * np.hypot(3, 1)
    )
    with generated.ground_truth_path.open(newline="", encoding="utf-8") as stream:
        saved = list(csv.DictReader(stream))
    assert len(saved) == 4
    assert saved[0]["dx"] == "NA"
    assert float(saved[-1]["center_x"]) == 72
    with generated.parameters_path.open(encoding="utf-8") as stream:
        parameters = json.load(stream)
    assert (
        parameters["position_rounding"]
        == "Python round of cumulative subpixel position"
    )


def test_boundary_validation_precedes_file_creation(tmp_path: Path) -> None:
    settings = SyntheticConfig(dx=40)
    destination = tmp_path / "invalid"
    with pytest.raises(ValueError, match="leave"):
        generate_video(settings, destination)
    assert not destination.exists()
    with pytest.raises(ValueError):
        rendered_positions(replace(settings, fps=0))
    with pytest.raises(ValueError):
        rendered_positions(replace(settings, speed_factors=(1, 2)))
    with pytest.raises(ValueError):
        rendered_positions(replace(settings, width=128.5))
    with pytest.raises(ValueError):
        rendered_positions(replace(settings, speed_factors=(1, None, 1, 1, 1, 1, 1)))


def test_stationary_and_variable_speed(tmp_path: Path) -> None:
    stationary = generate_video(
        SyntheticConfig(dx=0, dy=0, frame_count=4), tmp_path / "stationary"
    )
    assert all(
        row.speed == 0 and row.direction is None for row in stationary.ground_truth[1:]
    )
    variable = generate_video(
        SyntheticConfig(dx=1, dy=0, frame_count=5, speed_factors=(1, 2, 3, 1)),
        tmp_path / "variable",
    )
    assert [row.dx for row in variable.ground_truth[1:]] == [1, 2, 3, 1]
    assert [row.speed for row in variable.ground_truth[1:]] == [30, 60, 90, 30]


def test_vertical_motion_direction_and_positions() -> None:
    settings = SyntheticConfig(frame_count=4, dx=0, dy=-3, initial_y=60)
    assert rendered_positions(settings) == [(40, 60), (40, 57), (40, 54), (40, 51)]
    assert settings.direction_degrees == 90


def test_illumination_clipping_and_deformation(tmp_path: Path) -> None:
    settings = SyntheticConfig(
        frame_count=3, dx=0, dy=0, brightness_offsets=(0, 80, 255)
    )
    generated = generate_video(settings, tmp_path / "light")
    frames = _frames(generated.path)
    assert frames[0][0, 0] == pytest.approx(20, abs=3)
    assert frames[1][0, 0] == pytest.approx(100, abs=3)
    assert frames[2][0, 0] == pytest.approx(255, abs=3)
    deformable = generate_video(
        replace(settings, brightness_offsets=None, deformable=True),
        tmp_path / "deformable",
    )
    assert deformable.ground_truth is None
    assert deformable.ground_truth_path is None
    assert not (tmp_path / "deformable" / "ground_truth.csv").exists()
    assert deformable.initial_roi.width == settings.object_width + 6
    assert not np.array_equal(_frames(deformable.path)[0], _frames(deformable.path)[1])
