"""Kinematic calculations in original image coordinates."""

import math

import pytest

from core.motion_analysis import (
    displacement_components,
    displacement_magnitude,
    global_displacement,
    instantaneous_speed,
    movement_direction,
    reconstruct_trajectory,
    speed_statistics,
    total_traveled_distance,
    update_position,
)


def test_displacement_speed_and_position() -> None:
    dx, dy = displacement_components((10, 20), (13, 24))
    assert (dx, dy) == (3, 4)
    assert displacement_magnitude(dx, dy) == 5
    assert instantaneous_speed(5, 0.1) == 50
    assert update_position((10, 20), dx, dy) == (13, 24)
    with pytest.raises(ValueError):
        instantaneous_speed(5, 0)
    with pytest.raises(ValueError):
        displacement_magnitude(math.nan, 1)


@pytest.mark.parametrize(
    "dx,dy,expected",
    [
        (1, 0, 0),
        (1, -1, 45),
        (0, -1, 90),
        (-1, -1, 135),
        (-1, 0, 180),
        (-1, 1, 225),
        (0, 1, 270),
        (1, 1, 315),
    ],
)
def test_direction_in_all_octants(dx: int, dy: int, expected: int) -> None:
    assert movement_direction(dx, dy) == pytest.approx(expected)


def test_stationary_and_missing_time() -> None:
    assert movement_direction(0, 0) is None
    assert displacement_magnitude(0, 0) == 0
    assert instantaneous_speed(0, 1 / 30) == 0
    assert instantaneous_speed(3, None) is None
    assert speed_statistics([None, None]) == (None, None)


def test_distance_trajectory_and_missing_gap() -> None:
    moves = [(3, 4), (0, -2), None, (10, 0)]
    trajectory = reconstruct_trajectory((1, 2), moves)
    assert trajectory == [(1, 2), (4, 6), (4, 4), None, None]
    assert total_traveled_distance(moves) == 7
    assert global_displacement(trajectory) is None
    assert global_displacement(trajectory[:3]) == pytest.approx(math.sqrt(13))
    assert global_displacement([(1, 2), (4, 6)]) == 5


def test_average_and_maximum_speed() -> None:
    assert speed_statistics([10, None, 20, 30]) == (20, 30)
    with pytest.raises(ValueError):
        speed_statistics([2, math.inf])
