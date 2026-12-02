"""Aligned global-motion metrics and offline experiment integration."""

import csv
import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from core.motion_analysis import AnalysisResult, MotionMeasurement
from core.pipeline import analyze_video
from core.video import ROI, VideoMetadata
from experiments.evaluation import evaluate_result, run_experiments
from experiments.generator import SyntheticConfig, build_ground_truth, generate_video
from main import main


def _estimated_result() -> tuple[list, AnalysisResult]:
    truth = build_ground_truth(SyntheticConfig(frame_count=4, dx=3, dy=0))
    measurements = [
        MotionMeasurement(
            "lucas-kanade",
            0,
            0.0,
            (64, 64),
            None,
            None,
            None,
            None,
            None,
            0,
            "initial",
            0,
        )
    ]
    for index in range(1, 4):
        measurements.append(
            MotionMeasurement(
                "lucas-kanade",
                index,
                index / 30,
                (64 + 4 * index, 64),
                4,
                0,
                4,
                120,
                0,
                4 * index,
                "ok",
                10,
            )
        )
    result = AnalysisResult(
        algorithm="lucas-kanade",
        metadata=VideoMetadata("synthetic.avi", 128, 128, 30, 4, 4 / 30),
        measurements=measurements,
        trajectory=[row.center for row in measurements],
        processed_frames=4,
        valid_measurements=3,
        tracking_failures=0,
        average_speed=120,
        maximum_speed=120,
        traveled_distance=12,
        global_displacement=12,
        status="completed",
        final_roi=ROI(52, 40, 48, 48),
        last_frame=np.zeros((128, 128, 3), dtype=np.uint8),
    )
    return truth, result


def test_aligned_position_rmse_epe_and_speed_error() -> None:
    truth, result = _estimated_result()
    result = replace(result, measurements=list(reversed(result.measurements)))
    metrics = evaluate_result(truth, result, processing_time=0.5)
    assert metrics.expected_intervals == 3
    assert metrics.valid_measurements == 3
    assert metrics.failed_measurements == 0
    assert metrics.tracking_success_rate == 1
    assert metrics.valid_measurement_coverage == 1
    assert metrics.mean_position_error == 2
    assert metrics.position_rmse == pytest.approx(math.sqrt(14 / 3))
    assert metrics.mean_endpoint_error == 1
    assert metrics.speed_mae == 30
    assert metrics.final_position_error == 3
    assert metrics.processing_time == 0.5
    assert metrics.processing_fps == 8


def test_missing_measurements_coverage_and_final_error() -> None:
    truth, result = _estimated_result()
    partial = replace(
        result,
        measurements=result.measurements[:3],
        processed_frames=3,
        valid_measurements=2,
        status="tracking_lost",
    )
    metrics = evaluate_result(truth, partial, processing_time=0.5)
    assert metrics.valid_measurements == 2
    assert metrics.failed_measurements == 1
    assert metrics.tracking_success_rate == pytest.approx(2 / 3)
    assert metrics.valid_measurement_coverage == pytest.approx(2 / 3)
    assert metrics.final_position_error is None
    assert metrics.mean_position_error == 1.5
    assert metrics.processing_fps is None


def test_nonfinite_and_missing_speed_are_excluded() -> None:
    truth, result = _estimated_result()
    rows = result.measurements.copy()
    rows[2] = replace(rows[2], center=(math.nan, 64))
    rows[3] = replace(rows[3], speed=None)
    metrics = evaluate_result(truth, replace(result, measurements=rows))
    assert metrics.valid_measurements == 2
    assert metrics.failed_measurements == 1
    assert metrics.mean_endpoint_error == 1
    assert metrics.speed_valid_measurements == 1
    assert metrics.speed_coverage == pytest.approx(1 / 3)
    assert metrics.speed_mae == 30
    with pytest.raises(ValueError):
        evaluate_result(truth, result, processing_time=0)


def test_actual_generated_video_both_algorithms(tmp_path: Path) -> None:
    generated = generate_video(SyntheticConfig(), tmp_path / "reference")
    results = analyze_video(generated.path, generated.initial_roi, "both")
    for algorithm in ("lucas-kanade", "farneback"):
        metrics = evaluate_result(generated.ground_truth, results[algorithm])
        assert metrics.expected_intervals == 7
        assert metrics.valid_measurements == 7
        assert metrics.final_position_error is not None
        assert metrics.final_position_error < 2
        assert metrics.mean_endpoint_error < 1


def test_reference_runner_and_cli_outputs(tmp_path: Path) -> None:
    root = tmp_path / "lab"
    rows = run_experiments("reference", root, seed=17)
    assert len(rows) == 2
    assert all(row["expected_intervals"] == 7 for row in rows)
    scenario = root / "E01_reference"
    with (scenario / "summary.csv").open(newline="", encoding="utf-8") as stream:
        saved = list(csv.DictReader(stream))
    assert len(saved) == 2
    assert (scenario / "reference" / "video.avi").exists()
    assert (scenario / "reference" / "figures" / "dense_hsv.png").exists()
    with pytest.raises(FileExistsError):
        run_experiments("reference", root, seed=17)
    assert (
        main(
            [
                "--experiment",
                "stationary",
                "--headless",
                "--output-dir",
                str(tmp_path / "cli"),
            ]
        )
        == 0
    )
