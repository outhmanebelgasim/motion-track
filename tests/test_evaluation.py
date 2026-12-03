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
from experiments.evaluation import (
    evaluate_result,
    run_experiments,
    run_repeated_experiments,
    summarize_repeated_results,
)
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
    quiet_root = tmp_path / "quiet"
    quiet_rows = run_experiments(
        "reference", quiet_root, seed=17, save_visualizations=False
    )
    assert len(quiet_rows) == 2
    assert not list(quiet_root.rglob("*.png"))
    full_rows = run_experiments(
        "reference", tmp_path / "full-export", seed=17, full_export=True
    )
    assert len(full_rows) == 2
    assert (
        tmp_path
        / "full-export"
        / "E01_reference"
        / "reference"
        / "analysis_export"
        / "annotated_lucas_kanade.avi"
    ).is_file()
    assert (
        tmp_path
        / "full-export"
        / "E01_reference"
        / "comparison_figures"
        / "processing_time.png"
    ).is_file()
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


def test_repeated_summary_keeps_failed_samples_unavailable() -> None:
    template = {
        "experiment_id": "E01_reference",
        "variant": "reference",
        "algorithm": "lucas-kanade",
        "qualitative_only": False,
        "expected_intervals": 3,
        "mean_position_error": 0.1,
        "position_rmse": 0.2,
        "mean_endpoint_error": 0.3,
        "speed_mae": 1.0,
        "final_position_error": 0.4,
        "processing_time": 0.1,
        "valid_measurements": 3,
        "failed_measurements": 0,
        "speed_valid_measurements": 3,
        "analysis_status": "completed",
    }
    rows = [
        {"seed": 17, **template},
        {
            **template,
            "seed": 42,
            "mean_position_error": 0.2,
            "position_rmse": 0.3,
            "mean_endpoint_error": None,
            "speed_mae": None,
            "final_position_error": None,
            "processing_time": 0.2,
            "valid_measurements": 2,
            "failed_measurements": 1,
            "speed_valid_measurements": 2,
            "analysis_status": "tracking_lost",
        },
        {
            **template,
            "seed": 123,
            "mean_position_error": None,
            "position_rmse": None,
            "mean_endpoint_error": None,
            "speed_mae": None,
            "final_position_error": None,
            "processing_time": 0.3,
            "valid_measurements": 0,
            "failed_measurements": 3,
            "speed_valid_measurements": 0,
            "analysis_status": "tracking_lost",
        },
    ]

    [summary] = summarize_repeated_results(rows)
    assert summary["valid_measurement_coverage"] == pytest.approx(5 / 9)
    assert summary["speed_coverage"] == pytest.approx(5 / 9)
    assert summary["mean_position_error_mean"] == pytest.approx(0.15)
    assert summary["mean_position_error_sample_sd"] == pytest.approx(
        math.sqrt(0.005)
    )
    assert summary["mean_endpoint_error_mean"] == pytest.approx(0.3)
    assert summary["mean_endpoint_error_valid_runs"] == 1
    assert summary["final_position_error_mean"] == pytest.approx(0.4)
    assert summary["final_position_error_valid_runs"] == 1
    assert summary["processing_time_mean"] == pytest.approx(0.2)
    assert summary["processing_time_sample_sd"] == pytest.approx(0.1)


def test_repeated_summary_keeps_deformation_qualitative() -> None:
    rows = [
        {
            "seed": seed,
            "experiment_id": "E04_rigidity",
            "variant": "deformable",
            "algorithm": "farneback",
            "qualitative_only": True,
            "analysis_status": status,
            "processing_time": elapsed,
            "mean_endpoint_error": None,
        }
        for seed, status, elapsed in (
            (17, "completed", 0.1),
            (42, "tracking_lost", 0.2),
        )
    ]

    [summary] = summarize_repeated_results(rows)
    assert summary["valid_measurement_coverage"] is None
    assert summary["mean_endpoint_error_mean"] is None
    assert summary["mean_endpoint_error_valid_runs"] == 0
    assert summary["processing_time_mean"] == pytest.approx(0.15)
    assert summary["analysis_statuses"] == "completed;tracking_lost"


def test_repeated_runner_validates_seeds_and_protects_existing_outputs(
    tmp_path: Path,
) -> None:
    with pytest.raises(ValueError, match="unique"):
        run_repeated_experiments(tmp_path / "duplicate", (17, 17))

    existing = tmp_path / "existing"
    (existing / "seed-17").mkdir(parents=True)
    with pytest.raises(FileExistsError):
        run_repeated_experiments(existing, (17,))
