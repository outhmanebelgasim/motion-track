"""Headless scientific figures and image-coordinate conventions."""

from dataclasses import replace
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

from core.pipeline import analyze_video
from experiments.evaluation import evaluate_result
from experiments.generator import SyntheticConfig, generate_video
from visualization.exports import save_figure
from visualization.overlays import draw_analysis_frame
from visualization.plots import (
    plot_cumulative_distance,
    plot_direction,
    plot_displacement_error,
    plot_endpoint_error,
    plot_illumination_performance,
    plot_position_error,
    plot_positions,
    plot_processing_time,
    plot_repeated_displacement_error,
    plot_repeated_illumination_coverage,
    plot_rigidity_fields,
    plot_speed,
    plot_tracking_success,
    plot_trajectory,
)


def _reference(tmp_path: Path):
    generated = generate_video(SyntheticConfig(frame_count=4), tmp_path / "video")
    results = analyze_video(generated.path, generated.initial_roi, "both")
    return generated, results


def test_motion_figures_export_and_coordinate_system(tmp_path: Path) -> None:
    generated, results = _reference(tmp_path)
    figures = [
        plot_trajectory(results),
        plot_positions(results),
        plot_speed(results),
        plot_direction(results),
        plot_cumulative_distance(results),
        plot_trajectory(results, generated.ground_truth),
        plot_speed(results, generated.ground_truth),
        plot_position_error(results, generated.ground_truth),
        plot_endpoint_error(results, generated.ground_truth),
    ]
    assert figures[0].axes[0].yaxis_inverted()
    assert figures[0].axes[0].get_aspect() == 1.0
    assert len(figures[3].axes[0].collections) == 2  # Scatter; no angular line.
    for index, figure in enumerate(figures):
        path = tmp_path / f"plot_{index}.png"
        save_figure(figure, path)
        assert path.stat().st_size > 1000


def test_missing_measurements_and_undefined_direction(tmp_path: Path) -> None:
    generated, results = _reference(tmp_path)
    original = results["lucas-kanade"]
    measurements = original.measurements.copy()
    measurements[2] = replace(
        measurements[2],
        center=None,
        dx=None,
        dy=None,
        speed=None,
        direction=None,
        status="tracking_lost",
    )
    measurements[3] = replace(
        measurements[3],
        center=None,
        dx=None,
        dy=None,
        speed=None,
        direction=None,
        status="unavailable",
    )
    damaged = replace(
        original,
        measurements=measurements,
        trajectory=[*original.trajectory[:2], None, None],
        status="tracking_lost",
        final_roi=None,
    )
    trajectory = plot_trajectory({"lucas-kanade": damaged})
    xdata = trajectory.axes[0].lines[0].get_xdata()
    assert np.isnan(xdata[2]) and np.isnan(xdata[3])
    errors = plot_position_error({"lucas-kanade": damaged}, generated.ground_truth)
    ydata = errors.axes[0].lines[0].get_ydata()
    assert np.isnan(ydata[1]) and np.isnan(ydata[2])
    direction = plot_direction({"lucas-kanade": damaged})
    assert len(direction.axes[0].lines) == 0
    for figure in (trajectory, errors, direction):
        plt.close(figure)


def test_experiment_comparison_figures(tmp_path: Path) -> None:
    generated, results = _reference(tmp_path)
    rows = []
    for algorithm, result in results.items():
        metrics = evaluate_result(generated.ground_truth, result)
        rows.append(
            {
                "variant": "d02",
                "algorithm": algorithm,
                "mean_endpoint_error": metrics.mean_endpoint_error,
                "tracking_success_rate": metrics.tracking_success_rate,
                "processing_time": 0.1,
            }
        )
        rows.append(
            {
                "variant": "d40",
                "algorithm": algorithm,
                "mean_endpoint_error": None if algorithm == "farneback" else 0.02,
                "tracking_success_rate": 0 if algorithm == "farneback" else 1,
                "processing_time": 0.2,
            }
        )
    figures = [
        plot_displacement_error(rows),
        plot_tracking_success(rows),
        plot_illumination_performance(rows),
        plot_processing_time(rows),
    ]
    epe_far = figures[0].axes[0].lines[1].get_ydata()
    assert np.isnan(epe_far[1])
    assert [tick.get_text() for tick in figures[1].axes[0].get_xticklabels()] == [
        "2 px",
        "40 px",
    ]
    for index, figure in enumerate(figures):
        save_figure(figure, tmp_path / f"comparison_{index}.png")
    rigid = tmp_path / "rigid.png"
    deformable = tmp_path / "deformable.png"
    from matplotlib.figure import Figure

    for path in (rigid, deformable):
        image = Figure()
        image.savefig(path)
        plt.close(image)
    side_by_side = plot_rigidity_fields(str(rigid), str(deformable))
    assert len(side_by_side.axes) == 2
    assert side_by_side._suptitle.get_text().startswith("Champs de mouvement HSV")
    save_figure(side_by_side, tmp_path / "rigidity.png")


def test_stationary_direction_remains_unavailable(tmp_path: Path) -> None:
    video = generate_video(
        SyntheticConfig(frame_count=4, dx=0, dy=0), tmp_path / "stationary"
    )
    results = analyze_video(video.path, video.initial_roi, "both")
    figure = plot_direction(results)
    assert len(figure.axes[0].collections) == 0
    plt.close(figure)


def test_repeated_experiment_figures_keep_failed_conditions_unavailable() -> None:
    summary_rows = []
    for variant, magnitude in (("d02", 2), ("d40", 40)):
        for algorithm in ("lucas-kanade", "farneback"):
            failed = variant == "d40" and algorithm == "farneback"
            summary_rows.append(
                {
                    "experiment_id": "E02_displacement",
                    "variant": variant,
                    "algorithm": algorithm,
                    "mean_endpoint_error_mean": None if failed else 0.01 * magnitude,
                    "mean_endpoint_error_sample_sd": None if failed else 0.001,
                    "valid_measurement_coverage": 0.0 if failed else 1.0,
                }
            )
    for variant, coverage in (
        ("constant", 1.0),
        ("moderate", 1.0),
        ("strong", 0.0),
    ):
        for algorithm in ("lucas-kanade", "farneback"):
            summary_rows.append(
                {
                    "experiment_id": "E03_illumination",
                    "variant": variant,
                    "algorithm": algorithm,
                    "valid_measurement_coverage": coverage,
                }
            )

    displacement = plot_repeated_displacement_error(summary_rows)
    farneback = next(
        line for line in displacement.axes[0].lines if line.get_label() == "Farnebäck"
    )
    assert np.isnan(farneback.get_ydata()[-1])
    assert any(text.get_text() == "Échec" for text in displacement.axes[0].texts)

    illumination = plot_repeated_illumination_coverage(summary_rows)
    bars = illumination.axes[0].patches
    assert [bar.get_height() for bar in bars] == [100, 100, 0, 100, 100, 0]
    displacement.clear()
    illumination.clear()


def test_analysis_overlay_labels_fit_original_frame(
    tmp_path: Path, monkeypatch
) -> None:
    video, results = _reference(tmp_path)
    result = results["lucas-kanade"]
    original = cv2.putText
    labels = []

    def check_text(image, text, origin, font, scale, color, thickness, line_type):
        width, _ = cv2.getTextSize(text, font, scale, thickness)[0]
        assert origin[0] + width <= image.shape[1]
        assert origin[1] <= image.shape[0]
        labels.append(text)
        return original(image, text, origin, font, scale, color, thickness, line_type)

    monkeypatch.setattr(cv2, "putText", check_text)
    annotated = draw_analysis_frame(result.last_frame, result, 3, video.initial_roi)
    assert annotated.shape == result.last_frame.shape
    assert len(labels) == 4
