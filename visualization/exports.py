"""Reusable CSV, JSON, figure, and incremental annotated-video exports."""

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

import config
from core.motion_analysis import AnalysisResult
from core.optical_flow import calculate_farneback, detect_features, track_lucas_kanade
from core.results_io import write_csv, write_json
from core.video import ROI, VideoReader, create_roi_mask, to_grayscale
from experiments.evaluation import aligned_error_series
from experiments.generator import GroundTruthRow
from visualization.overlays import (
    draw_analysis_frame,
    draw_dense_vectors,
    draw_lk_arrows,
)
from visualization.plots import (
    MATPLOTLIB_LOCK,
    plot_cumulative_distance,
    plot_direction,
    plot_endpoint_error,
    plot_position_error,
    plot_positions,
    plot_speed,
    plot_trajectory,
)


def save_figure(figure: Figure, path: Path, dpi: int = 220) -> None:
    """Render a standalone Agg figure without touching pyplot's global registry."""
    with MATPLOTLIB_LOCK:
        try:
            if path.exists():
                raise FileExistsError(path)
            FigureCanvasAgg(figure)
            figure.savefig(path, dpi=dpi, facecolor="white")
        finally:
            figure.clear()


def export_measurements_csv(path: Path, result: AnalysisResult) -> None:
    """Write every frame, including explicit NA values after tracking loss."""
    fields = (
        "algorithm",
        "frame_index",
        "timestamp",
        "center_x",
        "center_y",
        "dx",
        "dy",
        "displacement_magnitude",
        "instantaneous_speed",
        "direction",
        "cumulative_distance",
        "tracking_status",
        "valid_vectors",
    )
    rows = [
        {
            "algorithm": m.algorithm,
            "frame_index": m.frame_index,
            "timestamp": m.timestamp,
            "center_x": m.center[0] if m.center is not None else None,
            "center_y": m.center[1] if m.center is not None else None,
            "dx": m.dx,
            "dy": m.dy,
            "displacement_magnitude": m.magnitude,
            "instantaneous_speed": m.speed,
            "direction": m.direction,
            "cumulative_distance": m.cumulative_distance,
            "tracking_status": m.status,
            "valid_vectors": m.valid_vectors,
        }
        for m in result.measurements
    ]
    write_csv(path, fields, rows)


def export_aligned_csv(
    path: Path, ground_truth: Sequence[GroundTruthRow], result: AnalysisResult
) -> None:
    """Align estimated and true centers, vectors, speeds, and tracking status."""
    estimates = {m.frame_index: m for m in result.measurements}
    samples = aligned_error_series(list(ground_truth), result)
    coverage = sum(sample.position_error is not None for sample in samples) / len(
        samples
    )
    fields = (
        "algorithm",
        "frame_index",
        "timestamp",
        "ground_truth_x",
        "ground_truth_y",
        "estimated_x",
        "estimated_y",
        "ground_truth_dx",
        "ground_truth_dy",
        "estimated_dx",
        "estimated_dy",
        "ground_truth_speed",
        "estimated_speed",
        "tracking_status",
        "valid_measurement_coverage",
    )
    rows = []
    for gt in ground_truth:
        estimated = estimates.get(gt.frame_index)
        rows.append(
            {
                "algorithm": result.algorithm,
                "frame_index": gt.frame_index,
                "timestamp": gt.timestamp,
                "ground_truth_x": gt.center_x,
                "ground_truth_y": gt.center_y,
                "estimated_x": estimated.center[0]
                if estimated and estimated.center
                else None,
                "estimated_y": estimated.center[1]
                if estimated and estimated.center
                else None,
                "ground_truth_dx": gt.dx,
                "ground_truth_dy": gt.dy,
                "estimated_dx": estimated.dx if estimated else None,
                "estimated_dy": estimated.dy if estimated else None,
                "ground_truth_speed": gt.speed,
                "estimated_speed": estimated.speed if estimated else None,
                "tracking_status": estimated.status if estimated else "missing",
                "valid_measurement_coverage": coverage,
            }
        )
    write_csv(path, fields, rows)


def _roi_for_center(
    initial_roi: ROI, initial: tuple[float, float], center: tuple[float, float]
) -> ROI:
    return ROI(
        initial_roi.x + round(center[0] - initial[0]),
        initial_roi.y + round(center[1] - initial[1]),
        initial_roi.width,
        initial_roi.height,
    )


def export_annotated_video(
    source: str | Path,
    destination: Path,
    result: AnalysisResult,
    initial_roi: ROI,
    *,
    progress: Callable[[int, int], None] | None = None,
    cancelled: Callable[[], bool] | None = None,
) -> dict[str, object]:
    """Replay one frame at a time and write original-size flow annotations."""
    if destination.exists():
        raise FileExistsError(destination)
    with VideoReader(source) as reader:
        fps = reader.metadata.fps
        if fps is None:
            raise ValueError("Annotated video requires valid source FPS.")
        if cancelled and cancelled():
            return {
                "path": None,
                "codec": None,
                "frame_count": 0,
                "fps": fps,
                "status": "cancelled",
            }
        size = (reader.metadata.width, reader.metadata.height)
        writer = cv2.VideoWriter(
            str(destination), cv2.VideoWriter_fourcc(*"MJPG"), fps, size
        )
        codec = "MJPG"
        actual_path = destination
        if not writer.isOpened():
            writer.release()
            actual_path = destination.with_name(destination.stem + "_xvid.avi")
            if actual_path.exists():
                raise FileExistsError(actual_path)
            writer = cv2.VideoWriter(
                str(actual_path), cv2.VideoWriter_fourcc(*"XVID"), fps, size
            )
            codec = "XVID"
        if not writer.isOpened():
            writer.release()
            raise ValueError("Neither MJPG nor XVID video writer is available.")
        previous = None
        written = 0
        status = "completed"
        try:
            for index in range(result.processed_frames):
                if index and cancelled and cancelled():
                    status = "cancelled"
                    break
                frame = reader.read_frame()
                if frame is None:
                    raise ValueError("Source ended before the analysis result.")
                measurement = result.measurements[index]
                canvas = frame
                if (
                    previous is not None
                    and measurement.status == "ok"
                    and result.measurements[index - 1].center is not None
                ):
                    prior = result.measurements[index - 1].center
                    roi = _roi_for_center(initial_roi, result.initial_position, prior)
                    previous_gray = to_grayscale(previous)
                    current_gray = to_grayscale(frame)
                    if result.algorithm == "lucas-kanade":
                        points = detect_features(
                            previous_gray, create_roi_mask(previous_gray, roi)
                        )
                        tracked = track_lucas_kanade(
                            previous_gray, current_gray, points
                        )
                        canvas = draw_lk_arrows(
                            frame, tracked.previous_points, tracked.current_points
                        )
                    else:
                        flow = calculate_farneback(previous_gray, current_gray)
                        canvas = draw_dense_vectors(frame, flow, roi)
                annotated = draw_analysis_frame(canvas, result, index, initial_roi)
                writer.write(annotated)
                previous = frame
                written += 1
                if progress:
                    progress(written, result.processed_frames)
        finally:
            writer.release()
    if written == 0:
        raise ValueError("No annotated video frames were written.")
    with VideoReader(actual_path) as check:
        decoded = 0
        while check.read_frame() is not None:
            decoded += 1
        if (
            decoded != written
            or (check.metadata.width, check.metadata.height) != size
            or check.metadata.fps is None
            or abs(check.metadata.fps - fps) > 0.1
        ):
            raise ValueError("Annotated video verification failed.")
    return {
        "path": str(actual_path),
        "codec": codec,
        "frame_count": written,
        "fps": fps,
        "status": status,
    }


def _json_safe(value: object) -> object:
    """Convert unavailable or nonfinite values to JSON null."""
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (float, np.floating)):
        return float(value) if math.isfinite(value) else None
    if isinstance(value, np.integer):
        return int(value)
    return value


def export_analysis(
    source: str | Path,
    initial_roi: ROI,
    results: Mapping[str, AnalysisResult],
    directory: Path,
    *,
    figures: bool = False,
    csv: bool = False,
    json_summary: bool = False,
    videos: bool = False,
    ground_truth: Sequence[GroundTruthRow] | None = None,
    evaluations: Mapping[str, object] | None = None,
    source_type: str = "video_without_ground_truth",
    progress: Callable[[int, int], None] | None = None,
    cancelled: Callable[[], bool] | None = None,
) -> list[str]:
    """Export selected results to a new dedicated directory."""
    directory.mkdir(parents=True, exist_ok=False)
    generated = []
    if csv:
        for name, result in results.items():
            filename = f"measurements_{name.replace('-', '_')}.csv"
            export_measurements_csv(directory / filename, result)
            generated.append(filename)
            if ground_truth is not None:
                filename = f"aligned_{name.replace('-', '_')}.csv"
                export_aligned_csv(directory / filename, ground_truth, result)
                generated.append(filename)
    if figures:
        figure_dir = directory / "figures"
        figure_dir.mkdir()
        plots = {
            "trajectory.png": plot_trajectory(results),
            "position.png": plot_positions(results),
            "speed.png": plot_speed(results),
            "direction.png": plot_direction(results),
            "cumulative_distance.png": plot_cumulative_distance(results),
        }
        if ground_truth is not None:
            plots.update(
                {
                    "trajectory_ground_truth.png": plot_trajectory(
                        results, ground_truth
                    ),
                    "speed_ground_truth.png": plot_speed(results, ground_truth),
                    "position_error.png": plot_position_error(results, ground_truth),
                    "endpoint_error.png": plot_endpoint_error(results, ground_truth),
                }
            )
        plot_items = list(plots.items())
        for index, (filename, figure) in enumerate(plot_items):
            if cancelled and cancelled():
                with MATPLOTLIB_LOCK:
                    for _pending_name, pending_figure in plot_items[index:]:
                        pending_figure.clear()
                return generated
            save_figure(figure, figure_dir / filename)
            generated.append(f"figures/{filename}")
    video_info = {}
    if videos:
        for name, result in results.items():
            filename = f"annotated_{name.replace('-', '_')}.avi"
            info = export_annotated_video(
                source,
                directory / filename,
                result,
                initial_roi,
                progress=progress,
                cancelled=cancelled,
            )
            video_info[name] = info
            if info["path"] is not None:
                generated.append(Path(info["path"]).name)
            if info["status"] == "cancelled":
                break
    if json_summary:
        summaries = {}
        for name, result in results.items():
            expected = (
                (len(ground_truth) - 1) if ground_truth else result.processed_frames - 1
            )
            summaries[name] = {
                "processed_frames": result.processed_frames,
                "expected_intervals": expected,
                "valid_intervals": result.valid_measurements,
                "failed_intervals": max(0, expected - result.valid_measurements),
                "tracking_coverage": (
                    result.valid_measurements / expected if expected else None
                ),
                "analysis_status": result.status,
                "average_speed": result.average_speed,
                "maximum_speed": result.maximum_speed,
                "traveled_distance": result.traveled_distance,
                "global_displacement": result.global_displacement,
                "initial_position": result.initial_position,
                "final_position": result.final_position,
                "video_export": video_info.get(name),
                "evaluation": (
                    asdict(evaluations[name])
                    if evaluations and name in evaluations
                    else None
                ),
            }
        first = next(iter(results.values()))
        summary = {
            "source_type": source_type,
            "source_video": str(source),
            "video_metadata": asdict(first.metadata),
            "initial_roi": asdict(initial_roi),
            "selected_algorithms": list(results),
            "algorithm_parameters": config.algorithm_parameters(),
            "algorithms": summaries,
            "generated_files": [*generated, "summary.json"],
        }
        write_json(directory / "summary.json", _json_safe(summary))
        generated.append("summary.json")
    return generated
