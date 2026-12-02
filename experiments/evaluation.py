"""Aligned rigid-motion metrics and controlled experiment execution."""

import csv
import json
import math
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import cv2
import numpy as np

import config
from core.motion_analysis import AnalysisResult
from core.optical_flow import calculate_farneback, detect_features, track_lucas_kanade
from core.pipeline import analyze_video
from core.video import ROI, VideoReader, create_roi_mask, to_grayscale
from experiments.generator import (
    GeneratedVideo,
    GroundTruthRow,
    SyntheticConfig,
    generate_video,
)
from visualization.overlays import (
    dense_flow_hsv,
    draw_dense_vectors,
    draw_lk_arrows,
    draw_trajectory_overlay,
)

SCENARIO_IDS = {
    "reference": "E01_reference",
    "displacement": "E02_displacement",
    "illumination": "E03_illumination",
    "rigidity": "E04_rigidity",
    "stationary": "E05_stationary",
    "variable-speed": "E06_variable_speed",
}


@dataclass(frozen=True)
class EvaluationMetrics:
    expected_intervals: int
    valid_measurements: int
    failed_measurements: int
    tracking_success_rate: float
    valid_measurement_coverage: float
    speed_valid_measurements: int
    speed_coverage: float
    mean_position_error: float | None
    position_rmse: float | None
    mean_endpoint_error: float | None
    speed_mae: float | None
    final_position_error: float | None
    processing_time: float | None
    processing_fps: float | None
    analysis_status: str


def evaluate_result(
    ground_truth: list[GroundTruthRow],
    result: AnalysisResult,
    processing_time: float | None = None,
) -> EvaluationMetrics:
    """Compare same-index global translations and positions, excluding gaps."""
    if len(ground_truth) < 2:
        raise ValueError("At least two ground-truth frames are required.")
    truth = {row.frame_index: row for row in ground_truth}
    estimates = {row.frame_index: row for row in result.measurements}
    if len(truth) != len(ground_truth) or len(estimates) != len(result.measurements):
        raise ValueError("Duplicate frame indices are not allowed.")
    if set(truth) != set(range(len(ground_truth))):
        raise ValueError("Ground truth must cover consecutive frames from zero.")
    if processing_time is not None and (
        not math.isfinite(processing_time) or processing_time <= 0
    ):
        raise ValueError("Processing time must be finite and positive.")

    expected = len(ground_truth) - 1
    valid = [
        (truth[index], estimates[index])
        for index in range(1, len(ground_truth))
        if index in estimates
        and estimates[index].status == "ok"
        and estimates[index].center is not None
        and estimates[index].dx is not None
        and estimates[index].dy is not None
        and all(
            math.isfinite(value)
            for value in (
                *estimates[index].center,
                estimates[index].dx,
                estimates[index].dy,
            )
        )
    ]
    position_errors = [
        math.dist((gt.center_x, gt.center_y), estimated.center)
        for gt, estimated in valid
    ]
    endpoint_errors = [
        math.hypot(estimated.dx - gt.dx, estimated.dy - gt.dy)
        for gt, estimated in valid
    ]
    speed_errors = [
        abs(estimated.speed - gt.speed)
        for gt, estimated in valid
        if estimated.speed is not None
        and gt.speed is not None
        and math.isfinite(estimated.speed)
    ]
    final_estimate = estimates.get(expected)
    final_error = (
        math.dist(
            (ground_truth[-1].center_x, ground_truth[-1].center_y),
            final_estimate.center,
        )
        if final_estimate is not None
        and final_estimate.status == "ok"
        and final_estimate.center is not None
        and all(math.isfinite(value) for value in final_estimate.center)
        else None
    )
    count = len(valid)
    return EvaluationMetrics(
        expected_intervals=expected,
        valid_measurements=count,
        failed_measurements=expected - count,
        tracking_success_rate=count / expected,
        valid_measurement_coverage=len(position_errors) / expected,
        speed_valid_measurements=len(speed_errors),
        speed_coverage=len(speed_errors) / expected,
        mean_position_error=(sum(position_errors) / count if count else None),
        position_rmse=(
            math.sqrt(sum(error**2 for error in position_errors) / count)
            if count
            else None
        ),
        mean_endpoint_error=(sum(endpoint_errors) / count if count else None),
        speed_mae=(sum(speed_errors) / len(speed_errors) if speed_errors else None),
        final_position_error=final_error,
        processing_time=processing_time,
        processing_fps=(
            result.processed_frames / processing_time
            if processing_time and result.status == "completed" and count == expected
            else None
        ),
        analysis_status=result.status,
    )


def _variants(name: str, seed: int) -> list[tuple[str, SyntheticConfig]]:
    base = SyntheticConfig(seed=seed)
    if name == "reference":
        return [("reference", base)]
    if name == "displacement":
        common = replace(base, width=384, height=128, dx=2, dy=0)
        return [
            (f"d{distance:02}", replace(common, dx=distance))
            for distance in (2, 5, 10, 20, 40)
        ]
    if name == "illumination":
        return [
            ("constant", base),
            ("moderate", replace(base, brightness_offsets=(0, 20) * 4)),
            ("strong", replace(base, brightness_offsets=(0, 80) * 4)),
        ]
    if name == "rigidity":
        return [("rigid", base), ("deformable", replace(base, deformable=True))]
    if name == "stationary":
        return [("stationary", replace(base, dx=0, dy=0))]
    if name == "variable-speed":
        return [
            ("variable", replace(base, dx=1, dy=0, speed_factors=(1, 2, 3, 4, 3, 2, 1)))
        ]
    raise ValueError(f"Unknown experiment: {name}")


def _algorithm_parameters() -> dict[str, object]:
    names = (
        "FEATURE_MAX_CORNERS",
        "FEATURE_QUALITY_LEVEL",
        "FEATURE_MIN_DISTANCE",
        "FEATURE_BLOCK_SIZE",
        "LK_WINDOW_SIZE",
        "LK_MAX_LEVEL",
        "LK_CRITERIA",
        "LK_FORWARD_BACKWARD",
        "LK_FB_THRESHOLD",
        "MIN_VALID_VECTORS",
        "FB_PYR_SCALE",
        "FB_LEVELS",
        "FB_WINDOW_SIZE",
        "FB_ITERATIONS",
        "FB_POLY_N",
        "FB_POLY_SIGMA",
        "FB_FLAGS",
        "DENSE_ROI_INSET_FRACTION",
        "DENSE_MAX_MEAN_ABS_DIFFERENCE",
    )
    return {name: getattr(config, name) for name in names}


def _save_image(path: Path, image: np.ndarray) -> None:
    if path.exists():
        raise FileExistsError(path)
    if not cv2.imwrite(str(path), image):
        raise ValueError(f"Could not save image: {path}")


def _save_visualizations(
    generated: GeneratedVideo,
    results: dict[str, AnalysisResult],
    directory: Path,
    motion_fields: bool,
) -> None:
    figures = directory / "figures"
    figures.mkdir()
    for algorithm, result in results.items():
        _save_image(
            figures / f"trajectory_{algorithm}.png", draw_trajectory_overlay(result)
        )
    if not motion_fields:
        return
    with VideoReader(generated.path) as reader:
        first = reader.read_frame()
        second = reader.read_frame()
    previous, current = to_grayscale(first), to_grayscale(second)
    roi = generated.initial_roi
    points = detect_features(previous, create_roi_mask(first, roi))
    sparse = track_lucas_kanade(previous, current, points)
    flow = calculate_farneback(previous, current)
    _save_image(
        figures / "sparse_vectors.png",
        draw_lk_arrows(second, sparse.previous_points, sparse.current_points),
    )
    _save_image(figures / "dense_vectors.png", draw_dense_vectors(second, flow, roi))
    _save_image(
        figures / "dense_hsv.png",
        dense_flow_hsv(flow, magnitude_scale=config.HSV_MAGNITUDE_SCALE),
    )


def _save_speed_comparison(
    path: Path,
    ground_truth: list[GroundTruthRow],
    results: dict[str, AnalysisResult],
) -> None:
    by_algorithm = {
        name: {row.frame_index: row for row in result.measurements}
        for name, result in results.items()
    }
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            (
                "frame_index",
                "timestamp",
                "ground_truth_speed",
                "lucas_kanade_speed",
                "farneback_speed",
            )
        )
        for row in ground_truth:
            lk = by_algorithm["lucas-kanade"].get(row.frame_index)
            fb = by_algorithm["farneback"].get(row.frame_index)
            writer.writerow(
                (
                    row.frame_index,
                    row.timestamp,
                    row.speed if row.speed is not None else "NA",
                    lk.speed if lk and lk.speed is not None else "NA",
                    fb.speed if fb and fb.speed is not None else "NA",
                )
            )


def run_experiments(
    name: str, output_root: str | Path, seed: int = 17
) -> list[dict[str, object]]:
    """Run selected scenarios, saving videos, GT, metrics, and small figures."""
    selected = list(SCENARIO_IDS) if name == "all" else [name]
    if any(item not in SCENARIO_IDS for item in selected):
        raise ValueError(f"Unknown experiment: {name}")
    if type(seed) is not int or seed < 0:
        raise ValueError("Random seed must be a nonnegative integer.")
    root = Path(output_root)
    directories = [root / SCENARIO_IDS[item] for item in selected]
    if any(path.exists() for path in directories):
        raise FileExistsError("Experiment directory exists; choose a new output root.")
    if name == "all" and (root / "comparison_summary.csv").exists():
        raise FileExistsError("Comparison summary already exists.")
    root.mkdir(parents=True, exist_ok=True)
    all_rows = []
    for scenario in selected:
        scenario_dir = root / SCENARIO_IDS[scenario]
        scenario_dir.mkdir()
        with (scenario_dir / "algorithm_parameters.json").open(
            "w", encoding="utf-8"
        ) as stream:
            json.dump(_algorithm_parameters(), stream, indent=2)
        rows = []
        for variant, settings in _variants(scenario, seed):
            variant_dir = scenario_dir / variant
            generated = generate_video(settings, variant_dir)
            roi = generated.initial_roi
            if scenario == "rigidity":
                roi = ROI(
                    settings.initial_x - 3,
                    settings.initial_y,
                    settings.object_width + 6,
                    settings.object_height,
                )
            results = {}
            elapsed = {}
            for algorithm in ("lucas-kanade", "farneback"):
                start = time.perf_counter()
                result = analyze_video(generated.path, roi, algorithm)
                elapsed[algorithm] = time.perf_counter() - start
                results[algorithm] = result[algorithm]
            _save_visualizations(
                generated,
                results,
                variant_dir,
                motion_fields=scenario in ("reference", "rigidity"),
            )
            if scenario == "variable-speed":
                _save_speed_comparison(
                    variant_dir / "speed_comparison.csv",
                    generated.ground_truth,
                    results,
                )
            for algorithm, result in results.items():
                metrics = (
                    evaluate_result(generated.ground_truth, result, elapsed[algorithm])
                    if generated.ground_truth is not None
                    else None
                )
                row = {
                    "experiment_id": SCENARIO_IDS[scenario],
                    "variant": variant,
                    "algorithm": algorithm,
                    "parameters_json": json.dumps(asdict(settings), sort_keys=True),
                    "qualitative_only": generated.ground_truth is None,
                    **(
                        asdict(metrics)
                        if metrics is not None
                        else {
                            field: None
                            for field in EvaluationMetrics.__dataclass_fields__
                        }
                    ),
                }
                if metrics is None:
                    row["analysis_status"] = result.status
                rows.append(row)
        _write_summary(scenario_dir / "summary.csv", rows)
        if scenario == "rigidity":
            with (scenario_dir / "qualitative_notes.md").open(
                "w", encoding="utf-8"
            ) as stream:
                stream.write(
                    "# Observation qualitative\n\n"
                    "La déformation décale horizontalement les lignes de l'objet selon "
                    "une onde sinusoïdale. Les vues de vecteurs et HSV montrent "
                    "le champ local ; une translation globale unique ne représente "
                    "pas tous ces mouvements. Aucune erreur rigide n'est "
                    "calculée pour la variante déformable.\n"
                )
        all_rows.extend(rows)
    if name == "all":
        _write_summary(root / "comparison_summary.csv", all_rows)
    return all_rows


def _write_summary(path: Path, rows: list[dict[str, object]]) -> None:
    if path.exists():
        raise FileExistsError(path)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {key: "NA" if value is None else value for key, value in row.items()}
            )
