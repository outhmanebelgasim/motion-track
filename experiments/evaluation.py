"""Aligned rigid-motion metrics and controlled experiment execution."""

import json
import math
import statistics
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import cv2
import numpy as np

import config
from core.motion_analysis import AnalysisResult
from core.optical_flow import calculate_farneback, detect_features, track_lucas_kanade
from core.pipeline import analyze_video
from core.results_io import write_csv, write_json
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


@dataclass(frozen=True)
class ErrorSample:
    frame_index: int
    timestamp: float
    position_error: float | None
    endpoint_error: float | None
    speed_error: float | None
    tracking_status: str


def aligned_error_series(
    ground_truth: list[GroundTruthRow], result: AnalysisResult
) -> list[ErrorSample]:
    """Keep one aligned sample per expected interval, including failures."""
    if len(ground_truth) < 2:
        raise ValueError("At least two ground-truth frames are required.")
    truth = {row.frame_index: row for row in ground_truth}
    estimates = {row.frame_index: row for row in result.measurements}
    if len(truth) != len(ground_truth) or len(estimates) != len(result.measurements):
        raise ValueError("Duplicate frame indices are not allowed.")
    if set(truth) != set(range(len(ground_truth))):
        raise ValueError("Ground truth must cover consecutive frames from zero.")
    samples = []
    for index in range(1, len(ground_truth)):
        gt = truth[index]
        estimated = estimates.get(index)
        valid = (
            estimated is not None
            and estimated.status == "ok"
            and estimated.center is not None
            and estimated.dx is not None
            and estimated.dy is not None
            and all(
                math.isfinite(value)
                for value in (*estimated.center, estimated.dx, estimated.dy)
            )
        )
        samples.append(
            ErrorSample(
                index,
                gt.timestamp,
                math.dist((gt.center_x, gt.center_y), estimated.center)
                if valid
                else None,
                math.hypot(estimated.dx - gt.dx, estimated.dy - gt.dy)
                if valid
                else None,
                abs(estimated.speed - gt.speed)
                if valid
                and estimated.speed is not None
                and gt.speed is not None
                and math.isfinite(estimated.speed)
                else None,
                estimated.status if estimated is not None else "missing",
            )
        )
    return samples


def evaluate_result(
    ground_truth: list[GroundTruthRow],
    result: AnalysisResult,
    processing_time: float | None = None,
) -> EvaluationMetrics:
    """Compare same-index global translations and positions, excluding gaps."""
    series = aligned_error_series(ground_truth, result)
    if processing_time is not None and (
        not math.isfinite(processing_time) or processing_time <= 0
    ):
        raise ValueError("Processing time must be finite and positive.")

    expected = len(series)
    position_errors = [s.position_error for s in series if s.position_error is not None]
    endpoint_errors = [s.endpoint_error for s in series if s.endpoint_error is not None]
    speed_errors = [s.speed_error for s in series if s.speed_error is not None]
    final_error = series[-1].position_error
    count = len(position_errors)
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
    fields = (
        "frame_index",
        "timestamp",
        "ground_truth_speed",
        "lucas_kanade_speed",
        "farneback_speed",
    )
    rows = []
    for row in ground_truth:
        lk = by_algorithm["lucas-kanade"].get(row.frame_index)
        fb = by_algorithm["farneback"].get(row.frame_index)
        rows.append(
            {
                "frame_index": row.frame_index,
                "timestamp": row.timestamp,
                "ground_truth_speed": row.speed,
                "lucas_kanade_speed": lk.speed if lk else None,
                "farneback_speed": fb.speed if fb else None,
            }
        )
    write_csv(path, fields, rows)


REPEATED_METRICS = (
    "mean_position_error",
    "position_rmse",
    "mean_endpoint_error",
    "speed_mae",
    "final_position_error",
    "processing_time",
)


def summarize_repeated_results(
    rows: Sequence[Mapping[str, object]],
) -> list[dict[str, object]]:
    """Aggregate seed runs per scenario/variant without converting gaps to zero."""
    if not rows:
        raise ValueError("At least one repeated experiment result is required.")

    grouped: dict[tuple[str, str, str], list[Mapping[str, object]]] = {}
    for row in rows:
        try:
            seed = row["seed"]
            experiment_id = row["experiment_id"]
            variant = row["variant"]
            algorithm = row["algorithm"]
            qualitative = row["qualitative_only"]
        except KeyError as exc:
            raise ValueError(f"Repeated result is missing {exc.args[0]}.") from exc
        if (
            type(seed) is not int
            or seed < 0
            or not isinstance(experiment_id, str)
            or not isinstance(variant, str)
            or not isinstance(algorithm, str)
            or type(qualitative) is not bool
        ):
            raise ValueError("Repeated result identity fields are invalid.")
        key = (experiment_id, variant, algorithm)
        group = grouped.setdefault(key, [])
        if any(existing["seed"] == seed for existing in group):
            raise ValueError(f"Duplicate seed {seed} for {experiment_id}/{variant}.")
        if group and group[0]["qualitative_only"] is not qualitative:
            raise ValueError("A condition cannot mix qualitative and rigid runs.")
        group.append(row)

    summary = []
    for (experiment_id, variant, algorithm), group in grouped.items():
        qualitative = bool(group[0]["qualitative_only"])
        item: dict[str, object] = {
            "experiment_id": experiment_id,
            "variant": variant,
            "algorithm": algorithm,
            "qualitative_only": qualitative,
            "seed_count": len(group),
            "seeds": ";".join(str(row["seed"]) for row in group),
            "analysis_statuses": ";".join(
                str(row.get("analysis_status") or "indisponible") for row in group
            ),
        }
        if qualitative:
            for field in (
                "expected_intervals_total",
                "valid_measurements_total",
                "failed_measurements_total",
                "valid_measurement_coverage",
                "speed_valid_measurements_total",
                "speed_coverage",
            ):
                item[field] = None
        else:
            expected = sum(int(row.get("expected_intervals") or 0) for row in group)
            valid = sum(int(row.get("valid_measurements") or 0) for row in group)
            failed = sum(int(row.get("failed_measurements") or 0) for row in group)
            speed_valid = sum(
                int(row.get("speed_valid_measurements") or 0) for row in group
            )
            item.update(
                {
                    "expected_intervals_total": expected,
                    "valid_measurements_total": valid,
                    "failed_measurements_total": failed,
                    "valid_measurement_coverage": (
                        valid / expected if expected else None
                    ),
                    "speed_valid_measurements_total": speed_valid,
                    "speed_coverage": speed_valid / expected if expected else None,
                }
            )
        for metric in REPEATED_METRICS:
            values = []
            for row in group:
                value = row.get(metric)
                if type(value) not in (int, float) or not math.isfinite(value):
                    continue
                values.append(float(value))
            item[f"{metric}_mean"] = (
                statistics.mean(values) if values else None
            )
            item[f"{metric}_sample_sd"] = (
                statistics.stdev(values) if len(values) > 1 else None
            )
            item[f"{metric}_valid_runs"] = len(values)
            if qualitative and metric != "processing_time":
                item[f"{metric}_mean"] = None
                item[f"{metric}_sample_sd"] = None
                item[f"{metric}_valid_runs"] = 0
        summary.append(item)
    return summary


def run_repeated_experiments(
    output_root: str | Path,
    seeds: Sequence[int],
    *,
    full_export: bool = False,
) -> list[dict[str, object]]:
    """Run every controlled scenario for each seed and write both CSV tables."""
    seed_list = list(seeds)
    if not seed_list or any(type(seed) is not int or seed < 0 for seed in seed_list):
        raise ValueError("At least one nonnegative integer seed is required.")
    if len(set(seed_list)) != len(seed_list):
        raise ValueError("Repeated experiment seeds must be unique.")

    root = Path(output_root)
    seed_roots = [root / f"seed-{seed}" for seed in seed_list]
    targets = (root / "replicated_results.csv", root / "replicated_summary.csv")
    figure_directory = root / "representative_figures"
    if any(path.exists() for path in seed_roots) or any(
        path.exists() for path in targets
    ) or figure_directory.exists():
        raise FileExistsError("Repeated experiment outputs already exist.")
    root.mkdir(parents=True, exist_ok=True)

    raw_rows: list[dict[str, object]] = []
    for seed, seed_root in zip(seed_list, seed_roots, strict=True):
        raw_rows.extend(
            {"seed": seed, **row}
            for row in run_experiments(
                "all",
                seed_root,
                seed,
                full_export=full_export,
                save_visualizations=full_export,
            )
        )
    summary_rows = summarize_repeated_results(raw_rows)
    write_csv(targets[0], list(raw_rows[0]), raw_rows)
    write_csv(targets[1], list(summary_rows[0]), summary_rows)
    from visualization.exports import save_figure
    from visualization.plots import (
        plot_repeated_displacement_error,
        plot_repeated_illumination_coverage,
    )

    figure_directory.mkdir()
    for filename, figure in (
        ("E02_displacement_epe.png", plot_repeated_displacement_error(summary_rows)),
        (
            "E03_illumination_coverage.png",
            plot_repeated_illumination_coverage(summary_rows),
        ),
    ):
        save_figure(figure, figure_directory / filename)
    return summary_rows


def run_experiments(
    name: str,
    output_root: str | Path,
    seed: int = 17,
    *,
    full_export: bool = False,
    save_visualizations: bool = True,
    progress: Callable[[int, int], None] | None = None,
    cancelled: Callable[[], bool] | None = None,
) -> list[dict[str, object]]:
    """Run scenarios and save essential figures unless explicitly suppressed."""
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
    total_variants = sum(len(_variants(scenario, seed)) for scenario in selected)
    total_steps = 3 * total_variants + len(selected)
    completed_steps = 0
    for scenario in selected:
        if cancelled and cancelled():
            return all_rows
        scenario_dir = root / SCENARIO_IDS[scenario]
        scenario_dir.mkdir()
        write_json(
            scenario_dir / "algorithm_parameters.json", config.algorithm_parameters()
        )
        rows = []
        last_generated = None
        last_results = None

        def keep_partial_results() -> list[dict[str, object]]:
            if rows:
                _write_summary(scenario_dir / "summary.csv", rows)
                all_rows.extend(rows)
            return all_rows

        for variant, settings in _variants(scenario, seed):
            if cancelled and cancelled():
                return keep_partial_results()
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
                result = analyze_video(
                    generated.path, roi, algorithm, cancelled=cancelled
                )
                if cancelled and cancelled():
                    return keep_partial_results()
                elapsed[algorithm] = time.perf_counter() - start
                results[algorithm] = result[algorithm]
                completed_steps += 1
                if progress:
                    progress(completed_steps, total_steps)
            last_generated, last_results = generated, results
            if save_visualizations:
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
            evaluations = {}
            for algorithm, result in results.items():
                metrics = (
                    evaluate_result(generated.ground_truth, result, elapsed[algorithm])
                    if generated.ground_truth is not None
                    else None
                )
                if metrics is not None:
                    evaluations[algorithm] = metrics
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
                    # Runtime is observable without rigid ground truth; keep all
                    # accuracy and coverage measurements unavailable for deformation.
                    row["processing_time"] = elapsed[algorithm]
                    row["analysis_status"] = result.status
                rows.append(row)
            if full_export:
                from visualization.exports import export_analysis

                export_analysis(
                    generated.path,
                    roi,
                    results,
                    variant_dir / "analysis_export",
                    figures=True,
                    csv=True,
                    json_summary=True,
                    videos=True,
                    ground_truth=generated.ground_truth,
                    evaluations=evaluations,
                    source_type="synthetic",
                    cancelled=cancelled,
                )
                if cancelled and cancelled():
                    return keep_partial_results()
            completed_steps += 1
            if progress:
                progress(completed_steps, total_steps)
        _write_summary(scenario_dir / "summary.csv", rows)
        if cancelled and cancelled():
            all_rows.extend(rows)
            return all_rows
        if full_export:
            from visualization.exports import save_figure
            from visualization.plots import (
                MATPLOTLIB_LOCK,
                plot_displacement_error,
                plot_illumination_performance,
                plot_processing_time,
                plot_rigidity_fields,
                plot_speed,
                plot_tracking_success,
                plot_trajectory,
            )

            comparison = scenario_dir / "comparison_figures"
            comparison.mkdir()
            plots = {"processing_time.png": plot_processing_time(rows)}
            if scenario == "displacement":
                plots["displacement_error.png"] = plot_displacement_error(rows)
                plots["tracking_success.png"] = plot_tracking_success(rows)
            elif scenario == "illumination":
                plots["illumination_tracking.png"] = plot_illumination_performance(rows)
            elif scenario == "rigidity":
                rigid = scenario_dir / "rigid" / "figures" / "dense_hsv.png"
                deformable = scenario_dir / "deformable" / "figures" / "dense_hsv.png"
                plots["rigidity_fields.png"] = plot_rigidity_fields(
                    str(rigid), str(deformable)
                )
                rigid_vectors = scenario_dir / "rigid" / "figures" / "dense_vectors.png"
                deformable_vectors = (
                    scenario_dir / "deformable" / "figures" / "dense_vectors.png"
                )
                plots["rigidity_vectors.png"] = plot_rigidity_fields(
                    str(rigid_vectors),
                    str(deformable_vectors),
                    "Vecteurs de mouvement — comparaison qualitative",
                )
            else:
                plots["trajectory.png"] = plot_trajectory(
                    last_results, last_generated.ground_truth
                )
                plots["speed.png"] = plot_speed(
                    last_results, last_generated.ground_truth
                )
            for filename, figure in plots.items():
                if cancelled and cancelled():
                    with MATPLOTLIB_LOCK:
                        for pending in plots.values():
                            pending.clear()
                    all_rows.extend(rows)
                    return all_rows
                save_figure(figure, comparison / filename)
        completed_steps += 1
        if progress:
            progress(completed_steps, total_steps)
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
    write_csv(path, list(rows[0]), rows)
