"""Headless Matplotlib figures for motion analysis and controlled experiments."""

from collections.abc import Callable, Mapping, Sequence
from functools import wraps
from threading import RLock
from typing import ParamSpec, TypeVar

import matplotlib.image as mpimg
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from core.motion_analysis import AnalysisResult
from experiments.evaluation import aligned_error_series
from experiments.generator import GroundTruthRow

COLORS = {"lucas-kanade": "#2474b5", "farneback": "#e68a2e"}
LABELS = {"lucas-kanade": "Lucas–Kanade", "farneback": "Farnebäck"}
TRUTH_COLOR = "#222222"
FAIL_COLOR = "#bf3c3c"
MATPLOTLIB_LOCK = RLock()
_P = ParamSpec("_P")
_R = TypeVar("_R")


def _matplotlib_locked(
    function: Callable[_P, _R],
) -> Callable[_P, _R]:
    """Serialize figure creation with GUI drawing and background PNG export."""

    @wraps(function)
    def wrapper(*args: _P.args, **kwargs: _P.kwargs) -> _R:
        with MATPLOTLIB_LOCK:
            return function(*args, **kwargs)

    return wrapper


def _figure(
    title: str, *, size: tuple[float, float] = (7.2, 4.5)
) -> tuple[Figure, object]:
    figure = Figure(figsize=size, dpi=120, layout="constrained")
    FigureCanvasAgg(figure)
    axis = figure.add_subplot(111)
    axis.set_title(title, fontsize=12, fontfamily="DejaVu Sans")
    axis.grid(color="#d9dfe5", alpha=0.65, linewidth=0.7)
    return figure, axis


def _time_axis(result: AnalysisResult) -> tuple[list[float], str]:
    rows = result.measurements
    if all(row.timestamp is not None for row in rows):
        return [row.timestamp for row in rows], "Temps (s)"
    return [row.frame_index for row in rows], "Indice d'image"


def _values(result: AnalysisResult, field: str) -> list[float]:
    return [
        getattr(row, field)
        if row.status in ("initial", "ok") and getattr(row, field) is not None
        else np.nan
        for row in result.measurements
    ]


def _label(axis: object, xlabel: str, ylabel: str) -> None:
    axis.set_xlabel(xlabel)
    axis.set_ylabel(ylabel)
    handles, _ = axis.get_legend_handles_labels()
    if handles:
        axis.legend(frameon=False, fontsize=9)


def _result_label(name: str, result: AnalysisResult) -> str:
    intervals = result.processed_frames - 1
    if intervals <= 0:
        return LABELS[name]
    coverage = 100 * result.valid_measurements / intervals
    return f"{LABELS[name]} ({coverage:.0f} % valides)"


@_matplotlib_locked
def plot_trajectory(
    results: Mapping[str, AnalysisResult],
    ground_truth: Sequence[GroundTruthRow] | None = None,
) -> Figure:
    """Draw trajectories in original image coordinates, with gaps left open."""
    figure, axis = _figure("Trajectoire de l'objet", size=(6.5, 5.5))
    if ground_truth is not None:
        axis.plot(
            [row.center_x for row in ground_truth],
            [row.center_y for row in ground_truth],
            "--",
            color=TRUTH_COLOR,
            label="Vérité terrain",
            linewidth=2,
        )
    for name, result in results.items():
        x = [
            position[0] if position is not None else np.nan
            for position in result.trajectory
        ]
        y = [
            position[1] if position is not None else np.nan
            for position in result.trajectory
        ]
        axis.plot(
            x,
            y,
            marker="o",
            markersize=3,
            color=COLORS[name],
            label=_result_label(name, result),
        )
    axis.invert_yaxis()
    axis.set_aspect("equal", adjustable="datalim")
    _label(
        axis, "Position horizontale x (px)", "Position verticale y (px, vers le bas)"
    )
    return figure


@_matplotlib_locked
def plot_positions(results: Mapping[str, AnalysisResult]) -> Figure:
    """Show horizontal and vertical center coordinates versus source time."""
    figure, axis = _figure("Position du centre de l'objet")
    for name, result in results.items():
        x, xlabel = _time_axis(result)
        center_x = [
            m.center[0] if m.center is not None else np.nan for m in result.measurements
        ]
        center_y = [
            m.center[1] if m.center is not None else np.nan for m in result.measurements
        ]
        axis.plot(x, center_x, color=COLORS[name], label=f"{LABELS[name]} — x")
        axis.plot(x, center_y, "--", color=COLORS[name], label=f"{LABELS[name]} — y")
    _label(axis, xlabel if results else "Temps (s)", "Position (px)")
    return figure


@_matplotlib_locked
def plot_speed(
    results: Mapping[str, AnalysisResult],
    ground_truth: Sequence[GroundTruthRow] | None = None,
) -> Figure:
    """Plot instantaneous speed, optionally against ground truth."""
    figure, axis = _figure("Vitesse instantanée")
    if ground_truth is not None:
        axis.plot(
            [row.timestamp for row in ground_truth],
            [row.speed if row.speed is not None else np.nan for row in ground_truth],
            "--",
            color=TRUTH_COLOR,
            linewidth=2,
            label="Vérité terrain",
        )
    for name, result in results.items():
        x, xlabel = _time_axis(result)
        axis.plot(
            x,
            _values(result, "speed"),
            color=COLORS[name],
            label=_result_label(name, result),
        )
    _label(axis, xlabel if results else "Temps (s)", "Vitesse (px/s)")
    return figure


@_matplotlib_locked
def plot_direction(results: Mapping[str, AnalysisResult]) -> Figure:
    """Scatter directions so 359° and 0° are never joined by a line."""
    figure, axis = _figure("Direction du mouvement")
    for name, result in results.items():
        x, xlabel = _time_axis(result)
        valid = [
            (time, m.direction)
            for time, m in zip(x, result.measurements)
            if m.status == "ok" and m.direction is not None
        ]
        if valid:
            axis.scatter(*zip(*valid), color=COLORS[name], s=22, label=LABELS[name])
    axis.set_ylim(-5, 365)
    axis.set_yticks((0, 90, 180, 270, 360))
    _label(axis, xlabel if results else "Temps (s)", "Angle (° ; 0 droite, 90 haut)")
    return figure


@_matplotlib_locked
def plot_cumulative_distance(results: Mapping[str, AnalysisResult]) -> Figure:
    figure, axis = _figure("Distance parcourue cumulée")
    for name, result in results.items():
        x, xlabel = _time_axis(result)
        axis.plot(
            x,
            _values(result, "cumulative_distance"),
            color=COLORS[name],
            label=_result_label(name, result),
        )
    _label(axis, xlabel if results else "Temps (s)", "Distance parcourue (px)")
    return figure


@_matplotlib_locked
def plot_position_error(
    results: Mapping[str, AnalysisResult], ground_truth: Sequence[GroundTruthRow]
) -> Figure:
    return _plot_aligned_error(
        results, ground_truth, "position_error", "Erreur de position (px)"
    )


@_matplotlib_locked
def plot_endpoint_error(
    results: Mapping[str, AnalysisResult], ground_truth: Sequence[GroundTruthRow]
) -> Figure:
    return _plot_aligned_error(
        results, ground_truth, "endpoint_error", "EPE globale (px)"
    )


def _plot_aligned_error(
    results: Mapping[str, AnalysisResult],
    ground_truth: Sequence[GroundTruthRow],
    field: str,
    ylabel: str,
) -> Figure:
    figure, axis = _figure(ylabel)
    for name, result in results.items():
        samples = aligned_error_series(list(ground_truth), result)
        axis.plot(
            [sample.timestamp for sample in samples],
            [
                getattr(sample, field) if getattr(sample, field) is not None else np.nan
                for sample in samples
            ],
            marker="o",
            markersize=3,
            color=COLORS[name],
            label=_result_label(name, result),
        )
        for sample in samples:
            if getattr(sample, field) is None:
                axis.axvline(sample.timestamp, color=FAIL_COLOR, alpha=0.18)
    _label(axis, "Temps (s)", ylabel)
    return figure


def _metric(row: Mapping[str, object], key: str) -> float | None:
    value = row.get(key)
    return None if value in (None, "NA", "") else float(value)


def _group_rows(
    rows: Sequence[Mapping[str, object]],
) -> dict[str, dict[str, Mapping[str, object]]]:
    grouped: dict[str, dict[str, Mapping[str, object]]] = {}
    for row in rows:
        grouped.setdefault(str(row["variant"]), {})[str(row["algorithm"])] = row
    return grouped


def _condition_label(variant: str) -> str:
    labels = {
        "constant": "constant",
        "moderate": "modéré",
        "strong": "fort",
        "stationary": "immobile",
        "variable": "vitesse variable",
        "reference": "référence",
        "rigid": "rigide",
        "deformable": "déformable",
    }
    if variant.startswith("d") and variant[1:].isdigit():
        return f"{int(variant[1:])} px"
    return labels.get(variant, variant)


@_matplotlib_locked
def plot_tracking_success(rows: Sequence[Mapping[str, object]]) -> Figure:
    """Compare valid-interval fractions, keeping unavailable rates absent."""
    figure, axis = _figure("Taux de suivi et couverture valide")
    grouped = _group_rows(rows)
    for offset, name in ((-0.18, "lucas-kanade"), (0.18, "farneback")):
        heights = [
            100 * rate
            if (
                rate := _metric(grouped[variant].get(name, {}), "tracking_success_rate")
            )
            is not None
            else np.nan
            for variant in grouped
        ]
        axis.bar(
            np.arange(len(grouped)) + offset,
            heights,
            0.34,
            color=COLORS[name],
            label=LABELS[name],
        )
    axis.set_xticks(
        np.arange(len(grouped)), [_condition_label(variant) for variant in grouped]
    )
    axis.set_ylim(0, 110)
    _label(axis, "Condition", "Intervalles valides (%)")
    return figure


@_matplotlib_locked
def plot_endpoint_error_comparison(
    rows: Sequence[Mapping[str, object]],
) -> Figure:
    """Compare mean global endpoint error, leaving qualitative values absent."""
    figure, axis = _figure("Erreur d'extrémité par variante")
    grouped = _group_rows(rows)
    variants = list(grouped)
    for name in COLORS:
        values = [
            _metric(grouped[variant].get(name, {}), "mean_endpoint_error")
            for variant in variants
        ]
        axis.plot(
            np.arange(len(variants)),
            [value if value is not None else np.nan for value in values],
            marker="o",
            color=COLORS[name],
            label=LABELS[name],
        )
    axis.set_xticks(
        np.arange(len(variants)), [_condition_label(variant) for variant in variants]
    )
    _label(axis, "Variante", "EPE globale moyenne (px)")
    return figure


@_matplotlib_locked
def plot_displacement_error(rows: Sequence[Mapping[str, object]]) -> Figure:
    """Plot EPE versus nominal displacement; missing errors stay absent."""
    figure, axis = _figure("Déplacement et erreur d'estimation")
    grouped = _group_rows(rows)
    magnitudes = [int(variant.removeprefix("d")) for variant in grouped]
    for name in COLORS:
        values = [
            _metric(grouped[variant].get(name, {}), "mean_endpoint_error")
            for variant in grouped
        ]
        axis.plot(
            magnitudes,
            [value if value is not None else np.nan for value in values],
            marker="o",
            color=COLORS[name],
            label=LABELS[name],
        )
    _label(axis, "Déplacement nominal (px/image)", "EPE globale moyenne (px)")
    return figure


@_matplotlib_locked
def plot_repeated_displacement_error(
    rows: Sequence[Mapping[str, object]],
) -> Figure:
    """Plot seed means and sample deviations for the E02 displacement sweep."""
    by_variant: dict[str, dict[str, Mapping[str, object]]] = {}
    for row in rows:
        if row.get("experiment_id") == "E02_displacement":
            by_variant.setdefault(str(row["variant"]), {})[
                str(row["algorithm"])
            ] = row
    variants = sorted(by_variant, key=lambda value: int(value.removeprefix("d")))
    if not variants:
        raise ValueError("Repeated results do not contain E02 displacement data.")
    figure, axis = _figure("E02 — EPE selon le déplacement (graines répétées)")
    magnitudes = np.asarray([int(value.removeprefix("d")) for value in variants])
    failures = [
        index
        for index, variant in enumerate(variants)
        if any(
            _metric(condition, "valid_measurement_coverage") == 0
            for condition in by_variant[variant].values()
        )
    ]
    for name in COLORS:
        means = []
        error_positions = []
        error_means = []
        error_deviations = []
        for index, variant in enumerate(variants):
            row = by_variant[variant].get(name, {})
            mean = _metric(row, "mean_endpoint_error_mean")
            deviation = _metric(row, "mean_endpoint_error_sample_sd")
            means.append(mean if mean is not None else np.nan)
            if mean is not None and deviation is not None:
                error_positions.append(magnitudes[index])
                error_means.append(mean)
                error_deviations.append(deviation)
        axis.plot(
            magnitudes,
            means,
            marker="o",
            color=COLORS[name],
            label=LABELS[name],
        )
        if error_positions:
            axis.errorbar(
                error_positions,
                error_means,
                yerr=error_deviations,
                fmt="none",
                capsize=3,
                color=COLORS[name],
            )
    maximum = max(
        (
            value
            for line in axis.lines
            for value in line.get_ydata()
            if np.isfinite(value)
        ),
        default=0.0,
    )
    for index in failures:
        axis.text(
            magnitudes[index],
            max(maximum * 0.88, 0.0005),
            "Échec",
            color=FAIL_COLOR,
            ha="center",
        )
    axis.set_xticks(magnitudes)
    _label(axis, "Déplacement nominal (px/image)", "EPE globale moyenne (px)")
    return figure


@_matplotlib_locked
def plot_repeated_illumination_coverage(
    rows: Sequence[Mapping[str, object]],
) -> Figure:
    """Plot pooled valid-interval coverage for repeated E03 runs."""
    variants = ("constant", "moderate", "strong")
    grouped: dict[str, dict[str, Mapping[str, object]]] = {}
    for row in rows:
        if row.get("experiment_id") == "E03_illumination":
            grouped.setdefault(str(row["variant"]), {})[
                str(row["algorithm"])
            ] = row
    if not grouped:
        raise ValueError("Repeated results do not contain E03 illumination data.")
    figure, axis = _figure("E03 — Couverture sous variation lumineuse")
    positions = np.arange(len(variants))
    for offset, name in ((-0.18, "lucas-kanade"), (0.18, "farneback")):
        values = []
        for variant in variants:
            row = grouped.get(variant, {}).get(name, {})
            coverage = _metric(row, "valid_measurement_coverage")
            values.append(100 * coverage if coverage is not None else np.nan)
        axis.bar(
            positions + offset,
            values,
            0.34,
            color=COLORS[name],
            label=LABELS[name],
        )
    if all(
        _metric(grouped.get(variant, {}).get(name, {}), "valid_measurement_coverage")
        == 0
        for name in COLORS
    ):
        axis.text(2, 3, "Aucune mesure valide", color=FAIL_COLOR, ha="center")
    axis.set_xticks(positions, ("Constante", "Modérée", "Forte"))
    axis.set_ylim(0, 110)
    _label(axis, "Variation d'illumination", "Intervalles suivis valides (%)")
    return figure


@_matplotlib_locked
def plot_illumination_performance(rows: Sequence[Mapping[str, object]]) -> Figure:
    """Show tracking coverage under each brightness condition."""
    figure = plot_tracking_success(rows)
    axis = figure.axes[0]
    axis.set_title("Éclairage et réussite du suivi")
    grouped = _group_rows(rows)
    for index, variant in enumerate(grouped):
        if any(
            _metric(row, "tracking_success_rate") == 0
            for row in grouped[variant].values()
        ):
            axis.text(index, 5, "Échec", ha="center", color=FAIL_COLOR, fontsize=9)
    return figure


@_matplotlib_locked
def plot_processing_time(rows: Sequence[Mapping[str, object]]) -> Figure:
    figure, axis = _figure("Temps de traitement par méthode")
    grouped = _group_rows(rows)
    for offset, name in ((-0.18, "lucas-kanade"), (0.18, "farneback")):
        values = [
            _metric(grouped[variant].get(name, {}), "processing_time")
            for variant in grouped
        ]
        axis.bar(
            np.arange(len(grouped)) + offset,
            [value if value is not None else np.nan for value in values],
            0.34,
            color=COLORS[name],
            label=LABELS[name],
        )
    axis.set_xticks(
        np.arange(len(grouped)), [_condition_label(variant) for variant in grouped]
    )
    _label(axis, "Condition", "Temps incluant décodage (s)")
    return figure


@_matplotlib_locked
def plot_rigidity_fields(
    rigid_path: str,
    deformable_path: str,
    title: str = "Champs de mouvement HSV — comparaison qualitative",
) -> Figure:
    """Show two motion-field images without deformation accuracy scores."""
    figure = Figure(figsize=(8, 4), dpi=120, layout="constrained")
    FigureCanvasAgg(figure)
    for index, (path, panel_title) in enumerate(
        ((rigid_path, "Objet rigide"), (deformable_path, "Objet déformable")), start=1
    ):
        axis = figure.add_subplot(1, 2, index)
        axis.imshow(mpimg.imread(path))
        axis.set_title(panel_title)
        axis.set_axis_off()
    figure.suptitle(title)
    return figure
