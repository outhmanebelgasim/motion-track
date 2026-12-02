"""Small BGR overlays for optical-flow inspection."""

import cv2
import numpy as np

import config
from core.motion_analysis import AnalysisResult
from core.optical_flow import extract_flow_vectors
from core.video import ROI, create_roi_mask, validate_frame


def _color_copy(frame: np.ndarray) -> np.ndarray:
    validate_frame(frame)
    return cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR) if frame.ndim == 2 else frame.copy()


def draw_feature_points(frame: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Mark valid Shi–Tomasi points on a copy of a frame."""
    canvas = _color_copy(frame)
    for x, y in points:
        if np.isfinite((x, y)).all():
            cv2.circle(canvas, (round(float(x)), round(float(y))), 2, (0, 255, 255), -1)
    return canvas


def draw_lk_arrows(
    frame: np.ndarray,
    previous_points: np.ndarray,
    current_points: np.ndarray,
    arrow_scale: float = config.ARROW_SCALE,
) -> np.ndarray:
    """Draw sparse displacement arrows from previous to current positions."""
    if previous_points.shape != current_points.shape or arrow_scale <= 0:
        raise ValueError("Matched points and positive arrow scale are required.")
    canvas = _color_copy(frame)
    for start, end in zip(previous_points, current_points):
        if np.isfinite(start).all() and np.isfinite(end).all():
            tip = start + (end - start) * arrow_scale
            cv2.arrowedLine(
                canvas,
                tuple(np.rint(start).astype(int)),
                tuple(np.rint(tip).astype(int)),
                (0, 255, 0),
                1,
                tipLength=0.3,
            )
    return canvas


def draw_dense_vectors(
    frame: np.ndarray,
    flow: np.ndarray,
    region: ROI | np.ndarray,
    step: int = config.VECTOR_SAMPLE_STEP,
    arrow_scale: float = config.ARROW_SCALE,
) -> np.ndarray:
    """Sample full-frame flow only where the object mask is active."""
    canvas = _color_copy(frame)
    if flow.shape[:2] != canvas.shape[:2] or step < 1 or arrow_scale <= 0:
        raise ValueError(
            "Flow, frame, sampling step, and arrow scale are incompatible."
        )
    extract_flow_vectors(flow, region)
    if isinstance(region, ROI):
        mask = create_roi_mask(frame, region)
    else:
        mask = region
    for y in range(0, flow.shape[0], step):
        for x in range(0, flow.shape[1], step):
            if mask[y, x] and np.isfinite(flow[y, x]).all():
                end = np.rint(np.array((x, y)) + arrow_scale * flow[y, x]).astype(int)
                cv2.arrowedLine(
                    canvas, (x, y), tuple(end), (255, 0, 0), 1, tipLength=0.3
                )
    return canvas


def dense_flow_hsv(flow: np.ndarray, magnitude_scale: float) -> np.ndarray:
    """Map angle to hue and magnitude/scale to brightness; return BGR image."""
    if not isinstance(flow, np.ndarray) or flow.ndim != 3 or flow.shape[2] != 2:
        raise ValueError("Dense flow must have shape (height, width, 2).")
    if flow.dtype not in (np.float32, np.float64) or 0 in flow.shape[:2]:
        raise ValueError("Dense flow must be nonempty float32 or float64 data.")
    if (
        not np.isfinite(flow).all()
        or magnitude_scale <= 0
        or not np.isfinite(magnitude_scale)
    ):
        raise ValueError(
            "Finite flow and positive finite magnitude scale are required."
        )
    magnitude, angle = cv2.cartToPolar(flow[..., 0], flow[..., 1], angleInDegrees=True)
    hsv = np.empty((*flow.shape[:2], 3), dtype=np.uint8)
    hsv[..., 0] = np.mod(angle / 2, 180).astype(np.uint8)
    hsv[..., 1] = 255
    hsv[..., 2] = np.clip(magnitude * (255 / magnitude_scale), 0, 255).astype(np.uint8)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


def draw_trajectory_overlay(result: AnalysisResult) -> np.ndarray:
    """Annotate the final frame without joining unavailable trajectory positions."""
    canvas = _color_copy(result.last_frame)
    previous = None
    for position in result.trajectory:
        if position is None:
            previous = None
            continue
        pixel = tuple(round(value) for value in position)
        if previous is not None:
            cv2.line(canvas, previous, pixel, (0, 255, 255), 2)
        previous = pixel
    if result.final_roi is not None and result.final_position is not None:
        roi = result.final_roi
        cv2.rectangle(
            canvas,
            (roi.x, roi.y),
            (roi.x + roi.width - 1, roi.y + roi.height - 1),
            (0, 255, 0),
            2,
        )
        cv2.circle(
            canvas,
            tuple(round(value) for value in result.final_position),
            4,
            (0, 0, 255),
            -1,
        )
    current = result.measurements[-1]
    speed = f"{current.speed:.2f} px/s" if current.speed is not None else "indisponible"
    direction = (
        f"{current.direction:.1f} deg"
        if current.direction is not None
        else "indisponible"
    )
    lines = (
        f"{result.algorithm} | image {result.processed_frames - 1}",
        f"Statut: {result.status}",
        f"Vitesse: {speed}",
        f"Direction: {direction}",
    )
    _draw_labels(canvas, lines)
    return canvas


def _draw_labels(canvas: np.ndarray, lines: tuple[str, ...]) -> None:
    """Keep status text inside the original video frame dimensions."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    widest = max(cv2.getTextSize(line, font, 0.35, 1)[0][0] for line in lines)
    scale = min(
        0.35,
        0.35 * (canvas.shape[1] - 8) / max(widest + 2, 1),
        0.35 * (canvas.shape[0] - 4) / (12 * len(lines)),
    )
    if scale <= 0:
        return
    line_step = 12 * scale / 0.35
    for row, label in enumerate(lines, start=1):
        cv2.putText(
            canvas,
            label,
            (4, round(row * line_step)),
            font,
            scale,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )


def draw_analysis_frame(
    frame: np.ndarray,
    result: AnalysisResult,
    frame_index: int,
    initial_roi: ROI,
) -> np.ndarray:
    """Annotate one original-size frame with valid state and trajectory only."""
    if frame_index < 0 or frame_index >= len(result.measurements):
        raise ValueError("Frame index is outside the analysis result.")
    canvas = _color_copy(frame)
    measurement = result.measurements[frame_index]
    previous = None
    for center in result.trajectory[: frame_index + 1]:
        if center is None:
            previous = None
            continue
        pixel = (round(center[0]), round(center[1]))
        if previous is not None:
            cv2.line(canvas, previous, pixel, (0, 255, 255), 2)
        previous = pixel
    if measurement.center is not None and measurement.status in ("initial", "ok"):
        initial_center = result.initial_position
        x = initial_roi.x + round(measurement.center[0] - initial_center[0])
        y = initial_roi.y + round(measurement.center[1] - initial_center[1])
        cv2.rectangle(
            canvas,
            (x, y),
            (x + initial_roi.width - 1, y + initial_roi.height - 1),
            (0, 255, 0),
            2,
        )
        cv2.circle(
            canvas,
            (round(measurement.center[0]), round(measurement.center[1])),
            4,
            (0, 0, 255),
            -1,
        )
    speed = (
        f"{measurement.speed:.2f} px/s"
        if measurement.speed is not None
        else "indisponible"
    )
    direction = (
        f"{measurement.direction:.1f} deg"
        if measurement.direction is not None
        else "indisponible"
    )
    _draw_labels(
        canvas,
        (
            f"{result.algorithm} | image {frame_index}",
            f"Statut: {measurement.status}",
            f"Vitesse: {speed}",
            f"Direction: {direction}",
        ),
    )
    return canvas
