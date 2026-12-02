"""Optical-flow checks against known synthetic object translations."""

from pathlib import Path

import cv2
import numpy as np
import pytest

from core.optical_flow import (
    calculate_farneback,
    detect_features,
    estimate_translation,
    extract_flow_vectors,
    track_lucas_kanade,
)
from core.video import ROI, create_roi_mask
from main import main
from visualization.overlays import (
    dense_flow_hsv,
    draw_dense_vectors,
    draw_feature_points,
    draw_lk_arrows,
)


def synthetic_pair(dx: int, dy: int) -> tuple[np.ndarray, np.ndarray, ROI]:
    """Place one reproducible textured square over a uniform background."""
    rng = np.random.default_rng(17)
    texture = rng.integers(40, 220, size=(48, 48), dtype=np.uint8)
    previous = np.full((128, 128), 20, dtype=np.uint8)
    current = previous.copy()
    previous[40:88, 40:88] = texture
    current[40 + dy : 88 + dy, 40 + dx : 88 + dx] = texture
    return previous, current, ROI(42, 42, 44, 44)


def test_features_stay_inside_roi() -> None:
    previous, _, roi = synthetic_pair(2, 0)
    mask = create_roi_mask(previous, roi)
    points = detect_features(previous, mask)
    assert len(points) >= 10
    assert np.all(mask[points[:, 1].astype(int), points[:, 0].astype(int)] == 255)
    outside_mask = create_roi_mask(previous, ROI(1, 1, 20, 20))
    assert len(detect_features(previous, outside_mask)) == 0


def test_empty_or_textureless_roi_has_no_features() -> None:
    previous, _, roi = synthetic_pair(0, 0)
    assert detect_features(previous, np.zeros_like(previous)).shape == (0, 2)
    assert (
        detect_features(previous, create_roi_mask(previous, ROI(1, 1, 20, 20))).size
        == 0
    )
    assert (
        detect_features(np.full_like(previous, 50), create_roi_mask(previous, roi)).size
        == 0
    )


@pytest.mark.parametrize("dx,dy", [(3, 0), (0, -3), (2, 2), (0, 0)])
def test_lucas_kanade_translation(dx: int, dy: int) -> None:
    previous, current, roi = synthetic_pair(dx, dy)
    points = detect_features(previous, create_roi_mask(previous, roi))
    result = track_lucas_kanade(previous, current, points)
    translation = estimate_translation(result.vectors)
    assert result.status == "ok"
    assert result.valid_points >= 3
    assert translation.status == "ok"
    assert translation.dx == pytest.approx(dx, abs=0.4)
    assert translation.dy == pytest.approx(dy, abs=0.4)
    assert np.allclose(result.vectors, result.current_points - result.previous_points)


@pytest.mark.parametrize("dx,dy", [(3, 0), (0, -3), (2, 2), (0, 0)])
def test_farneback_translation(dx: int, dy: int) -> None:
    previous, current, roi = synthetic_pair(dx, dy)
    flow = calculate_farneback(previous, current)
    vectors = extract_flow_vectors(flow, roi)
    translation = estimate_translation(vectors)
    assert flow.shape == (128, 128, 2)
    assert flow.dtype == np.float32
    assert len(vectors) == roi.width * roi.height
    assert translation.status == "ok"
    assert translation.dx == pytest.approx(dx, abs=1.0)
    assert translation.dy == pytest.approx(dy, abs=1.0)


def test_lk_empty_points_and_failed_tracking(monkeypatch: pytest.MonkeyPatch) -> None:
    previous, current, _ = synthetic_pair(3, 0)
    empty = track_lucas_kanade(previous, current, np.empty((0, 2), np.float32))
    assert empty.status == "insufficient_points"
    assert empty.valid_points == 0

    def failed_track(*args: object, **kwargs: object) -> tuple[None, None, None]:
        return None, None, None

    monkeypatch.setattr(cv2, "calcOpticalFlowPyrLK", failed_track)
    failed = track_lucas_kanade(previous, current, np.array([[50, 50]], np.float32))
    assert failed.status == "insufficient_points"
    assert failed.vectors.shape == (0, 2)


def test_lk_rejects_invalid_and_outside_points(monkeypatch: pytest.MonkeyPatch) -> None:
    previous, current, _ = synthetic_pair(0, 0)

    def outside_track(
        _old: np.ndarray,
        _new: np.ndarray,
        points: np.ndarray,
        _next: object,
        **_kwargs: object,
    ) -> tuple[np.ndarray, np.ndarray, None]:
        moved = points.copy()
        moved[0, 0, 0] = 200
        return moved, np.ones((len(points), 1), np.uint8), None

    monkeypatch.setattr(cv2, "calcOpticalFlowPyrLK", outside_track)
    points = np.array([[50, 50], [np.nan, 20], [-1, 10]], np.float32)
    result = track_lucas_kanade(previous, current, points, forward_backward=False)
    assert result.input_points == 3
    assert result.valid_points == 0
    assert result.status == "insufficient_points"


def test_farneback_rejects_nonfinite_output(monkeypatch: pytest.MonkeyPatch) -> None:
    previous, current, _ = synthetic_pair(1, 0)
    invalid = np.full((128, 128, 2), np.nan, np.float32)
    monkeypatch.setattr(
        cv2, "calcOpticalFlowFarneback", lambda *_args, **_kwargs: invalid
    )
    with pytest.raises(ValueError, match="invalid displacement"):
        calculate_farneback(previous, current)


def test_forward_backward_filtering(monkeypatch: pytest.MonkeyPatch) -> None:
    previous, current, _ = synthetic_pair(2, 0)
    calls = 0

    def inconsistent_track(
        _old: np.ndarray,
        _new: np.ndarray,
        points: np.ndarray,
        _next: object,
        **_kwargs: object,
    ) -> tuple[np.ndarray, np.ndarray, None]:
        nonlocal calls
        calls += 1
        shift = 2 if calls == 1 else 8
        return (
            points + np.array([shift, 0], np.float32),
            np.ones((len(points), 1), np.uint8),
            None,
        )

    monkeypatch.setattr(cv2, "calcOpticalFlowPyrLK", inconsistent_track)
    points = np.array([[50, 50], [55, 55], [60, 60]], np.float32)
    result = track_lucas_kanade(previous, current, points, forward_backward=True)
    assert result.forward_valid_points == 3
    assert result.valid_points == 0
    assert result.status == "insufficient_points"


def test_dense_roi_excludes_background_and_nonfinite() -> None:
    flow = np.zeros((12, 14, 2), np.float32)
    flow[:] = (99, 99)
    roi = ROI(3, 4, 4, 3)
    flow[4:7, 3:7] = (2, -1)
    flow[4, 3] = (np.nan, 1)
    mask = create_roi_mask(np.zeros((12, 14), np.uint8), roi)
    assert len(extract_flow_vectors(flow, mask)) == 11
    assert np.all(extract_flow_vectors(flow, roi) == [2, -1])


def test_robust_median_and_insufficient_vectors() -> None:
    vectors = np.array([[2, -3], [2, -3], [2, -3], [100, 200], [np.nan, 0]])
    result = estimate_translation(vectors)
    assert (result.dx, result.dy) == (2, -3)
    assert result.valid_vectors == 4
    assert result.magnitude == pytest.approx(np.hypot(2, 3))
    failed = estimate_translation(np.array([[np.inf, 1], [2, 3]]))
    assert failed.status == "insufficient_vectors"
    assert failed.dx is None and failed.magnitude is None
    assert estimate_translation(np.empty((0, 2))).status == "insufficient_vectors"


def test_invalid_images_masks_and_points() -> None:
    previous, current, roi = synthetic_pair(2, 2)
    with pytest.raises(ValueError):
        calculate_farneback(previous, current[:100])
    with pytest.raises(ValueError):
        calculate_farneback(previous.astype(np.float32), current)
    with pytest.raises(ValueError):
        detect_features(previous, np.ones_like(previous))
    with pytest.raises(ValueError):
        track_lucas_kanade(previous, current, np.ones((3, 3)))
    with pytest.raises(ValueError):
        extract_flow_vectors(np.zeros((5, 5, 2), np.float32), roi)


def test_overlays_and_explicit_hsv_scale() -> None:
    previous, current, roi = synthetic_pair(2, 0)
    points = detect_features(previous, create_roi_mask(previous, roi))
    sparse = track_lucas_kanade(previous, current, points)
    flow = calculate_farneback(previous, current)
    assert draw_feature_points(previous, points).shape == (128, 128, 3)
    assert draw_lk_arrows(
        current, sparse.previous_points, sparse.current_points
    ).shape == (128, 128, 3)
    assert draw_dense_vectors(current, flow, roi).shape == (128, 128, 3)
    hsv = dense_flow_hsv(flow, magnitude_scale=5.0)
    assert hsv.shape == (128, 128, 3)
    assert np.any(hsv != 0)
    with pytest.raises(ValueError):
        dense_flow_hsv(flow, magnitude_scale=0)


def test_both_algorithms_headless_demo(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    previous, current, _ = synthetic_pair(2, 2)
    path = tmp_path / "pair.avi"
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (128, 128)
    )
    assert writer.isOpened()
    try:
        for gray in (previous, current):
            writer.write(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR))
    finally:
        writer.release()
    destination = tmp_path / "figures"
    assert (
        main(
            [
                "--video",
                str(path),
                "--roi",
                "42",
                "42",
                "44",
                "44",
                "--algorithm",
                "both",
                "--headless",
                "--output-dir",
                str(destination),
            ]
        )
        == 0
    )
    output = capsys.readouterr().out
    assert "Lucas–Kanade — statut : ok" in output
    assert "Farnebäck — statut : ok" in output
    assert {p.name for p in destination.iterdir()} == {
        "feature_points.png",
        "lucas_kanade.png",
        "farneback_vectors.png",
        "farneback_hsv.png",
    }
