"""Incremental two-algorithm tracking on deterministic synthetic videos."""

from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pytest

from core.optical_flow import SparseFlowResult
from core.pipeline import analyze_video
from core.video import ROI, VideoError, VideoReader
from main import main
from visualization.overlays import draw_trajectory_overlay


@pytest.fixture
def moving_video(tmp_path: Path) -> Path:
    path = tmp_path / "rigid.avi"
    rng = np.random.default_rng(17)
    texture = rng.integers(40, 220, (48, 48), dtype=np.uint8)
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"MJPG"), 30.0, (128, 128)
    )
    assert writer.isOpened()
    try:
        for index in range(8):
            gray = np.full((128, 128), 20, np.uint8)
            x, y = 40 + 3 * index, 40 + 2 * index
            gray[y : y + 48, x : x + 48] = texture
            writer.write(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR))
    finally:
        writer.release()
    return path


def test_complete_synthetic_video(moving_video: Path) -> None:
    results = analyze_video(moving_video, ROI(42, 42, 44, 44), "both")
    expected_final = (85, 78)
    expected_distance = 7 * np.hypot(3, 2)
    expected_speed = 30 * np.hypot(3, 2)
    for name in ("lucas-kanade", "farneback"):
        result = results[name]
        assert result.status == "completed"
        assert result.processed_frames == 8
        assert result.valid_measurements == 7
        assert result.tracking_failures == 0
        assert result.initial_position == (64, 64)
        assert result.final_position == pytest.approx(expected_final, abs=1.5)
        assert result.traveled_distance == pytest.approx(expected_distance, abs=1.5)
        assert result.average_speed == pytest.approx(expected_speed, abs=8)
        assert result.maximum_speed == pytest.approx(expected_speed, abs=8)
        assert result.global_displacement == pytest.approx(expected_distance, abs=1.5)
        assert all(measurement.algorithm == name for measurement in result.measurements)
        assert draw_trajectory_overlay(result).shape == (128, 128, 3)


def test_independent_states_when_lk_fails(
    moving_video: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    empty = np.empty((0, 2), np.float32)
    monkeypatch.setattr(
        "core.pipeline.track_lucas_kanade",
        lambda *_args: SparseFlowResult(
            empty, empty, empty, 0, 0, 0, "insufficient_points"
        ),
    )
    results = analyze_video(moving_video, ROI(42, 42, 44, 44), "both")
    sparse, dense = results["lucas-kanade"], results["farneback"]
    assert sparse.status == "tracking_lost"
    assert sparse.final_position is None
    assert sparse.tracking_failures == 1
    assert sparse.traveled_distance == 0
    assert sparse.trajectory[1:] == [None] * 7
    assert dense.status == "completed"
    assert dense.valid_measurements == 7
    assert dense.final_position == pytest.approx((85, 78), abs=1.5)


def test_initial_roi_and_feature_failures(
    moving_video: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(ValueError):
        analyze_video(moving_video, ROI(120, 120, 20, 20), "both")
    monkeypatch.setattr(
        "core.pipeline.detect_features",
        lambda *_args: np.empty((0, 2), np.float32),
    )
    result = analyze_video(moving_video, ROI(42, 42, 44, 44), "lucas-kanade")
    sparse = result["lucas-kanade"]
    assert sparse.status == "insufficient_features"
    assert sparse.tracking_failures == 1
    assert sparse.valid_measurements == 0
    assert sparse.final_position is None


def test_cancellation_releases_capture_and_keeps_partial_results(
    moving_video: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    closed = 0
    original_close = VideoReader.close

    def close_spy(reader: VideoReader) -> None:
        nonlocal closed
        closed += 1
        original_close(reader)

    monkeypatch.setattr(VideoReader, "close", close_spy)
    seen = []
    results = analyze_video(
        moving_video,
        ROI(42, 42, 44, 44),
        "both",
        progress=lambda count, total: seen.append((count, total)),
        cancelled=lambda: len(seen) >= 3,
    )
    assert closed == 1
    assert seen == [(1, 8), (2, 8), (3, 8)]
    assert all(result.status == "cancelled" for result in results.values())
    assert all(result.processed_frames == 3 for result in results.values())
    assert all(result.valid_measurements == 2 for result in results.values())


def test_invalid_fps_keeps_speed_unavailable(
    moving_video: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def reader_without_fps(path: str | Path) -> VideoReader:
        reader = VideoReader(path)
        reader.metadata = replace(reader.metadata, fps=None, duration_seconds=None)
        return reader

    monkeypatch.setattr("core.pipeline.VideoReader", reader_without_fps)
    result = analyze_video(moving_video, ROI(42, 42, 44, 44), "lucas-kanade")
    assert result["lucas-kanade"].status == "completed"
    assert result["lucas-kanade"].average_speed is None
    assert all(
        m.timestamp is None and m.speed is None
        for m in result["lucas-kanade"].measurements
    )


def test_decode_error_returns_partial_result_and_closes(
    moving_video: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    original_read = VideoReader.read_frame
    original_close = VideoReader.close
    reads = 0
    closed = 0

    def broken_read(reader: VideoReader) -> np.ndarray | None:
        nonlocal reads
        reads += 1
        if reads == 4:
            raise VideoError("Injected decode failure")
        return original_read(reader)

    def close_spy(reader: VideoReader) -> None:
        nonlocal closed
        closed += 1
        original_close(reader)

    monkeypatch.setattr(VideoReader, "read_frame", broken_read)
    monkeypatch.setattr(VideoReader, "close", close_spy)
    result = analyze_video(moving_video, ROI(42, 42, 44, 44), "farneback")["farneback"]
    assert result.status == "video_error"
    assert result.processed_frames == 3
    assert result.valid_measurements == 2
    assert closed == 1


def test_dense_does_not_claim_tracking_on_disappearance(tmp_path: Path) -> None:
    path = tmp_path / "disappears.avi"
    rng = np.random.default_rng(17)
    first = np.full((128, 128), 20, np.uint8)
    first[40:88, 40:88] = rng.integers(40, 220, (48, 48), dtype=np.uint8)
    blank = np.full((128, 128), 20, np.uint8)
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"MJPG"), 30.0, (128, 128)
    )
    assert writer.isOpened()
    try:
        for gray in (first, blank, blank):
            writer.write(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR))
    finally:
        writer.release()
    result = analyze_video(path, ROI(42, 42, 44, 44), "farneback")["farneback"]
    assert result.status == "tracking_lost"
    assert result.final_position is None
    assert result.traveled_distance == 0
    assert result.tracking_failures == 1


def test_object_leaves_frame(
    moving_video: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    previous_points = np.array([[50, 50], [55, 55], [60, 60]], np.float32)
    vectors = np.tile(np.array([100, 0], np.float32), (3, 1))
    monkeypatch.setattr(
        "core.pipeline.track_lucas_kanade",
        lambda *_args: SparseFlowResult(
            previous_points,
            previous_points + vectors,
            vectors,
            3,
            3,
            3,
            "ok",
        ),
    )
    result = analyze_video(moving_video, ROI(42, 42, 44, 44), "lucas-kanade")[
        "lucas-kanade"
    ]
    assert result.status == "object_out_of_frame"
    assert result.final_position is None
    assert result.traveled_distance == 0


def test_full_analysis_cli_saves_trajectory(
    moving_video: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    destination = tmp_path / "figures"
    assert (
        main(
            [
                "--video",
                str(moving_video),
                "--roi",
                "42",
                "42",
                "44",
                "44",
                "--algorithm",
                "both",
                "--full-analysis",
                "--headless",
                "--output-dir",
                str(destination),
            ]
        )
        == 0
    )
    output = capsys.readouterr().out
    assert "Mesures valides : 7" in output
    assert "Vitesse moyenne" in output
    assert {item.name for item in destination.iterdir()} == {
        "trajectory_lucas-kanade.png",
        "trajectory_farneback.png",
    }
    with pytest.raises(SystemExit):
        main(
            [
                "--video",
                str(moving_video),
                "--roi",
                "42",
                "42",
                "44",
                "44",
                "--algorithm",
                "both",
                "--full-analysis",
                "--headless",
                "--output-dir",
                str(destination),
            ]
        )
