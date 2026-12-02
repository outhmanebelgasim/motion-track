"""Deterministic tests for video input and first-frame object selection."""

from pathlib import Path

import cv2
import numpy as np
import pytest

from core.video import (
    ROI,
    ROISelectionCancelled,
    VideoError,
    VideoReader,
    create_roi_mask,
    extract_roi,
    map_display_roi,
    resize_for_display,
    select_roi_opencv,
    to_grayscale,
    validate_frame,
    validate_roi,
)
from main import main


@pytest.fixture
def sample_video(tmp_path: Path) -> Path:
    path = tmp_path / "moving_object.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (64, 48))
    assert writer.isOpened(), "OpenCV MJPG encoder is required for this test."
    try:
        for index in range(3):
            frame = np.zeros((48, 64, 3), dtype=np.uint8)
            frame[12:22, 10 + index : 20 + index] = (20, 100, 200)
            writer.write(frame)
    finally:
        writer.release()
    return path


def test_invalid_video_path(tmp_path: Path) -> None:
    with pytest.raises(VideoError, match="does not exist"):
        VideoReader(tmp_path / "missing.avi")


def test_unreadable_video(tmp_path: Path) -> None:
    path = tmp_path / "invalid.avi"
    path.write_text("not a video")
    with pytest.raises(VideoError, match="Cannot open|Cannot decode"):
        VideoReader(path)


def test_missing_metadata_is_not_guessed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "metadata.avi"
    path.touch()

    class CaptureWithoutMetadata:
        def isOpened(self) -> bool:
            return True

        def read(self) -> tuple[bool, np.ndarray]:
            return True, np.zeros((8, 10, 3), dtype=np.uint8)

        def get(self, _property: int) -> float:
            return 0.0

        def release(self) -> None:
            pass

    monkeypatch.setattr(cv2, "VideoCapture", lambda _path: CaptureWithoutMetadata())
    with VideoReader(path) as reader:
        assert (reader.metadata.width, reader.metadata.height) == (10, 8)
        assert reader.metadata.fps is None
        assert reader.metadata.frame_count is None
        assert reader.metadata.duration_seconds is None


def test_video_metadata_and_consecutive_frames(sample_video: Path) -> None:
    with VideoReader(sample_video) as reader:
        metadata = reader.metadata
        assert metadata.filename == sample_video.name
        assert (metadata.width, metadata.height) == (64, 48)
        assert metadata.fps == pytest.approx(10.0)
        assert metadata.frame_count == 3
        assert metadata.duration_seconds == pytest.approx(0.3)

        first = reader.first_frame()
        first[:] = 255  # A caller cannot alter the cached frame.
        frames = [reader.read_frame() for _ in range(3)]
        assert all(frame is not None and frame.shape == (48, 64, 3) for frame in frames)
        assert np.any(frames[0] != 255)
        assert not np.array_equal(frames[0], frames[1])
        assert reader.read_frame() is None
        reader.reset()
        assert np.array_equal(reader.read_frame(), frames[0])


def test_resource_cleanup(sample_video: Path) -> None:
    with VideoReader(sample_video) as reader:
        assert reader.read_frame() is not None
    with pytest.raises(VideoError, match="closed"):
        reader.read_frame()
    reader.close()  # Repeated release is safe.


def test_frame_validation_and_grayscale() -> None:
    frame = np.zeros((5, 7, 3), dtype=np.uint8)
    frame[:, :, 2] = 255
    gray = to_grayscale(frame)
    assert gray.shape == (5, 7)
    assert gray.dtype == np.uint8
    assert gray[0, 0] == cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)[0, 0]
    assert np.array_equal(to_grayscale(gray), gray)
    with pytest.raises(ValueError):
        validate_frame(np.empty((0, 7, 3), dtype=np.uint8))
    with pytest.raises(ValueError):
        validate_frame(frame.astype(np.float32))


def test_roi_extraction_and_mask() -> None:
    frame = np.arange(8 * 10 * 3, dtype=np.uint8).reshape(8, 10, 3)
    roi = ROI(2, 3, 4, 2)
    crop = extract_roi(frame, roi)
    mask = create_roi_mask(frame, roi)
    assert np.array_equal(crop, frame[3:5, 2:6])
    crop[:] = 0
    assert not np.array_equal(crop, frame[3:5, 2:6])
    assert mask.shape == frame.shape[:2]
    assert mask.dtype == np.uint8
    assert np.count_nonzero(mask) == 8
    assert np.all(mask[3:5, 2:6] == 255)
    assert set(np.unique(mask)) == {0, 255}


@pytest.mark.parametrize(
    "roi",
    [
        ROI(-1, 0, 1, 1),
        ROI(0, -1, 1, 1),
        ROI(0, 0, 0, 1),
        ROI(0, 0, 1, 0),
        ROI(9, 0, 2, 1),
        ROI(0, 7, 1, 2),
    ],
)
def test_invalid_roi(roi: ROI) -> None:
    with pytest.raises(ValueError, match="nonempty"):
        validate_roi(roi, np.zeros((8, 10, 3), dtype=np.uint8))


def test_display_resize_and_coordinate_mapping() -> None:
    frame = np.zeros((60, 80, 3), dtype=np.uint8)
    displayed = resize_for_display(frame, 40, 30)
    assert displayed.shape == (30, 40, 3)
    assert frame.shape == (60, 80, 3)
    assert map_display_roi(ROI(5, 6, 10, 8), displayed, frame) == ROI(10, 12, 20, 16)
    assert resize_for_display(frame, 100, 100) is not frame


def test_selection_cancellation_without_window(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("core.video.graphical_preview_available", lambda: True)
    monkeypatch.setattr(cv2, "selectROI", lambda *_args: (0, 0, 0, 0))
    monkeypatch.setattr(cv2, "destroyWindow", lambda *_args: None)
    with pytest.raises(ROISelectionCancelled):
        select_roi_opencv(np.zeros((20, 20, 3), dtype=np.uint8))


def test_opencv_selection_maps_to_original_without_window(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("core.video.graphical_preview_available", lambda: True)
    monkeypatch.setattr("core.video.DISPLAY_MAX_WIDTH", 40)
    monkeypatch.setattr("core.video.DISPLAY_MAX_HEIGHT", 30)
    monkeypatch.setattr(cv2, "selectROI", lambda *_args: (5, 6, 10, 8))
    monkeypatch.setattr(cv2, "destroyWindow", lambda *_args: None)
    frame = np.zeros((60, 80, 3), dtype=np.uint8)
    assert select_roi_opencv(frame) == ROI(10, 12, 20, 16)


def test_headless_demonstration(
    sample_video: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert (
        main(
            [
                "--video",
                str(sample_video),
                "--roi",
                "10",
                "12",
                "10",
                "10",
                "--headless",
            ]
        )
        == 0
    )
    output = capsys.readouterr().out
    assert "10.0" in output
    assert "ROI : x=10" in output


def test_headless_requires_roi(sample_video: Path) -> None:
    with pytest.raises(SystemExit, match="2"):
        main(["--video", str(sample_video), "--headless"])
