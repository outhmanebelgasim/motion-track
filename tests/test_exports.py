"""Offline tests for reusable CSV, JSON, and annotated-video exports."""

import csv
import json
from dataclasses import replace
from pathlib import Path

import cv2
import pytest

from core.pipeline import analyze_video
from core.video import VideoReader
from experiments.evaluation import evaluate_result
from experiments.generator import SyntheticConfig, generate_video
from visualization.exports import (
    export_aligned_csv,
    export_analysis,
    export_annotated_video,
    export_measurements_csv,
)


def _analyzed(tmp_path: Path, mode: str = "both"):
    video = generate_video(SyntheticConfig(frame_count=4), tmp_path / "source")
    return video, analyze_video(video.path, video.initial_roi, mode)


def test_csv_na_and_ground_truth_alignment(tmp_path: Path) -> None:
    video, results = _analyzed(tmp_path, "lucas-kanade")
    result = results["lucas-kanade"]
    damaged = replace(
        result,
        measurements=[
            result.measurements[0],
            replace(
                result.measurements[1],
                center=None,
                dx=None,
                dy=None,
                magnitude=None,
                speed=None,
                direction=None,
                status="tracking_lost",
            ),
            *result.measurements[2:],
        ],
    )
    measurement_path = tmp_path / "measurements.csv"
    aligned_path = tmp_path / "aligned.csv"
    export_measurements_csv(measurement_path, damaged)
    export_aligned_csv(aligned_path, video.ground_truth, damaged)
    with measurement_path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 4
    assert rows[1]["center_x"] == rows[1]["instantaneous_speed"] == "NA"
    assert rows[1]["tracking_status"] == "tracking_lost"
    assert rows[1]["algorithm"] == "lucas-kanade"
    with aligned_path.open(newline="") as handle:
        aligned = list(csv.DictReader(handle))
    assert [int(row["frame_index"]) for row in aligned] == list(range(4))
    assert aligned[1]["estimated_dx"] == "NA"
    assert float(aligned[1]["ground_truth_dx"]) == 3
    assert float(aligned[0]["valid_measurement_coverage"]) == pytest.approx(2 / 3)
    with pytest.raises(FileExistsError):
        export_measurements_csv(measurement_path, damaged)


@pytest.mark.parametrize("mode,expected_videos", [("lucas-kanade", 1), ("both", 2)])
def test_export_all_video_metadata_json_and_collision(
    tmp_path: Path, mode: str, expected_videos: int
) -> None:
    video, results = _analyzed(tmp_path, mode)
    evaluations = {
        name: evaluate_result(video.ground_truth, result)
        for name, result in results.items()
    }
    destination = tmp_path / "analysis"
    files = export_analysis(
        video.path,
        video.initial_roi,
        results,
        destination,
        figures=True,
        csv=True,
        json_summary=True,
        videos=True,
        ground_truth=video.ground_truth,
        evaluations=evaluations,
        source_type="synthetic",
    )
    assert "summary.json" in files
    assert (
        len([name for name in files if name.startswith("annotated_")])
        == expected_videos
    )
    assert (
        len([name for name in files if name.startswith("measurements_")])
        == expected_videos
    )
    assert (
        destination / "figures" / "trajectory_ground_truth.png"
    ).stat().st_size > 1000
    summary = json.loads((destination / "summary.json").read_text())
    assert summary["source_type"] == "synthetic"
    assert len(summary["selected_algorithms"]) == expected_videos
    assert summary["initial_roi"]["x"] == video.initial_roi.x
    assert (
        summary["algorithms"]["lucas-kanade"]["evaluation"]["expected_intervals"] == 3
    )
    assert summary["generated_files"] == files
    for name in files:
        assert (destination / name).exists()
    for filename in (name for name in files if name.startswith("annotated_")):
        with VideoReader(destination / filename) as reader:
            assert (reader.metadata.width, reader.metadata.height) == (128, 128)
            assert reader.metadata.fps == pytest.approx(30, abs=0.1)
            assert sum(1 for _ in range(4) if reader.read_frame() is not None) == 4
            assert reader.read_frame() is None
    with pytest.raises(FileExistsError):
        export_analysis(video.path, video.initial_roi, results, destination, csv=True)


def test_real_video_summary_nulls_and_selected_algorithm(tmp_path: Path) -> None:
    video, results = _analyzed(tmp_path, "farneback")
    result = results["farneback"]
    unavailable = replace(
        result, average_speed=float("nan"), maximum_speed=None, global_displacement=None
    )
    destination = tmp_path / "real_analysis"
    files = export_analysis(
        video.path,
        video.initial_roi,
        {"farneback": unavailable},
        destination,
        csv=True,
        json_summary=True,
    )
    assert "measurements_farneback.csv" in files
    assert "measurements_lucas_kanade.csv" not in files
    raw = (destination / "summary.json").read_text()
    assert "NaN" not in raw and "Infinity" not in raw
    summary = json.loads(raw)
    assert summary["source_type"] == "video_without_ground_truth"
    assert summary["algorithms"]["farneback"]["evaluation"] is None
    assert summary["algorithms"]["farneback"]["average_speed"] is None
    assert summary["algorithms"]["farneback"]["final_position"] is not None


def test_video_writer_released_on_cancellation(tmp_path: Path, monkeypatch) -> None:
    video, results = _analyzed(tmp_path, "lucas-kanade")
    result = results["lucas-kanade"]
    actual_writer = cv2.VideoWriter
    writers = []

    class WriterSpy:
        def __init__(self, *args):
            self.writer = actual_writer(*args)
            self.released = False
            writers.append(self)

        def isOpened(self):
            return self.writer.isOpened()

        def write(self, frame):
            self.writer.write(frame)

        def release(self):
            self.released = True
            self.writer.release()

    monkeypatch.setattr(cv2, "VideoWriter", WriterSpy)
    events = []
    info = export_annotated_video(
        video.path,
        tmp_path / "cancelled.avi",
        result,
        video.initial_roi,
        progress=lambda current, total: events.append((current, total)),
        cancelled=lambda: len(events) >= 2,
    )
    assert info["status"] == "cancelled"
    assert info["frame_count"] == 2
    assert events == [(1, 4), (2, 4)]
    assert writers and all(writer.released for writer in writers)
    with VideoReader(info["path"]) as reader:
        assert reader.read_frame() is not None
        assert reader.read_frame() is not None
        assert reader.read_frame() is None


def test_pre_cancelled_video_does_not_create_file(tmp_path: Path) -> None:
    video, results = _analyzed(tmp_path, "lucas-kanade")
    destination = tmp_path / "not_created.avi"
    info = export_annotated_video(
        video.path,
        destination,
        results["lucas-kanade"],
        video.initial_roi,
        cancelled=lambda: True,
    )
    assert info["status"] == "cancelled"
    assert info["path"] is None
    assert not destination.exists()


def test_video_writer_released_when_progress_callback_fails(
    tmp_path: Path, monkeypatch
) -> None:
    video, results = _analyzed(tmp_path, "farneback")
    actual_writer = cv2.VideoWriter
    released = []

    class WriterSpy:
        def __init__(self, *args):
            self.writer = actual_writer(*args)

        def isOpened(self):
            return self.writer.isOpened()

        def write(self, frame):
            self.writer.write(frame)

        def release(self):
            released.append(True)
            self.writer.release()

    monkeypatch.setattr(cv2, "VideoWriter", WriterSpy)

    def fail(_current, _total):
        raise RuntimeError("callback failed")

    with pytest.raises(RuntimeError, match="callback failed"):
        export_annotated_video(
            video.path,
            tmp_path / "failed.avi",
            results["farneback"],
            video.initial_roi,
            progress=fail,
        )
    assert released
