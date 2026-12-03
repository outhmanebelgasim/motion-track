"""Offscreen tests for real GUI workflows and source-coordinate selection."""

import os
import tempfile
import time
from pathlib import Path
from threading import Event

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault(
    "MPLCONFIGDIR",
    str(Path(tempfile.gettempdir()) / "motiontrack_test_matplotlib"),
)

import numpy as np
import pytest
from PySide6.QtCore import QPointF
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox

from core.video import ROI
from experiments.generator import SyntheticConfig, generate_video
from gui.components import VideoCanvas
from gui.icons import ICON_DIRECTORY, load_icon
from gui.window import ROOT, MotionTrackWindow


@pytest.fixture(scope="module")
def app():
    application = QApplication.instance() or QApplication([])
    application.setStyle("Fusion")
    application.setStyleSheet((ROOT / "gui" / "styles.qss").read_text())
    return application


@pytest.fixture
def window(app):
    view = MotionTrackWindow()
    view.resize(1280, 720)
    view.show()
    app.processEvents()
    yield view
    view.close()
    app.processEvents()


def _wait_for(app, predicate, timeout: float = 20) -> None:
    deadline = time.monotonic() + timeout
    while not predicate() and time.monotonic() < deadline:
        app.processEvents()
        QTest.qWait(20)
    app.processEvents()
    assert predicate()


def test_navigation_icons_and_empty_states(window: MotionTrackWindow) -> None:
    assert window.pages.count() == 4
    assert "ISC License" in (ICON_DIRECTORY / "LICENSE").read_text()
    for name in ("house", "video", "flask-conical", "chart-no-axes-combined",
                 "upload", "scan", "play", "pause", "square", "rotate-ccw",
                 "settings", "download", "route", "gauge", "compass",
                 "circle-check", "triangle-alert", "circle-x", "folder-open"):
        assert not load_icon(name).pixmap(20, 20).isNull()
    assert not window.analyze_button.isEnabled()
    assert not window.export_buttons["all"].isEnabled()
    for index in range(4):
        window.navigate(index)
        assert window.pages.currentIndex() == index
        assert window.nav_buttons[index].property("active") == "true"


def test_roi_mapping_preserves_source_coordinates(app) -> None:
    preview = VideoCanvas()
    preview.resize(400, 400)
    preview.set_frame(np.zeros((100, 200, 3), dtype=np.uint8))
    app.processEvents()
    rect = preview.image_rect()
    assert (rect.x(), rect.y(), rect.width(), rect.height()) == (0, 100, 400, 200)
    assert preview.map_selection(QPointF(100, 150), QPointF(300, 250)) == ROI(
        50, 25, 100, 50
    )
    assert preview.map_selection(QPointF(10, 10), QPointF(10, 10)) is None


def test_video_analysis_results_and_export(
    app, window: MotionTrackWindow, tmp_path: Path, monkeypatch
) -> None:
    errors = []
    monkeypatch.setattr(
        QMessageBox, "warning", lambda _p, _t, message: errors.append(message)
    )
    generated = generate_video(SyntheticConfig(frame_count=4), tmp_path / "video")
    window.import_video(generated.path)
    assert "128 × 128 px" in window.metadata_label.text()
    assert "4 images" in window.metadata_label.text()
    assert window.video_canvas.image_rect().width() > 0
    window._roi_selected(generated.initial_roi)
    assert window.analyze_button.isEnabled()
    window.start_analysis()
    _wait_for(app, lambda: bool(window.results) and window._worker is None)
    assert not errors
    assert window.pages.currentIndex() == 3
    assert set(window.results) == {"lucas-kanade", "farneback"}
    assert window.metric_cards["Vitesse moyenne"].value.text().endswith("px/s")
    assert window.measurement_model.rowCount() == 4
    assert window.measurement_model.data(window.measurement_model.index(0, 9)) == (
        "Initialisation"
    )
    assert window.graph_views["Trajectoire"]._canvas is not None
    assert window.export_buttons["all"].isEnabled()

    monkeypatch.setattr(
        QFileDialog, "getExistingDirectory", lambda *_args: str(tmp_path)
    )
    window.start_export("csv")
    _wait_for(
        app, lambda: window.output_directory is not None and window._worker is None,
        timeout=90,
    )
    assert not errors
    assert (window.output_directory / "measurements_lucas_kanade.csv").is_file()
    assert (window.output_directory / "measurements_farneback.csv").is_file()
    assert window.open_folder_button.isEnabled()
    assert not window.open_video_button.isEnabled()


def test_cancel_button_stops_worker_and_restores_controls(
    app, window: MotionTrackWindow
) -> None:
    started = Event()
    wakeup = Event()
    results = []

    def task(_progress, cancelled):
        started.set()
        while not cancelled():
            wakeup.wait(0.01)
        return "annulé"

    window._run_task(task, results.append, "Traitement en cours")
    _wait_for(app, started.is_set, timeout=3)
    assert window.cancel_button.isVisible()
    assert window.cancel_button.isEnabled()
    window.cancel_button.click()
    _wait_for(
        app,
        lambda: results == ["annulé"] and window._worker is None,
        timeout=3,
    )
    assert not window.cancel_button.isVisible()
    assert not window.cancel_button.isEnabled()


def test_window_close_waits_for_cooperative_worker(
    app, window: MotionTrackWindow
) -> None:
    started = Event()
    wakeup = Event()

    def task(_progress, cancelled):
        started.set()
        while not cancelled():
            wakeup.wait(0.01)
        return None

    window._run_task(task, lambda _result: None, "Traitement en cours")
    _wait_for(app, started.is_set, timeout=3)
    window.close()
    assert window.isVisible()
    _wait_for(app, lambda: window._worker is None and not window.isVisible(), timeout=3)


def test_laboratory_runs_reference_offscreen(
    app, window: MotionTrackWindow, tmp_path: Path, monkeypatch
) -> None:
    errors = []
    monkeypatch.setattr(
        QMessageBox, "warning", lambda _p, _t, message: errors.append(message)
    )
    window.navigate(2)
    window.lab_directory.setText(str(tmp_path))
    assert not window.lab_full_export.isChecked()
    window.scenario_list.setCurrentRow(0)
    window.start_experiment(False)
    _wait_for(app, lambda: len(window.lab_rows) == 2 and window._worker is None,
              timeout=90)
    assert not errors
    assert window.lab_progress.value() == 100
    assert window.lab_table.rowCount() == 2
    assert window.lab_table.item(0, 0).text() == "E01 · Idéal"
    assert window.lab_table.item(0, 1).text() == "Référence"
    assert window.lab_table.item(0, 2).text() == "Lucas–Kanade"
    assert window.lab_open_folder_button.isEnabled()
    assert window.lab_figure_choice.count() >= 2
    assert (window.lab_output / "E01_reference" / "summary.csv").is_file()
    assert window.lab_figure._canvas is not None
    assert not (
        window.lab_output
        / "E01_reference"
        / "reference"
        / "analysis_export"
    ).exists()
    assert not (
        window.lab_output / "E01_reference" / "comparison_figures"
    ).exists()
    assert all(row["qualitative_only"] is False for row in window.lab_rows)
    assert all(
        row["mean_endpoint_error"] is not None for row in window.lab_rows
    )


def test_new_laboratory_run_clears_previous_results(
    window: MotionTrackWindow, tmp_path: Path, monkeypatch
) -> None:
    window.navigate(2)
    window.lab_directory.setText(str(tmp_path))
    window.lab_rows = [{"experiment_id": "old"}]
    window.lab_table.setRowCount(1)
    window.lab_output = tmp_path / "previous-run"
    window.lab_open_folder_button.setEnabled(True)
    monkeypatch.setattr(window, "_run_task", lambda *_args, **_kwargs: None)

    window.start_experiment(False)

    assert window.lab_rows == []
    assert window.lab_table.rowCount() == 0
    assert window.lab_output is None
    assert not window.lab_open_folder_button.isEnabled()
    assert window.lab_figure_choice.count() == 0


def test_laboratory_runs_all_scenarios_offscreen(
    app, window: MotionTrackWindow, tmp_path: Path
) -> None:
    window.navigate(2)
    window.lab_directory.setText(str(tmp_path))
    window.start_experiment(True)
    _wait_for(
        app,
        lambda: len(window.lab_rows) == 26 and window._worker is None,
        timeout=90,
    )
    assert window.lab_progress.value() == 100
    assert window.lab_table.rowCount() == 26
    assert (window.lab_output / "comparison_summary.csv").is_file()
    assert {row["experiment_id"] for row in window.lab_rows} == {
        "E01_reference",
        "E02_displacement",
        "E03_illumination",
        "E04_rigidity",
        "E05_stationary",
        "E06_variable_speed",
    }
    deformable = [
        row for row in window.lab_rows if row["variant"] == "deformable"
    ]
    assert len(deformable) == 2
    assert all(row["qualitative_only"] for row in deformable)
    assert all(row["mean_endpoint_error"] is None for row in deformable)
    assert window.lab_figure_choice.findData("displacement_error") >= 0
    assert window.lab_figure_choice.findData("illumination") >= 0
    rigidity_index = window.lab_figure_choice.findData("rigidity_fields")
    assert rigidity_index >= 0
    window.lab_figure_choice.setCurrentIndex(rigidity_index)
    app.processEvents()
    assert window.lab_figure._canvas is not None


def test_laboratory_cancellation_keeps_worker_cooperative(
    app, window: MotionTrackWindow, tmp_path: Path
) -> None:
    window.navigate(2)
    window.lab_directory.setText(str(tmp_path))
    window.start_experiment(True)
    _wait_for(app, lambda: window.lab_progress.value() > 0, timeout=20)
    assert window.cancel_button.isEnabled()
    window.cancel_button.click()
    _wait_for(
        app,
        lambda: (
            window._worker is None
            and window.lab_status.text().startswith("Annulé")
        ),
        timeout=20,
    )
    assert not window.cancel_button.isVisible()
    assert window.lab_open_folder_button.isEnabled()
