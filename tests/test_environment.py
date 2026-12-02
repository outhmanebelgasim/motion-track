"""Smoke checks for the Phase 01 environment."""

import importlib

import pytest

from main import main


@pytest.mark.parametrize("module", ["cv2", "numpy", "matplotlib", "PySide6"])
def test_required_dependency_imports(module: str) -> None:
    assert importlib.import_module(module) is not None


def test_entry_point(capsys: pytest.CaptureFixture[str]) -> None:
    assert main([]) == 0
    assert "MotionTrack" in capsys.readouterr().out
