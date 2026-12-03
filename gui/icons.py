"""Offline Lucide SVG icons with consistent sizing and color."""

from functools import lru_cache
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QIcon, QPainter, QPixmap
from PySide6.QtSvg import QSvgRenderer

ICON_DIRECTORY = Path(__file__).resolve().parents[1] / "assets" / "icons"


@lru_cache(maxsize=128)
def load_icon(name: str, color: str = "#94A3B8", size: int = 20) -> QIcon:
    """Render a bundled Lucide SVG; the asset remains unchanged on disk."""
    if size not in (16, 20, 24):
        raise ValueError("Icon size must be 16, 20, or 24 pixels.")
    path = ICON_DIRECTORY / f"{name}.svg"
    if not path.is_file():
        raise FileNotFoundError(path)
    svg = path.read_bytes().replace(b"currentColor", color.encode("ascii"))
    renderer = QSvgRenderer(svg)
    if not renderer.isValid():
        raise ValueError(f"Invalid SVG icon: {path}")
    pixmap = QPixmap(size, size)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    renderer.render(painter)
    painter.end()
    return QIcon(pixmap)
