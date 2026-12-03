"""Small reusable widgets for the MotionTrack desktop workspace."""

import math

import cv2
import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6.QtCore import QAbstractTableModel, QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QImage, QMouseEvent, QPainter, QPen
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from core.motion_analysis import MotionMeasurement
from core.video import ROI
from gui.icons import load_icon
from visualization.plots import MATPLOTLIB_LOCK

TRACKING_STATUS_LABELS = {
    "initial": "Initialisation",
    "ok": "Suivi valide",
    "completed": "Analyse terminée",
    "tracking_lost": "Suivi perdu",
    "unavailable": "Indisponible",
    "cancelled": "Annulé",
    "insufficient_features": "Points insuffisants",
    "object_out_of_frame": "Objet hors image",
    "video_error": "Erreur vidéo",
    "invalid_frame": "Image invalide",
    "missing": "Manquante",
}


def action_button(text: str, icon: str, *, role: str = "secondary") -> QPushButton:
    button = QPushButton(text)
    button.setIcon(load_icon(icon, "#F1F5F9" if role == "primary" else "#94A3B8"))
    button.setIconSize(QSize(20, 20))
    button.setProperty("role", role)
    button.setCursor(Qt.CursorShape.PointingHandCursor)
    button.setMinimumHeight(36)
    return button


def section_title(title: str, subtitle: str = "") -> QWidget:
    box = QWidget()
    box.setProperty("role", "section")
    layout = QVBoxLayout(box)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(4)
    heading = QLabel(title)
    heading.setProperty("role", "sectionTitle")
    layout.addWidget(heading)
    if subtitle:
        detail = QLabel(subtitle)
        detail.setProperty("role", "muted")
        detail.setWordWrap(True)
        layout.addWidget(detail)
    return box


class MetricCard(QFrame):
    def __init__(self, label: str, icon: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setProperty("role", "metric")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 10, 12, 10)
        layout.setSpacing(6)
        header = QHBoxLayout()
        icon_label = QLabel()
        icon_label.setPixmap(load_icon(icon, "#94A3B8", 16).pixmap(16, 16))
        header.addWidget(icon_label)
        title = QLabel(label)
        title.setProperty("role", "muted")
        header.addWidget(title)
        header.addStretch()
        layout.addLayout(header)
        self.value = QLabel("Indisponible")
        self.value.setProperty("role", "metricValue")
        layout.addWidget(self.value)

    def set_value(self, value: str) -> None:
        self.value.setText(value)


class StatusBadge(QFrame):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setProperty("role", "status")
        layout = QHBoxLayout(self)
        layout.setContentsMargins(8, 4, 8, 4)
        layout.setSpacing(6)
        self.symbol = QLabel()
        self.text = QLabel()
        layout.addWidget(self.symbol)
        layout.addWidget(self.text)
        self.set_status("Prêt", "idle")

    def set_status(self, text: str, state: str) -> None:
        colors = {
            "idle": "#94A3B8",
            "loading": "#60A5FA",
            "success": "#22C55E",
            "warning": "#F59E0B",
            "error": "#EF4444",
        }
        names = {
            "idle": "info",
            "loading": "rotate-ccw",
            "success": "circle-check",
            "warning": "triangle-alert",
            "error": "circle-x",
        }
        self.setProperty("state", state)
        self.style().unpolish(self)
        self.style().polish(self)
        self.symbol.setPixmap(load_icon(names[state], colors[state], 16).pixmap(16, 16))
        self.text.setText(text)
        self.text.setStyleSheet(f"color: {colors[state]};")


class VideoCanvas(QWidget):
    """Aspect-preserving frame display with selection in source coordinates."""

    roi_selected = Signal(object)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(320, 240)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self._image: QImage | None = None
        self._roi: ROI | None = None
        self._selecting = False
        self._drag_start: QPointF | None = None
        self._drag_end: QPointF | None = None
        self.setToolTip("Glisser pour sélectionner un seul objet dans l'image source")

    def set_frame(self, frame: np.ndarray | None) -> None:
        if frame is None:
            self._image = None
        else:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) if frame.ndim == 3 else frame
            if rgb.ndim == 3:
                image = QImage(
                    rgb.data,
                    rgb.shape[1],
                    rgb.shape[0],
                    rgb.strides[0],
                    QImage.Format.Format_RGB888,
                )
            else:
                image = QImage(
                    rgb.data,
                    rgb.shape[1],
                    rgb.shape[0],
                    rgb.strides[0],
                    QImage.Format.Format_Grayscale8,
                )
            self._image = image.copy()
        self.update()

    def set_roi(self, roi: ROI | None) -> None:
        self._roi = roi
        self.update()

    def enable_selection(self, enabled: bool) -> None:
        self._selecting = enabled
        self._drag_start = self._drag_end = None
        self.setCursor(
            Qt.CursorShape.CrossCursor if enabled else Qt.CursorShape.ArrowCursor
        )
        self.update()

    def image_rect(self) -> QRectF:
        if self._image is None:
            return QRectF()
        scale = min(
            self.width() / self._image.width(), self.height() / self._image.height()
        )
        width = self._image.width() * scale
        height = self._image.height() * scale
        return QRectF(
            (self.width() - width) / 2, (self.height() - height) / 2, width, height
        )

    def map_selection(self, start: QPointF, end: QPointF) -> ROI | None:
        """Convert a display drag into a nonempty original-frame ROI."""
        if self._image is None:
            return None
        display = self.image_rect()
        if display.width() <= 0 or display.height() <= 0:
            return None
        left = min(max(min(start.x(), end.x()), display.left()), display.right())
        right = min(max(max(start.x(), end.x()), display.left()), display.right())
        top = min(max(min(start.y(), end.y()), display.top()), display.bottom())
        bottom = min(max(max(start.y(), end.y()), display.top()), display.bottom())
        if right - left < 2 or bottom - top < 2:
            return None
        x0 = math.floor((left - display.left()) * self._image.width() / display.width())
        x1 = math.ceil((right - display.left()) * self._image.width() / display.width())
        y0 = math.floor((top - display.top()) * self._image.height() / display.height())
        y1 = math.ceil(
            (bottom - display.top()) * self._image.height() / display.height()
        )
        x0, y0 = max(0, x0), max(0, y0)
        x1 = min(self._image.width(), x1)
        y1 = min(self._image.height(), y1)
        return ROI(x0, y0, x1 - x0, y1 - y0) if x1 > x0 and y1 > y0 else None

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#0B1120"))
        if self._image is None:
            painter.setPen(QColor("#94A3B8"))
            painter.drawText(
                self.rect(),
                Qt.AlignmentFlag.AlignCenter,
                "Importer une vidéo pour afficher la première image",
            )
            return
        image_rect = self.image_rect()
        painter.drawImage(image_rect, self._image)
        if self._roi is not None:
            factor_x = image_rect.width() / self._image.width()
            factor_y = image_rect.height() / self._image.height()
            bounds = QRectF(
                image_rect.left() + self._roi.x * factor_x,
                image_rect.top() + self._roi.y * factor_y,
                self._roi.width * factor_x,
                self._roi.height * factor_y,
            )
            painter.setPen(QPen(QColor("#60A5FA"), 2))
            painter.drawRect(bounds)
        if self._drag_start is not None and self._drag_end is not None:
            painter.setPen(QPen(QColor("#F59E0B"), 2, Qt.PenStyle.DashLine))
            painter.drawRect(QRectF(self._drag_start, self._drag_end).normalized())

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if (
            self._selecting
            and event.button() == Qt.MouseButton.LeftButton
            and self.image_rect().contains(event.position())
        ):
            self._drag_start = self._drag_end = event.position()
            self.update()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._drag_start is not None:
            self._drag_end = event.position()
            self.update()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if self._drag_start is None or event.button() != Qt.MouseButton.LeftButton:
            return
        roi = self.map_selection(self._drag_start, event.position())
        self._drag_start = self._drag_end = None
        self.update()
        if roi is not None:
            self.enable_selection(False)
            self.roi_selected.emit(roi)


class _LockedFigureCanvas(FigureCanvasQTAgg):
    """Keep Qt canvas painting serialized with background Agg rendering."""

    def draw(self, *args, **kwargs) -> None:
        with MATPLOTLIB_LOCK:
            super().draw(*args, **kwargs)

    def paintEvent(self, event) -> None:
        with MATPLOTLIB_LOCK:
            super().paintEvent(event)

    def resizeEvent(self, event) -> None:
        with MATPLOTLIB_LOCK:
            super().resizeEvent(event)


class GraphView(QWidget):
    """Embed and dispose of Matplotlib figures without modifying their data."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._figure: Figure | None = None
        self._canvas: FigureCanvasQTAgg | None = None
        self.layout_box = QVBoxLayout(self)
        self.layout_box.setContentsMargins(0, 0, 0, 0)
        self.placeholder = QLabel("Aucun graphique disponible")
        self.placeholder.setProperty("role", "muted")
        self.placeholder.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.layout_box.addWidget(self.placeholder)

    def clear(self) -> None:
        if self._canvas is not None:
            self.layout_box.removeWidget(self._canvas)
            self._canvas.hide()
            self._canvas.deleteLater()
            self._canvas = None
        if self._figure is not None:
            with MATPLOTLIB_LOCK:
                self._figure.clear()
            self._figure = None
        self.placeholder.show()

    def set_figure(self, figure: Figure) -> None:
        self.clear()
        with MATPLOTLIB_LOCK:
            self._figure = figure
            figure.patch.set_facecolor("#162233")
            for axis in figure.axes:
                if axis.get_title() == "Trajectoire de l'objet":
                    axis.set_adjustable("box")
                axis.set_facecolor("#162233")
                axis.title.set_color("#F1F5F9")
                axis.xaxis.label.set_color("#94A3B8")
                axis.yaxis.label.set_color("#94A3B8")
                axis.tick_params(colors="#94A3B8")
                for spine in axis.spines.values():
                    spine.set_color("#263449")
                axis.grid(color="#334155", alpha=0.55)
                legend = axis.get_legend()
                if legend is not None:
                    legend.get_frame().set_facecolor("#162233")
                    for label in legend.get_texts():
                        label.set_color("#F1F5F9")
                for line in axis.lines:
                    if line.get_label().startswith("Lucas"):
                        line.set_color("#60A5FA")
                    elif line.get_label().startswith("Farnebäck"):
                        line.set_color("#F59E0B")
            self._canvas = _LockedFigureCanvas(figure)
        self._canvas.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding
        )
        self.layout_box.addWidget(self._canvas)
        self.placeholder.hide()
        self._canvas.draw_idle()


class MeasurementModel(QAbstractTableModel):
    HEADERS = (
        "Image",
        "Temps (s)",
        "Centre x (px)",
        "Centre y (px)",
        "Δx (px)",
        "Δy (px)",
        "Vitesse (px/s)",
        "Direction (°)",
        "Distance (px)",
        "Statut",
        "Vecteurs",
    )

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.rows: list[MotionMeasurement] = []

    def set_measurements(self, rows: list[MotionMeasurement]) -> None:
        self.beginResetModel()
        self.rows = rows
        self.endResetModel()

    def rowCount(self, _parent=None) -> int:
        return len(self.rows)

    def columnCount(self, _parent=None) -> int:
        return len(self.HEADERS)

    def headerData(self, section, orientation, role=Qt.ItemDataRole.DisplayRole):
        if role != Qt.ItemDataRole.DisplayRole:
            return None
        return (
            self.HEADERS[section]
            if orientation == Qt.Orientation.Horizontal
            else str(section + 1)
        )

    def data(self, index, role=Qt.ItemDataRole.DisplayRole):
        if not index.isValid() or role != Qt.ItemDataRole.DisplayRole:
            return None
        row = self.rows[index.row()]
        values = (
            row.frame_index,
            row.timestamp,
            row.center[0] if row.center else None,
            row.center[1] if row.center else None,
            row.dx,
            row.dy,
            row.speed,
            row.direction,
            row.cumulative_distance,
            row.status,
            row.valid_vectors,
        )
        value = values[index.column()]
        if value is None:
            return "Indisponible"
        if index.column() == 9:
            return TRACKING_STATUS_LABELS.get(str(value), str(value))
        return f"{value:.3f}" if isinstance(value, float) else str(value)
