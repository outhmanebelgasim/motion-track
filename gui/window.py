"""Four-page scientific workstation built on the existing MotionTrack engine."""

from datetime import datetime
from pathlib import Path

import cv2
from PySide6.QtCore import Qt, QTimer, QUrl
from PySide6.QtGui import QAction, QDesktopServices, QKeySequence
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QScrollArea,
    QSpinBox,
    QSplitter,
    QStackedWidget,
    QTableView,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

import config
from core.motion_analysis import AnalysisResult
from core.optical_flow import calculate_farneback, detect_features, track_lucas_kanade
from core.pipeline import analyze_video
from core.video import (
    ROI,
    VideoError,
    VideoReader,
    create_roi_mask,
    to_grayscale,
    validate_roi,
)
from experiments.evaluation import SCENARIO_IDS, run_experiments
from gui.components import (
    TRACKING_STATUS_LABELS,
    GraphView,
    MeasurementModel,
    MetricCard,
    StatusBadge,
    VideoCanvas,
    action_button,
    section_title,
)
from gui.icons import load_icon
from gui.worker import TaskWorker
from visualization.exports import export_analysis
from visualization.overlays import (
    dense_flow_hsv,
    draw_analysis_frame,
    draw_dense_vectors,
    draw_lk_arrows,
)
from visualization.plots import (
    plot_cumulative_distance,
    plot_direction,
    plot_displacement_error,
    plot_endpoint_error_comparison,
    plot_illumination_performance,
    plot_positions,
    plot_processing_time,
    plot_rigidity_fields,
    plot_speed,
    plot_tracking_success,
    plot_trajectory,
)

ROOT = Path(__file__).resolve().parents[1]
SCENARIOS = (
    (
        "reference",
        "E01 · Conditions idéales",
        "Translation rigide sous éclairage constant.",
        "Rigidité, petits déplacements, luminosité constante",
        "8 images · 128 × 128 · 30 i/s · (3, 2) px/image",
    ),
    (
        "displacement",
        "E02 · Influence du déplacement",
        "Mesurer l'effet de pas croissants.",
        "Petits déplacements",
        "2, 5, 10, 20 et 40 px/image · direction horizontale",
    ),
    (
        "illumination",
        "E03 · Influence de l'illumination",
        "Comparer trois offsets lumineux.",
        "Luminosité constante",
        "Offsets alternés 0, +20 et +80 · écrêtage à 255",
    ),
    (
        "rigidity",
        "E04 · Rigidité et déformation",
        "Comparer les champs locaux qualitativement.",
        "Rigidité",
        "Objet rigide et déformation sinusoïdale ±3 px",
    ),
    (
        "stationary",
        "E05 · Objet immobile",
        "Observer le bruit apparent au repos.",
        "Déplacement nul",
        "Translation vraie (0, 0) px/image",
    ),
    (
        "variable-speed",
        "E06 · Vitesse variable",
        "Comparer accélération et décélération.",
        "Vitesse non constante",
        "Pas horizontaux : 1, 2, 3, 4, 3, 2, 1 px",
    ),
)
SCENARIO_TABLE_LABELS = {
    SCENARIO_IDS["reference"]: "E01 · Idéal",
    SCENARIO_IDS["displacement"]: "E02 · Déplacement",
    SCENARIO_IDS["illumination"]: "E03 · Illumination",
    SCENARIO_IDS["rigidity"]: "E04 · Rigidité",
    SCENARIO_IDS["stationary"]: "E05 · Immobile",
    SCENARIO_IDS["variable-speed"]: "E06 · Vitesse variable",
}
STATUS_TEXT = TRACKING_STATUS_LABELS
VARIANT_LABELS = {
    "reference": "Référence",
    "constant": "Constante",
    "moderate": "Modérée",
    "strong": "Forte",
    "rigid": "Rigide",
    "deformable": "Déformable",
    "stationary": "Immobile",
    "variable": "Variable",
}


def _panel() -> QFrame:
    panel = QFrame()
    panel.setProperty("role", "panel")
    return panel


def _label(text: str, role: str = "muted") -> QLabel:
    label = QLabel(text)
    label.setProperty("role", role)
    label.setWordWrap(True)
    return label


def _metric(value: float | None, unit: str, decimals: int = 2) -> str:
    return f"{value:.{decimals}f} {unit}" if value is not None else "Indisponible"


def _variant_label(value: object) -> str:
    name = str(value)
    if name.startswith("d") and name[1:].isdigit():
        return f"{int(name[1:])} px/image"
    return VARIANT_LABELS.get(name, name)


class MotionTrackWindow(QMainWindow):
    """Persistent navigation, video analysis, laboratory, and results."""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle(f"MotionTrack v{config.APP_VERSION} — Vision scientifique")
        self.setMinimumSize(940, 650)
        self.resize(1280, 760)
        self.setWindowIcon(load_icon("scan", "#60A5FA", 24))
        self.video_path: Path | None = None
        self.first_frame = None
        self.roi: ROI | None = None
        self.results: dict[str, AnalysisResult] = {}
        self.lab_rows: list[dict[str, object]] = []
        self.lab_output: Path | None = None
        self.output_directory: Path | None = None
        self._worker: TaskWorker | None = None
        self._close_pending = False
        self._progress_target: QProgressBar | None = None
        self._result_figures_cleared = False
        self._reader: VideoReader | None = None
        self._previous_frame = None
        self._frame_index = -1
        self._video_timer = QTimer(self)
        self._video_timer.timeout.connect(self._next_preview_frame)
        self._create_shell()
        self._create_home_page()
        self._create_video_page()
        self._create_lab_page()
        self._create_results_page()
        self._shortcuts()
        self.navigate(0)
        self._refresh_actions()

    def _create_shell(self) -> None:
        root = QWidget()
        self.setCentralWidget(root)
        horizontal = QHBoxLayout(root)
        horizontal.setContentsMargins(0, 0, 0, 0)
        horizontal.setSpacing(0)

        sidebar = QFrame()
        sidebar.setObjectName("sidebar")
        sidebar.setFixedWidth(236)
        side_layout = QVBoxLayout(sidebar)
        side_layout.setContentsMargins(12, 20, 12, 16)
        side_layout.setSpacing(4)
        brand_row = QHBoxLayout()
        logo = QLabel()
        logo.setPixmap(load_icon("scan", "#60A5FA", 24).pixmap(24, 24))
        brand = QLabel("MotionTrack")
        brand.setProperty("role", "brand")
        brand_row.addWidget(logo)
        brand_row.addWidget(brand)
        brand_row.addStretch()
        side_layout.addLayout(brand_row)
        side_layout.addSpacing(24)
        self.nav_buttons = []
        for index, (text, icon) in enumerate(
            (
                ("Accueil", "house"),
                ("Analyse vidéo", "video"),
                ("Laboratoire scientifique", "flask-conical"),
                ("Résultats", "chart-no-axes-combined"),
            )
        ):
            button = action_button(text, icon, role="nav")
            button.setIcon(load_icon(icon, "#94A3B8", 20))
            button.clicked.connect(
                lambda _checked=False, page=index: self.navigate(page)
            )
            side_layout.addWidget(button)
            self.nav_buttons.append(button)
        side_layout.addStretch()
        side_layout.addWidget(_label("PROJET 1 · VISION PAR ORDINATEUR"))
        horizontal.addWidget(sidebar)

        workspace = QWidget()
        workspace_layout = QVBoxLayout(workspace)
        workspace_layout.setContentsMargins(0, 0, 0, 0)
        workspace_layout.setSpacing(0)
        header = QFrame()
        header.setObjectName("header")
        header_layout = QHBoxLayout(header)
        header_layout.setContentsMargins(24, 10, 24, 10)
        title_box = QVBoxLayout()
        title_box.setSpacing(2)
        self.page_title = _label("Accueil", "pageTitle")
        self.page_subtitle = _label("Estimation du mouvement d'un objet unique")
        self.page_title.setWordWrap(False)
        self.page_subtitle.setWordWrap(False)
        title_box.addWidget(self.page_title)
        title_box.addWidget(self.page_subtitle)
        header_layout.addLayout(title_box, 1)
        self.header_status = StatusBadge()
        header_layout.addWidget(self.header_status)
        self.cancel_button = action_button("Annuler", "square")
        self.cancel_button.setToolTip("Annuler le traitement en cours · Échap")
        self.cancel_button.setVisible(False)
        self.cancel_button.clicked.connect(self.cancel_current)
        header_layout.addWidget(self.cancel_button)
        workspace_layout.addWidget(header)

        toolbar = QFrame()
        toolbar.setObjectName("toolbar")
        toolbar_layout = QHBoxLayout(toolbar)
        toolbar_layout.setContentsMargins(24, 8, 24, 8)
        self.toolbar_label = _label("Deux parcours scientifiques")
        self.toolbar_label.setWordWrap(False)
        toolbar_layout.addWidget(self.toolbar_label, 1)
        self.toolbar_action = action_button("Importer une vidéo", "upload")
        self.toolbar_action.clicked.connect(self._toolbar_action)
        toolbar_layout.addWidget(self.toolbar_action)
        workspace_layout.addWidget(toolbar)

        self.pages = QStackedWidget()
        workspace_layout.addWidget(self.pages, 1)
        horizontal.addWidget(workspace, 1)
        self.statusBar().showMessage("Prêt · aucune analyse chargée")

    def _create_home_page(self) -> None:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(28, 24, 28, 24)
        layout.setSpacing(20)
        layout.addWidget(
            section_title(
                "Observer, mesurer, comparer",
                "Suivre un objet et vérifier les hypothèses du flux optique.",
            )
        )
        cards = QHBoxLayout()
        cards.setSpacing(16)
        for title, body, button_text, icon, destination in (
            (
                "Analyse d'une vidéo",
                "Importer une séquence et reconstruire la trajectoire de l'objet.",
                "Nouvelle analyse vidéo",
                "video",
                1,
            ),
            (
                "Laboratoire scientifique",
                "Générer des séquences contrôlées et comparer les méthodes.",
                "Nouvelle expérience scientifique",
                "flask-conical",
                2,
            ),
        ):
            card = _panel()
            card_layout = QVBoxLayout(card)
            card_layout.setContentsMargins(20, 20, 20, 20)
            card_layout.setSpacing(12)
            icon_label = QLabel()
            icon_label.setPixmap(load_icon(icon, "#60A5FA", 24).pixmap(24, 24))
            card_layout.addWidget(icon_label)
            card_layout.addWidget(section_title(title, body))
            card_layout.addStretch()
            button = action_button(button_text, "chevron-right", role="primary")
            button.clicked.connect(
                lambda _checked=False, page=destination: self.navigate(page)
            )
            card_layout.addWidget(button)
            cards.addWidget(card, 1)
        layout.addLayout(cards)
        algorithms = _panel()
        algorithms_layout = QVBoxLayout(algorithms)
        algorithms_layout.setContentsMargins(20, 16, 20, 16)
        algorithms_layout.addWidget(section_title("Méthodes disponibles"))
        algorithms_layout.addWidget(
            _label("Shi–Tomasi · Lucas–Kanade pyramidal · Farnebäck dense")
        )
        layout.addWidget(algorithms)
        layout.addStretch()
        layout.addWidget(
            _label("Outhmane BELGASIM · Projet 1 — Mouvement d'un objet unique")
        )
        self.pages.addWidget(page)

    def _create_video_page(self) -> None:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(20, 16, 20, 16)
        layout.setSpacing(12)
        splitter = QSplitter(Qt.Orientation.Horizontal)

        visual = QWidget()
        visual_layout = QVBoxLayout(visual)
        visual_layout.setContentsMargins(0, 0, 0, 0)
        visual_layout.setSpacing(10)
        visual_header = QHBoxLayout()
        visual_header.addWidget(
            section_title(
                "Aperçu de la séquence", "Sélection et inspection au repère original"
            )
        )
        visual_header.addStretch()
        self.view_mode = QComboBox()
        for name in (
            "Image originale",
            "Lucas–Kanade · vecteurs",
            "Farnebäck · vecteurs",
            "Farnebäck · HSV",
            "Trajectoire globale",
        ):
            self.view_mode.addItem(name)
        self.view_mode.setToolTip(
            "Choisir une visualisation de la paire d'images courante"
        )
        visual_header.addWidget(self.view_mode)
        visual_layout.addLayout(visual_header)
        self.video_canvas = VideoCanvas()
        self.video_canvas.roi_selected.connect(self._roi_selected)
        visual_layout.addWidget(self.video_canvas, 1)
        player = _panel()
        player_layout = QHBoxLayout(player)
        player_layout.setContentsMargins(12, 6, 12, 6)
        self.play_button = action_button("Lire", "play")
        self.pause_button = action_button("Pause", "pause")
        self.reset_button = action_button("Revenir au début", "rotate-ccw")
        self.play_button.clicked.connect(self._play_preview)
        self.pause_button.clicked.connect(self._pause_preview)
        self.reset_button.clicked.connect(self._reset_preview)
        for button in (self.play_button, self.pause_button, self.reset_button):
            player_layout.addWidget(button)
        player_layout.addStretch()
        self.frame_label = _label("Image : —", "mono")
        player_layout.addWidget(self.frame_label)
        visual_layout.addWidget(player)
        measurements = _panel()
        measurements_layout = QHBoxLayout(measurements)
        measurements_layout.setContentsMargins(12, 8, 12, 8)
        self.live_speed = _label("Vitesse : indisponible", "mono")
        self.live_direction = _label("Direction : indisponible", "mono")
        self.live_tracking = _label("Suivi : indisponible")
        for item in (self.live_speed, self.live_direction, self.live_tracking):
            measurements_layout.addWidget(item)
        visual_layout.addWidget(measurements)
        splitter.addWidget(visual)

        configuration = _panel()
        configuration.setMinimumWidth(285)
        configuration.setMaximumWidth(365)
        form_layout = QVBoxLayout(configuration)
        form_layout.setContentsMargins(12, 12, 12, 12)
        form_layout.setSpacing(8)
        form_layout.addWidget(
            section_title("Configuration", "Une cible unique par analyse")
        )
        self.video_name = _label("Aucune vidéo sélectionnée")
        form_layout.addWidget(self.video_name)
        form_layout.addWidget(section_title("Métadonnées"))
        self.metadata_label = _label("Dimensions, cadence et durée indisponibles")
        form_layout.addWidget(self.metadata_label)
        self.select_button = action_button("Tracer la ROI", "scan")
        self.select_button.clicked.connect(self._select_roi)
        form_layout.addWidget(self.select_button)
        coordinates = QFormLayout()
        coordinates.setSpacing(6)
        self.roi_inputs = []
        for name in ("X", "Y", "Largeur", "Hauteur"):
            field = QSpinBox()
            field.setRange(0 if name in ("X", "Y") else 1, 100000)
            field.setToolTip(f"{name} en pixels dans l'image originale")
            coordinates.addRow(name, field)
            self.roi_inputs.append(field)
        form_layout.addLayout(coordinates)
        self.apply_roi_button = action_button("Appliquer les coordonnées", "crosshair")
        self.apply_roi_button.clicked.connect(self._apply_roi_fields)
        form_layout.addWidget(self.apply_roi_button)
        self.roi_label = _label("ROI : non définie")
        form_layout.addWidget(self.roi_label)
        method_row = QHBoxLayout()
        method_row.addWidget(_label("Méthode"))
        self.algorithm_combo = QComboBox()
        self.algorithm_combo.addItem("Lucas–Kanade et Farnebäck", "both")
        self.algorithm_combo.addItem("Lucas–Kanade", "lucas-kanade")
        self.algorithm_combo.addItem("Farnebäck", "farneback")
        method_row.addWidget(self.algorithm_combo, 1)
        form_layout.addLayout(method_row)
        self.analyze_button = action_button("Analyser la vidéo", "play", role="primary")
        self.analyze_button.clicked.connect(self.start_analysis)
        form_layout.addWidget(self.analyze_button)
        self.analysis_progress = QProgressBar()
        self.analysis_progress.setRange(0, 100)
        self.analysis_progress.setValue(0)
        form_layout.addWidget(self.analysis_progress)
        self.analysis_status = _label("Prêt pour l'analyse")
        form_layout.addWidget(self.analysis_status)
        form_layout.addStretch()
        config_scroll = QScrollArea()
        config_scroll.setWidgetResizable(True)
        config_scroll.setFrameShape(QFrame.Shape.NoFrame)
        config_scroll.setWidget(configuration)
        splitter.addWidget(config_scroll)
        splitter.setSizes([710, 340])
        layout.addWidget(splitter, 1)
        self.pages.addWidget(page)

    def _create_lab_page(self) -> None:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(20, 16, 20, 16)
        layout.setSpacing(12)
        splitter = QSplitter(Qt.Orientation.Horizontal)
        left = _panel()
        left.setMinimumWidth(290)
        left.setMaximumWidth(365)
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(16, 16, 16, 16)
        left_layout.setSpacing(10)
        left_layout.addWidget(section_title("Scénarios"))
        self.scenario_list = QListWidget()
        self.scenario_list.setMinimumHeight(214)
        for _key, title, *_detail in SCENARIOS:
            self.scenario_list.addItem(title)
        self.scenario_list.setCurrentRow(0)
        self.scenario_list.currentRowChanged.connect(self._scenario_changed)
        left_layout.addWidget(self.scenario_list)
        left_layout.addWidget(section_title("Exécution"))
        seed_row = QHBoxLayout()
        seed_row.addWidget(_label("Graine aléatoire"))
        self.seed_input = QSpinBox()
        self.seed_input.setRange(0, 2_147_483_647)
        self.seed_input.setValue(17)
        seed_row.addWidget(self.seed_input)
        left_layout.addLayout(seed_row)
        self.lab_directory = QLineEdit("outputs/metrics")
        self.lab_directory.setToolTip(
            "Dossier parent des expériences ; un sous-dossier daté sera créé"
        )
        left_layout.addWidget(self.lab_directory)
        self.lab_browse = action_button("Choisir le dossier parent", "folder-open")
        self.lab_browse.clicked.connect(self._browse_lab_parent)
        left_layout.addWidget(self.lab_browse)
        self.lab_full_export = QCheckBox("Inclure les exports détaillés")
        self.lab_full_export.setToolTip(
            "Ajoute les figures haute résolution, les mesures CSV/JSON "
            "et les vidéos annotées."
        )
        left_layout.addWidget(self.lab_full_export)
        self.scenario_objective = _label("")
        self.scenario_assumption = _label("")
        self.scenario_parameters = _label("")
        for widget in (
            self.scenario_objective,
            self.scenario_assumption,
            self.scenario_parameters,
        ):
            left_layout.addWidget(widget)
        self.run_scenario_button = action_button(
            "Lancer ce scénario", "play", role="primary"
        )
        self.run_scenario_button.clicked.connect(lambda: self.start_experiment(False))
        self.run_all_button = action_button("Lancer les six scénarios", "flask-conical")
        self.run_all_button.clicked.connect(lambda: self.start_experiment(True))
        self.lab_open_folder_button = action_button("Ouvrir le dossier", "folder-open")
        self.lab_open_folder_button.setEnabled(False)
        self.lab_open_folder_button.clicked.connect(self._open_lab_folder)
        self.lab_progress = QProgressBar()
        self.lab_progress.setRange(0, 100)
        self.lab_status = _label("Aucune expérience exécutée")
        lab_scroll = QScrollArea()
        lab_scroll.setWidgetResizable(True)
        lab_scroll.setFrameShape(QFrame.Shape.NoFrame)
        lab_scroll.setWidget(left)
        splitter.addWidget(lab_scroll)

        right = QWidget()
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(4, 0, 0, 0)
        right_layout.setSpacing(6)
        run_row = QHBoxLayout()
        run_row.addWidget(self.run_scenario_button)
        run_row.addWidget(self.run_all_button)
        run_row.addWidget(self.lab_open_folder_button)
        run_row.addStretch()
        right_layout.addLayout(run_row)
        right_layout.addWidget(self.lab_progress)
        right_layout.addWidget(self.lab_status)
        self.lab_table = QTableWidget(0, 6)
        self.lab_table.setHorizontalHeaderLabels(
            ("Scénario", "Variante", "Méthode", "Couverture", "EPE (px)", "Statut")
        )
        self.lab_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.lab_table.setAlternatingRowColors(True)
        self.lab_table.setMinimumHeight(120)
        self.lab_table.verticalHeader().setVisible(False)
        self.lab_table.horizontalHeader().setStretchLastSection(True)
        right_layout.addWidget(self.lab_table, 1)
        figure_row = QHBoxLayout()
        figure_row.addWidget(_label("Figure"))
        self.lab_figure_choice = QComboBox()
        self.lab_figure_choice.currentIndexChanged.connect(self._show_lab_figure)
        figure_row.addWidget(self.lab_figure_choice, 1)
        right_layout.addLayout(figure_row)
        self.lab_figure = GraphView()
        self.lab_figure.setMinimumHeight(230)
        right_layout.addWidget(self.lab_figure, 2)
        splitter.addWidget(right)
        splitter.setSizes([330, 700])
        layout.addWidget(splitter, 1)
        self.pages.addWidget(page)
        self._scenario_changed(0)

    def _create_results_page(self) -> None:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(20, 16, 20, 16)
        layout.setSpacing(12)
        header = QHBoxLayout()
        header.addWidget(
            section_title(
                "Résultats de l'analyse", "Mesures en pixels et pixels par seconde"
            )
        )
        header.addStretch()
        self.result_algorithm = QComboBox()
        self.result_algorithm.setMinimumWidth(150)
        self.result_algorithm.currentIndexChanged.connect(self._update_result_details)
        header.addWidget(self.result_algorithm)
        layout.addLayout(header)
        self.metric_grid = QGridLayout()
        self.metric_grid.setSpacing(8)
        definitions = (
            ("Vitesse moyenne", "gauge"),
            ("Vitesse maximale", "gauge"),
            ("Distance parcourue", "route"),
            ("Déplacement global", "compass"),
            ("Couverture du suivi", "circle-check"),
            ("Position finale", "crosshair"),
        )
        self.metric_cards = {}
        for index, (title, icon) in enumerate(definitions):
            card = MetricCard(title, icon)
            self.metric_grid.addWidget(card, 0, index)
            self.metric_cards[title] = card
        self._metric_columns = 6
        layout.addLayout(self.metric_grid)
        self.result_tabs = QTabWidget()
        self.graph_views = {}
        for title in (
            "Trajectoire",
            "Position",
            "Vitesse",
            "Direction",
            "Distance cumulée",
            "Comparaison",
        ):
            graph = GraphView()
            self.result_tabs.addTab(graph, title)
            self.graph_views[title] = graph
        table_widget = QWidget()
        table_layout = QVBoxLayout(table_widget)
        table_layout.setContentsMargins(4, 4, 4, 4)
        self.measurement_model = MeasurementModel(self)
        self.measurement_table = QTableView()
        self.measurement_table.setModel(self.measurement_model)
        self.measurement_table.setAlternatingRowColors(True)
        self.measurement_table.verticalHeader().setVisible(False)
        self.measurement_table.horizontalHeader().setStretchLastSection(True)
        table_layout.addWidget(self.measurement_table)
        self.result_tabs.addTab(table_widget, "Mesures")
        layout.addWidget(self.result_tabs, 1)
        export_row = QHBoxLayout()
        export_row.setSpacing(8)
        self.export_buttons = {}
        for label, icon, kind in (
            ("CSV", "file-spreadsheet", "csv"),
            ("JSON", "file-text", "json"),
            ("PNG", "image", "figures"),
            ("Vidéo", "video", "videos"),
            ("Tout exporter", "download", "all"),
        ):
            button = action_button(
                label, icon, role="primary" if kind == "all" else "secondary"
            )
            button.clicked.connect(
                lambda _checked=False, mode=kind: self.start_export(mode)
            )
            export_row.addWidget(button)
            self.export_buttons[kind] = button
        export_row.addStretch()
        self.open_video_button = action_button(
            "Ouvrir la vidéo annotée", "monitor-play"
        )
        self.open_video_button.clicked.connect(self._open_annotated_video)
        self.open_folder_button = action_button("Ouvrir le dossier", "folder-open")
        self.open_folder_button.clicked.connect(self._open_output_folder)
        export_row.addWidget(self.open_video_button)
        export_row.addWidget(self.open_folder_button)
        layout.addLayout(export_row)
        self.results_notice = _label(
            "Aucune analyse disponible. Importer une vidéo pour commencer."
        )
        layout.addWidget(self.results_notice)
        self.pages.addWidget(page)

    def _shortcuts(self) -> None:
        open_action = QAction(self)
        open_action.setShortcut(QKeySequence.StandardKey.Open)
        open_action.triggered.connect(self.import_video)
        self.addAction(open_action)
        result_action = QAction(self)
        result_action.setShortcut(QKeySequence("Ctrl+R"))
        result_action.triggered.connect(lambda: self.navigate(3))
        self.addAction(result_action)
        cancel_action = QAction(self)
        cancel_action.setShortcut(QKeySequence("Esc"))
        cancel_action.triggered.connect(self.cancel_current)
        self.addAction(cancel_action)

    def navigate(self, index: int) -> None:
        self.pages.setCurrentIndex(index)
        title, subtitle, action = (
            ("Accueil", "Deux parcours scientifiques", "Nouvelle analyse"),
            ("Analyse vidéo", "Sélection, flux optique et suivi", "Importer une vidéo"),
            (
                "Laboratoire scientifique",
                "Hypothèses et expériences contrôlées",
                "Exécuter le scénario",
            ),
            ("Résultats", "Trajectoires, mesures et exports", "Tout exporter"),
        )[index]
        self.page_title.setText(title)
        self.page_subtitle.setText(subtitle)
        self.toolbar_label.setText(subtitle)
        self.toolbar_action.setText(action)
        for position, button in enumerate(self.nav_buttons):
            active = position == index
            button.setProperty("active", "true" if active else "false")
            button.setIcon(
                load_icon(
                    ("house", "video", "flask-conical", "chart-no-axes-combined")[
                        position
                    ],
                    "#F1F5F9" if active else "#94A3B8",
                    20,
                )
            )
            button.style().unpolish(button)
            button.style().polish(button)
        self._refresh_actions()

    def _toolbar_action(self) -> None:
        index = self.pages.currentIndex()
        if index == 0:
            self.navigate(1)
        elif index == 1:
            self.import_video()
        elif index == 2:
            self.start_experiment(False)
        else:
            self.start_export("all")

    def _show_error(self, message: str) -> None:
        self.header_status.set_status("Erreur", "error")
        self.statusBar().showMessage(message)
        QMessageBox.warning(self, "MotionTrack — erreur", message)

    def _refresh_actions(self) -> None:
        if not hasattr(self, "analyze_button"):
            return
        busy = self._worker is not None and self._worker.isRunning()
        ready = self.video_path is not None and self.roi is not None
        self.analyze_button.setEnabled(ready and not busy)
        self.cancel_button.setVisible(busy)
        self.cancel_button.setEnabled(busy)
        self.select_button.setEnabled(self.video_path is not None and not busy)
        self.apply_roi_button.setEnabled(self.video_path is not None and not busy)
        self.play_button.setEnabled(self.video_path is not None and not busy)
        self.pause_button.setEnabled(self._video_timer.isActive())
        self.reset_button.setEnabled(self.video_path is not None and not busy)
        self.run_scenario_button.setEnabled(not busy)
        self.run_all_button.setEnabled(not busy)
        self.lab_browse.setEnabled(not busy)
        self.lab_full_export.setEnabled(not busy)
        self.lab_open_folder_button.setEnabled(self.lab_output is not None and not busy)
        for button in self.export_buttons.values():
            button.setEnabled(bool(self.results) and not busy)
        self.open_folder_button.setEnabled(self.output_directory is not None)
        self.open_video_button.setEnabled(
            self.output_directory is not None
            and bool(list(self.output_directory.glob("annotated_*.avi")))
        )
        self.toolbar_action.setEnabled(
            not busy and (self.pages.currentIndex() != 3 or bool(self.results))
        )

    def import_video(self, path: str | Path | None = None) -> None:
        if self._worker is not None and self._worker.isRunning():
            return
        if path is None or isinstance(path, bool):
            selected, _filter = QFileDialog.getOpenFileName(
                self,
                "Choisir une vidéo locale",
                str(ROOT / "data"),
                "Vidéos (*.avi *.mp4 *.mov *.mkv);;Tous les fichiers (*)",
            )
            if not selected:
                return
            path = selected
        try:
            with VideoReader(path) as reader:
                first = reader.first_frame()
                metadata = reader.metadata
        except (VideoError, ValueError, OSError) as exc:
            self._show_error(f"Impossible d'importer la vidéo : {exc}")
            return
        self._stop_preview()
        self.video_path = Path(path)
        self.first_frame = first
        self.roi = None
        self.results = {}
        self.output_directory = None
        self.video_canvas.set_frame(first)
        self.video_canvas.set_roi(None)
        self.video_name.setText(self.video_path.name)
        fps = _metric(metadata.fps, "i/s")
        duration = _metric(metadata.duration_seconds, "s")
        self.metadata_label.setText(
            f"{metadata.width} × {metadata.height} px · {fps}\n"
            f"{metadata.frame_count or 'Indisponible'} images · {duration}"
        )
        for field, maximum in zip(
            self.roi_inputs,
            (metadata.width - 1, metadata.height - 1, metadata.width, metadata.height),
        ):
            field.setMaximum(maximum)
        self.roi_label.setText("ROI : non définie")
        self.analysis_progress.setValue(0)
        self.analysis_status.setText("Tracer ou saisir la ROI de l'objet")
        self.header_status.set_status("Vidéo chargée", "success")
        self.statusBar().showMessage(f"Vidéo chargée : {self.video_path.name}")
        self.navigate(1)
        self._refresh_actions()

    def _select_roi(self) -> None:
        if self.first_frame is None:
            return
        self._stop_preview()
        self.video_canvas.set_frame(self.first_frame)
        self.video_canvas.enable_selection(True)
        self.analysis_status.setText("Glisser sur l'image pour encadrer un seul objet")

    def _roi_selected(self, roi: ROI) -> None:
        try:
            validate_roi(roi, self.first_frame)
        except ValueError as exc:
            self._show_error(f"Sélection invalide : {exc}")
            return
        self.roi = roi
        self.video_canvas.set_roi(roi)
        for field, value in zip(self.roi_inputs, (roi.x, roi.y, roi.width, roi.height)):
            field.setValue(value)
        self.roi_label.setText(
            f"ROI : x={roi.x}, y={roi.y}, {roi.width} × {roi.height} px"
        )
        self.analysis_status.setText("ROI validée · analyse disponible")
        self._refresh_actions()

    def _apply_roi_fields(self) -> None:
        if self.first_frame is None:
            return
        roi = ROI(*(field.value() for field in self.roi_inputs))
        try:
            validate_roi(roi, self.first_frame)
        except ValueError as exc:
            self._show_error(f"Coordonnées de ROI invalides : {exc}")
            return
        self._roi_selected(roi)

    def _play_preview(self) -> None:
        if self.video_path is None:
            return
        if self._reader is None:
            try:
                self._reader = VideoReader(self.video_path)
            except VideoError as exc:
                self._show_error(str(exc))
                return
            self._frame_index = -1
            self._previous_frame = None
        fps = self._reader.metadata.fps or 10
        self._video_timer.start(max(50, round(1000 / min(fps, 20))))
        self._refresh_actions()

    def _pause_preview(self) -> None:
        self._video_timer.stop()
        self._refresh_actions()

    def _stop_preview(self) -> None:
        self._video_timer.stop()
        if self._reader is not None:
            self._reader.close()
            self._reader = None
        self._frame_index = -1
        self._previous_frame = None

    def _reset_preview(self) -> None:
        self._stop_preview()
        if self.first_frame is not None:
            self.video_canvas.set_frame(self.first_frame)
            self.video_canvas.set_roi(self.roi)
        self.frame_label.setText(
            "Image : 0" if self.first_frame is not None else "Image : —"
        )
        self.live_speed.setText("Vitesse : indisponible")
        self.live_direction.setText("Direction : indisponible")
        self.live_tracking.setText("Suivi : initialisation")
        self._refresh_actions()

    def _current_result(self) -> AnalysisResult | None:
        if not self.results:
            return None
        mode = self.view_mode.currentText()
        if mode.startswith("Farnebäck"):
            return self.results.get("farneback")
        if mode.startswith("Lucas"):
            return self.results.get("lucas-kanade")
        if "lucas-kanade" in self.results:
            return self.results["lucas-kanade"]
        return next(iter(self.results.values()))

    def _next_preview_frame(self) -> None:
        if self._reader is None:
            return
        try:
            frame = self._reader.read_frame()
            if frame is None:
                self._pause_preview()
                return
            self._frame_index += 1
            mode = self.view_mode.currentIndex()
            result = self._current_result()
            shown = frame
            if (
                self._previous_frame is not None
                and self.roi is not None
                and mode in (1, 2, 3)
            ):
                previous_gray = to_grayscale(self._previous_frame)
                current_gray = to_grayscale(frame)
                region = self.roi
                if result is not None and self._frame_index - 1 < len(
                    result.measurements
                ):
                    center = result.measurements[self._frame_index - 1].center
                    if center is not None:
                        region = ROI(
                            self.roi.x + round(center[0] - result.initial_position[0]),
                            self.roi.y + round(center[1] - result.initial_position[1]),
                            self.roi.width,
                            self.roi.height,
                        )
                if mode == 1:
                    points = detect_features(
                        previous_gray, create_roi_mask(frame, region)
                    )
                    tracked = track_lucas_kanade(previous_gray, current_gray, points)
                    shown = draw_lk_arrows(
                        frame, tracked.previous_points, tracked.current_points
                    )
                else:
                    flow = calculate_farneback(previous_gray, current_gray)
                    shown = (
                        draw_dense_vectors(frame, flow, region)
                        if mode == 2
                        else dense_flow_hsv(flow, config.HSV_MAGNITUDE_SCALE)
                    )
            elif (
                mode == 4
                and result is not None
                and self._frame_index < len(result.measurements)
            ):
                shown = draw_analysis_frame(frame, result, self._frame_index, self.roi)
            self.video_canvas.set_frame(shown)
            self.video_canvas.set_roi(self.roi if mode == 0 else None)
            self.frame_label.setText(f"Image : {self._frame_index}")
            self._previous_frame = frame
            if result is not None and self._frame_index < len(result.measurements):
                measurement = result.measurements[self._frame_index]
                self.live_speed.setText(
                    f"Vitesse : {_metric(measurement.speed, 'px/s')}"
                )
                self.live_direction.setText(
                    f"Direction : {_metric(measurement.direction, '°', 1)}"
                )
                self.live_tracking.setText(
                    f"Suivi : {STATUS_TEXT.get(measurement.status, measurement.status)}"
                )
        except (VideoError, ValueError, cv2.error) as exc:
            self._stop_preview()
            self._show_error(f"Aperçu interrompu : {exc}")

    def _run_task(
        self,
        task,
        on_complete,
        description: str,
        progress_target: QProgressBar | None = None,
    ) -> None:
        if self._worker is not None and self._worker.isRunning():
            return
        self._stop_preview()
        self._worker = TaskWorker(task, self)
        self._progress_target = progress_target
        self._worker.progress_changed.connect(self._on_progress)
        self._worker.completed.connect(on_complete)
        self._worker.failed.connect(self._task_failed)
        self._worker.finished.connect(self._worker_finished)
        self._worker.finished.connect(self._complete_deferred_close)
        self._worker.finished.connect(self._worker.deleteLater)
        self._worker.start()
        self.header_status.set_status(description, "loading")
        self.statusBar().showMessage(description)
        self._refresh_actions()

    def _on_progress(self, current: int, total: int) -> None:
        progress = self._progress_target
        if progress is None:
            self.statusBar().showMessage(f"Traitement : {current}/{total or '?'}")
            return
        if total:
            progress.setRange(0, 100)
            progress.setValue(round(100 * current / total))
        else:
            progress.setRange(0, 0)
        self.statusBar().showMessage(f"Traitement : {current}/{total or '?'}")

    def _task_failed(self, message: str) -> None:
        self._show_error(f"Opération interrompue : {message}")
        if self.results and self._result_figures_cleared:
            self._build_result_figures()
        if self.lab_rows:
            self._show_lab_figure(self.lab_figure_choice.currentIndex())

    def _worker_finished(self) -> None:
        self._worker = None
        self._progress_target = None
        self._refresh_actions()

    def cancel_current(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            self._worker.cancel()
            self.header_status.set_status("Annulation demandée", "warning")
            self.statusBar().showMessage("Annulation en cours")
        else:
            self.video_canvas.enable_selection(False)

    def start_analysis(self) -> None:
        if self.video_path is None or self.roi is None:
            self._show_error(
                "Importer une vidéo et sélectionner un objet avant l'analyse."
            )
            return
        path, roi = self.video_path, self.roi
        algorithm = self.algorithm_combo.currentData()
        self.analysis_progress.setValue(0)
        self.analysis_status.setText("Analyse en cours…")
        self._run_task(
            lambda progress, cancelled: analyze_video(
                path, roi, algorithm, progress=progress, cancelled=cancelled
            ),
            self._analysis_done,
            "Analyse en cours",
            self.analysis_progress,
        )

    def _analysis_done(self, results: dict[str, AnalysisResult]) -> None:
        self.results = results
        cancelled = any(result.status == "cancelled" for result in results.values())
        self.analysis_status.setText(
            "Analyse partielle · annulée" if cancelled else "Analyse terminée"
        )
        self.header_status.set_status(
            "Analyse partielle" if cancelled else "Analyse terminée",
            "warning" if cancelled else "success",
        )
        self.result_algorithm.blockSignals(True)
        self.result_algorithm.clear()
        for name in results:
            self.result_algorithm.addItem(
                "Lucas–Kanade" if name == "lucas-kanade" else "Farnebäck", name
            )
        self.result_algorithm.blockSignals(False)
        self._update_result_details()
        self._build_result_figures()
        self.results_notice.setText(
            "Résultats partiels conservés après annulation."
            if cancelled
            else "Résultats disponibles · choisir un export pour les enregistrer."
        )
        self.navigate(3)

    def _update_result_details(self) -> None:
        name = self.result_algorithm.currentData()
        result = self.results.get(name)
        if result is None:
            return
        coverage = (
            100 * result.valid_measurements / (result.processed_frames - 1)
            if result.processed_frames > 1
            else None
        )
        values = {
            "Vitesse moyenne": _metric(result.average_speed, "px/s"),
            "Vitesse maximale": _metric(result.maximum_speed, "px/s"),
            "Distance parcourue": _metric(result.traveled_distance, "px"),
            "Déplacement global": _metric(result.global_displacement, "px"),
            "Couverture du suivi": _metric(coverage, "%", 1),
            "Position finale": (
                f"({result.final_position[0]:.1f}, {result.final_position[1]:.1f}) px"
                if result.final_position is not None
                else "Indisponible"
            ),
        }
        for title, value in values.items():
            self.metric_cards[title].set_value(value)
        self.measurement_model.set_measurements(result.measurements)

    def _build_result_figures(self) -> None:
        for title, figure in (
            ("Trajectoire", plot_trajectory(self.results)),
            ("Position", plot_positions(self.results)),
            ("Vitesse", plot_speed(self.results)),
            ("Direction", plot_direction(self.results)),
            ("Distance cumulée", plot_cumulative_distance(self.results)),
        ):
            self.graph_views[title].set_figure(figure)
        self._result_figures_cleared = False
        if len(self.results) == 2:
            self.graph_views["Comparaison"].set_figure(plot_trajectory(self.results))
        else:
            self.graph_views["Comparaison"].clear()

    def _scenario_changed(self, index: int) -> None:
        if index < 0:
            return
        _key, _title, objective, assumption, parameters = SCENARIOS[index]
        self.scenario_objective.setText(f"Objectif · {objective}")
        self.scenario_assumption.setText(f"Hypothèse · {assumption}")
        self.scenario_parameters.setText(f"Paramètres contrôlés · {parameters}")

    def _browse_lab_parent(self) -> None:
        directory = QFileDialog.getExistingDirectory(
            self, "Dossier parent des expériences", self.lab_directory.text()
        )
        if directory:
            self.lab_directory.setText(directory)

    def _open_lab_folder(self) -> None:
        if self.lab_output is not None:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.lab_output)))

    def _new_output_path(self, parent: Path, prefix: str) -> Path:
        return parent / f"{prefix}_{datetime.now():%Y%m%d_%H%M%S_%f}"

    def start_experiment(self, all_scenarios: bool = False) -> None:
        index = self.scenario_list.currentRow()
        if index < 0:
            self._show_error("Sélectionner un scénario.")
            return
        name = "all" if all_scenarios else SCENARIOS[index][0]
        parent = Path(self.lab_directory.text()).expanduser()
        if not parent.is_absolute():
            parent = ROOT / parent
        if not parent.is_dir():
            self._show_error("Le dossier parent des expériences n'existe pas.")
            return
        destination = self._new_output_path(parent, "experiment")
        seed = self.seed_input.value()
        full_export = self.lab_full_export.isChecked()
        self.lab_progress.setValue(0)
        self.lab_status.setText("Expérience en cours…")
        self.lab_rows = []
        self.lab_output = None
        self.lab_table.setRowCount(0)
        self.lab_open_folder_button.setEnabled(False)
        self.lab_figure_choice.blockSignals(True)
        self.lab_figure_choice.clear()
        self.lab_figure_choice.blockSignals(False)
        self.lab_figure.clear()
        if full_export:
            self._clear_result_figures()
        self._run_task(
            lambda progress, cancelled: run_experiments(
                name,
                destination,
                seed,
                full_export=full_export,
                progress=progress,
                cancelled=cancelled,
            ),
            lambda rows: self._experiment_done(rows, destination),
            "Expérience en cours",
            self.lab_progress,
        )

    def _experiment_done(
        self, rows: list[dict[str, object]], destination: Path
    ) -> None:
        cancelled = self._worker is not None and self._worker.is_cancelled()
        self.lab_rows = rows
        self.lab_output = destination
        self.lab_table.setRowCount(len(rows))
        for index, row in enumerate(rows):
            qualitative = bool(row["qualitative_only"])
            coverage = row["valid_measurement_coverage"]
            epe = row["mean_endpoint_error"]
            items = (
                SCENARIO_TABLE_LABELS.get(
                    str(row["experiment_id"]), str(row["experiment_id"])
                ),
                _variant_label(row["variant"]),
                "Lucas–Kanade"
                if row["algorithm"] == "lucas-kanade"
                else "Farnebäck",
                "Qualitatif"
                if qualitative
                else (
                    f"{100 * coverage:.1f} %"
                    if coverage is not None
                    else "Indisponible"
                ),
                "Non applicable"
                if qualitative
                else (f"{epe:.4f}" if epe is not None else "Indisponible"),
                STATUS_TEXT.get(row["analysis_status"], row["analysis_status"]),
            )
            for column, value in enumerate(items):
                self.lab_table.setItem(index, column, QTableWidgetItem(str(value)))
        self.lab_table.resizeColumnsToContents()
        self.lab_figure_choice.blockSignals(True)
        self.lab_figure_choice.clear()
        if rows:
            self.lab_figure_choice.addItem("Temps de traitement", "processing_time")
            self.lab_figure_choice.addItem("Couverture de suivi", "tracking_success")
            self.lab_figure_choice.addItem(
                "Erreur d'extrémité", "endpoint_error"
            )
            experiment_ids = {str(row["experiment_id"]) for row in rows}
            if "E02_displacement" in experiment_ids:
                self.lab_figure_choice.addItem(
                    "EPE selon le déplacement", "displacement_error"
                )
            if "E03_illumination" in experiment_ids:
                self.lab_figure_choice.addItem(
                    "Couverture selon l'illumination", "illumination"
                )
            if "E04_rigidity" in experiment_ids:
                self.lab_figure_choice.addItem(
                    "Champs rigide et déformable", "rigidity_fields"
                )
        self.lab_figure_choice.blockSignals(False)
        if rows:
            self._show_lab_figure(0)
        else:
            self.lab_figure.clear()
        if self.results and self._result_figures_cleared:
            self._build_result_figures()
        self.lab_status.setText(
            f"{'Annulé · ' if cancelled else ''}{len(rows)} lignes · {destination.name}"
        )
        self.header_status.set_status(
            "Expériences annulées" if cancelled else "Expériences terminées",
            "warning" if cancelled else "success",
        )
        self.statusBar().showMessage(f"Résultats scientifiques : {destination}")

    def _complete_deferred_close(self) -> None:
        if self._close_pending and self._worker is None:
            self.close()

    def _show_lab_figure(self, index: int) -> None:
        if index < 0:
            return
        kind = self.lab_figure_choice.itemData(index)
        if not kind or not self.lab_rows:
            return
        rows = self.lab_rows
        if kind == "processing_time":
            figure = plot_processing_time(rows)
        elif kind == "tracking_success":
            figure = plot_tracking_success(rows)
        elif kind == "endpoint_error":
            figure = plot_endpoint_error_comparison(rows)
        elif kind == "displacement_error":
            figure = plot_displacement_error(
                [row for row in rows if row["experiment_id"] == "E02_displacement"]
            )
        elif kind == "illumination":
            figure = plot_illumination_performance(
                [row for row in rows if row["experiment_id"] == "E03_illumination"]
            )
        elif kind == "rigidity_fields" and self.lab_output is not None:
            scenario = self.lab_output / "E04_rigidity"
            figure = plot_rigidity_fields(
                str(scenario / "rigid" / "figures" / "dense_hsv.png"),
                str(scenario / "deformable" / "figures" / "dense_hsv.png"),
            )
        else:
            return
        self.lab_figure.set_figure(figure)

    def _clear_result_figures(self) -> None:
        for graph in self.graph_views.values():
            graph.clear()
        self._result_figures_cleared = True

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if hasattr(self, "metric_cards"):
            columns = 6 if self.width() >= 1180 else 3
            if columns != self._metric_columns:
                cards = list(self.metric_cards.values())
                for card in cards:
                    self.metric_grid.removeWidget(card)
                for index, card in enumerate(cards):
                    self.metric_grid.addWidget(card, index // columns, index % columns)
                self._metric_columns = columns

    def start_export(self, kind: str) -> None:
        if not self.results or self.video_path is None or self.roi is None:
            self._show_error("Aucun résultat vidéo à exporter.")
            return
        parent = QFileDialog.getExistingDirectory(
            self, "Dossier parent des exports", str(ROOT / "outputs")
        )
        if not parent:
            return
        directory = self._new_output_path(
            Path(parent), f"analysis_{self.video_path.stem}"
        )
        path, roi, results = self.video_path, self.roi, self.results
        options = {
            "figures": kind in ("figures", "all"),
            "csv": kind in ("csv", "all"),
            "json_summary": kind in ("json", "all"),
            "videos": kind in ("videos", "all"),
        }
        if options["figures"]:
            self._clear_result_figures()
        self._run_task(
            lambda progress, cancelled: export_analysis(
                path,
                roi,
                results,
                directory,
                **options,
                progress=progress,
                cancelled=cancelled,
            ),
            lambda files: self._export_done(directory, files),
            "Export en cours",
        )

    def _export_done(self, directory: Path, files: list[str]) -> None:
        self.output_directory = directory
        cancelled = self._worker is not None and self._worker.is_cancelled()
        self.results_notice.setText(
            f"{'Export interrompu · ' if cancelled else ''}"
            f"{len(files)} fichier(s) dans {directory}"
        )
        self.header_status.set_status(
            "Export interrompu" if cancelled else "Export terminé",
            "warning" if cancelled else "success",
        )
        self.statusBar().showMessage(str(directory))
        if self.results and self._result_figures_cleared:
            self._build_result_figures()
        self._refresh_actions()

    def _open_output_folder(self) -> None:
        if self.output_directory is not None:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.output_directory)))

    def _open_annotated_video(self) -> None:
        if self.output_directory is None:
            return
        name = self.result_algorithm.currentData()
        paths = list(
            self.output_directory.glob(f"annotated_{name.replace('-', '_')}*.avi")
        )
        if paths:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(paths[0])))

    def closeEvent(self, event) -> None:
        self._stop_preview()
        if self._worker is not None and self._worker.isRunning():
            self._close_pending = True
            self._worker.cancel()
            event.ignore()
            self.statusBar().showMessage("Arrêt coopératif du traitement en cours…")
            return
        self._clear_result_figures()
        event.accept()


def launch_gui() -> int:
    """Run the standalone desktop application; CLI remains in main.py."""
    app = QApplication.instance() or QApplication([])
    app.setApplicationName("MotionTrack")
    app.setApplicationVersion(config.APP_VERSION)
    app.setStyle("Fusion")
    app.setStyleSheet((ROOT / "gui" / "styles.qss").read_text(encoding="utf-8"))
    window = MotionTrackWindow()
    window.show()
    return app.exec()
