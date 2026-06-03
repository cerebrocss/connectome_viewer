from __future__ import annotations

import os
import pickle
import sys
import time
from pathlib import Path

import nrrd
import numpy as np
from PyQt5.QtCore import QRectF, QObject, QSettings, Qt, QThread, QTimer, pyqtSignal
from PyQt5.QtGui import QBrush, QColor, QFont, QIcon, QLinearGradient, QPainter, QPen, QPixmap
from PyQt5.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QColorDialog,
    QComboBox,
    QFileDialog,
    QFrame,
    QGraphicsDropShadowEffect,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSplitter,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)
from vispy import io, scene


PROJECT_ROOT = Path(__file__).resolve().parent
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from neuronvis.core.swc_loader import NeuronTree
from neuronvis.utils.atlas import BrainRegion
from neuronvis.visualization.viewer3d import NeuronViewer


APP_NAME = "Neurite"
APP_ORG = "Neurite"
APP_DIR = Path(__file__).resolve().parent
RUNTIME_ROOT = Path(getattr(sys, "_MEIPASS", APP_DIR))
ASSETS_DIR = RUNTIME_ROOT / "assets"
APP_ICON_PATH = ASSETS_DIR / "app.icns"
APP_SPLASH_PATH = ASSETS_DIR / "splash.png"
MIN_SPLASH_MS = 1400

FROSTED_CARD_STYLE = """
QFrame#FrostedCard {
    background-color: rgba(248, 250, 255, 182);
    border: 1px solid rgba(205, 216, 236, 150);
    border-radius: 14px;
}
QFrame#FrostedCard QListWidget,
QFrame#FrostedCard QTableWidget {
    background: transparent;
    border: none;
    color: #1c2435;
    selection-background-color: rgba(68, 115, 255, 58);
    selection-color: #111827;
}
QFrame#FrostedCard QTableWidget {
    gridline-color: rgba(178, 190, 216, 80);
}
QFrame#FrostedCard QListWidget::item {
    border-radius: 8px;
    margin: 1px 2px;
    padding: 6px 8px;
}
QFrame#FrostedCard QListWidget::item:hover,
QFrame#FrostedCard QTableWidget::item:hover {
    background: rgba(255, 255, 255, 120);
}
QFrame#FrostedCard QListWidget::item:selected,
QFrame#FrostedCard QTableWidget::item:selected {
    background: rgba(68, 115, 255, 58);
    color: #111827;
}
QFrame#FrostedCard QHeaderView::section {
    background: rgba(255, 255, 255, 118);
    border: none;
    border-bottom: 1px solid rgba(180, 192, 216, 105);
    color: #5b6476;
    font-weight: 600;
    padding: 6px 6px;
}
QFrame#FrostedCard QLineEdit {
    background-color: rgba(255, 255, 255, 138);
    border: 1px solid rgba(205, 216, 236, 145);
    border-radius: 9px;
    padding: 7px 9px;
    color: #111827;
}
QFrame#FrostedCard QLineEdit:focus {
    border: 1px solid rgba(76, 116, 255, 165);
    background-color: rgba(255, 255, 255, 180);
}
QFrame#FrostedCard QScrollBar:vertical {
    background: transparent;
    width: 9px;
    margin: 3px 1px 3px 1px;
}
QFrame#FrostedCard QScrollBar::handle:vertical {
    background: rgba(120, 132, 160, 95);
    border-radius: 4px;
}
QFrame#FrostedCard QScrollBar::add-line:vertical,
QFrame#FrostedCard QScrollBar::sub-line:vertical {
    height: 0;
}
"""


def find_default_data_root() -> Path:
    candidates = []
    env_root = os.environ.get("CONNECTOME_DATA_ROOT")
    if env_root:
        candidates.append(Path(env_root).expanduser())

    for anchor in [PROJECT_ROOT, Path.cwd(), Path(sys.executable).resolve()]:
        candidates.extend(parent / "data" / "local" for parent in [anchor, *anchor.parents])

    for candidate in candidates:
        if (candidate / "allobj").exists():
            return candidate
    return PROJECT_ROOT / "data" / "local"


def color_to_rgba(color: QColor) -> tuple[float, float, float, float]:
    return (color.redF(), color.greenF(), color.blueF(), color.alphaF())


def rgba_to_color(rgba: tuple[float, float, float, float]) -> QColor:
    return QColor.fromRgbF(rgba[0], rgba[1], rgba[2], rgba[3])


class FrostedCard(QFrame):
    def __init__(self):
        super().__init__()
        self.setObjectName("FrostedCard")
        self.setAttribute(Qt.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WA_StyledBackground, True)
        self.setAutoFillBackground(False)
        self.setStyleSheet(FROSTED_CARD_STYLE)


def find_swc_files(paths: list[str]) -> list[str]:
    swc_files: list[str] = []
    for raw_path in paths:
        path = Path(raw_path)
        if path.is_dir():
            swc_files.extend(str(item) for item in sorted(path.rglob("*.swc")))
        elif path.suffix.lower() == ".swc":
            swc_files.append(str(path))
    return list(dict.fromkeys(swc_files))


def find_ontology_path(data_root: Path) -> Path | None:
    for relative_path in [
        Path("misc") / "1.json",
        Path("misc") / "info_css" / "1.json",
        Path("misc") / "annot.txt",
    ]:
        candidate = data_root / relative_path
        if candidate.exists():
            return candidate
    return None


def find_annotation_path(data_root: Path) -> Path | None:
    for relative_path in [
        Path("misc") / "annotation_10.nrrd",
        Path("misc") / "info_css" / "annotation_10_2017.nrrd",
        Path("misc") / "annotation_10_2017.nrrd",
        Path("misc") / "annotation_10_cache.pkl",
        Path("misc") / "annotation_10_2017_cache.pkl",
    ]:
        candidate = data_root / relative_path
        if candidate.exists():
            return candidate
    return None


def load_annotation_volume(annotation_path: Path):
    if annotation_path.suffix.lower() == ".pkl":
        with open(annotation_path, "rb") as handle:
            return pickle.load(handle)
    volume, _ = nrrd.read(str(annotation_path))
    return volume


class StartupSplash(QWidget):
    """Minimal startup window shown while the viewer prepares local resources."""

    def __init__(self):
        super().__init__(None, Qt.SplashScreen | Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint)
        self.setFixedSize(760, 430)
        self.progress = 0.0
        self.message = "Starting Neurite"
        self.phase = 0.0
        self.splash_image = QPixmap(str(APP_SPLASH_PATH)) if APP_SPLASH_PATH.exists() else QPixmap()

        self.timer = QTimer(self)
        self.timer.timeout.connect(self._tick)
        self.timer.start(33)
        self._center_on_primary_screen()

    def _center_on_primary_screen(self):
        screen = QApplication.primaryScreen()
        if screen is None:
            return
        screen_rect = screen.availableGeometry()
        self.move(screen_rect.center() - self.rect().center())

    def _tick(self):
        self.phase = (self.phase + 0.035) % 1.0
        self.update()

    def set_progress(self, value: float, message: str):
        self.progress = min(max(float(value), 0.0), 1.0)
        self.message = message
        self.update()
        QApplication.processEvents()

    def paintEvent(self, event):  # pragma: no cover - visual path
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, True)

        if not self.splash_image.isNull():
            painter.drawPixmap(self.rect(), self.splash_image)
        else:
            gradient = QLinearGradient(0, 0, self.width(), self.height())
            gradient.setColorAt(0.0, QColor("#020617"))
            gradient.setColorAt(1.0, QColor("#060b24"))
            painter.fillRect(self.rect(), gradient)

        self._paint_progress(painter)

    def _paint_progress(self, painter: QPainter):  # pragma: no cover - visual path
        bar_width = 380
        bar_height = 3
        bar_x = int((self.width() - bar_width) / 2)
        bar_y = self.height() - 72

        painter.setPen(Qt.NoPen)
        painter.setBrush(QColor(255, 255, 255, 32))
        painter.drawRoundedRect(QRectF(bar_x, bar_y, bar_width, bar_height), 2, 2)

        fill_width = max(12, int(bar_width * self.progress))
        gradient = QLinearGradient(bar_x, 0, bar_x + fill_width, 0)
        gradient.setColorAt(0.0, QColor("#19b7ff"))
        gradient.setColorAt(1.0, QColor("#a95cff"))
        painter.setBrush(gradient)
        painter.drawRoundedRect(QRectF(bar_x, bar_y, fill_width, bar_height), 2, 2)

        pulse_x = bar_x + int((bar_width - 14) * self.phase)
        painter.setBrush(QColor(255, 255, 255, 72))
        painter.drawRoundedRect(QRectF(pulse_x, bar_y - 1, 14, bar_height + 2), 2, 2)

        painter.setPen(QColor(210, 218, 245, 190))
        painter.setFont(QFont("Helvetica Neue", 11))
        painter.drawText(
            QRectF(0, bar_y + 18, self.width(), 26),
            Qt.AlignCenter,
            self.message,
        )


class NeuronLoadWorker(QObject):
    progress = pyqtSignal(int, int, str)
    finished = pyqtSignal(list, list, str)

    def __init__(self, paths: list[str], annotation_path: Path | None = None):
        super().__init__()
        self.paths = paths
        self.annotation_path = annotation_path

    def run(self):
        loaded = []
        failed = []
        total = len(self.paths)
        atlas_error = ""

        atlas_data = None
        if self.annotation_path is not None:
            try:
                self.progress.emit(0, total, f"Loading atlas: {self.annotation_path.name}")
                atlas_data = load_annotation_volume(self.annotation_path)
            except Exception as exc:  # pragma: no cover - GUI path
                atlas_error = str(exc)

        for index, path in enumerate(self.paths, start=1):
            self.progress.emit(index, total, Path(path).name)
            try:
                if atlas_data is None:
                    tree = NeuronTree.from_file(path, atlas_path=None)
                    atlas_mapped = False
                else:
                    tree = NeuronTree()
                    tree.atlas_data = atlas_data
                    tree.readFile(path, atlas_path=None)
                    tree.atlas_data = None
                    atlas_mapped = True
                loaded.append((path, tree, atlas_mapped))
            except Exception as exc:  # pragma: no cover - GUI path
                failed.append((path, str(exc)))

        self.finished.emit(loaded, failed, atlas_error)


class LocalDendriteViewer:
    """Small rotatable scene for the selected neuron's dendrites only."""

    def __init__(self):
        self.canvas = scene.SceneCanvas(
            keys="interactive",
            title="Selected Dendrite Detail",
            bgcolor="#050505",
            size=(800, 220),
        )
        self.view = self.canvas.central_widget.add_view()
        self.view.camera = scene.cameras.TurntableCamera(
            fov=38.0,
            distance=700,
            elevation=24,
            azimuth=38,
            up="+z",
        )
        self.dendrite_visual = None
        self.soma_marker = None

    def clear(self):
        self._remove_visual(self.dendrite_visual)
        self._remove_visual(self.soma_marker)
        self.dendrite_visual = None
        self.soma_marker = None
        self.canvas.update()

    def show_neuron(self, neuron_tree: NeuronTree, color: tuple[float, float, float, float]):
        self.clear()
        vertices, connections = self._collect_dendrite_lines(neuron_tree)
        if vertices is None:
            return False

        rgba = (float(color[0]), float(color[1]), float(color[2]), 1.0)
        colors = np.tile(np.array(rgba, dtype=np.float32), (len(vertices), 1))
        self.dendrite_visual = scene.visuals.Line(
            pos=vertices,
            connect=connections,
            color=colors,
            width=3.0,
            antialias=True,
            method="gl",
            parent=self.view.scene,
        )

        if neuron_tree.root is not None:
            self.soma_marker = scene.visuals.Markers(parent=self.view.scene)
            self.soma_marker.set_data(
                pos=np.asarray([neuron_tree.root.xyz], dtype=np.float32),
                face_color=(1.0, 0.25, 0.25, 1.0),
                edge_color=(1.0, 1.0, 1.0, 0.75),
                size=8,
            )

        self._reset_camera(vertices)
        self.canvas.update()
        return True

    @staticmethod
    def _remove_visual(visual):
        if visual is not None:
            visual.parent = None

    @staticmethod
    def _collect_dendrite_lines(neuron_tree: NeuronTree):
        all_vertices = []
        all_connections = []
        vertex_count = 0

        for edge in neuron_tree.dendrite_edges:
            if edge is None or len(edge.data) < 2:
                continue

            edge_vertices = np.asarray([point.xyz for point in edge.data], dtype=np.float32)
            if len(edge_vertices) < 2:
                continue

            edge_connections = np.column_stack(
                (
                    np.arange(vertex_count, vertex_count + len(edge_vertices) - 1),
                    np.arange(vertex_count + 1, vertex_count + len(edge_vertices)),
                )
            )
            all_vertices.append(edge_vertices)
            all_connections.append(edge_connections)
            vertex_count += len(edge_vertices)

        if not all_vertices:
            return None, None

        return np.vstack(all_vertices), np.vstack(all_connections)

    def _reset_camera(self, vertices: np.ndarray):
        mins = vertices.min(axis=0)
        maxs = vertices.max(axis=0)
        center = ((mins + maxs) / 2.0).astype(np.float32)
        radius = float(np.max(np.linalg.norm(vertices - center, axis=1)))
        radius = max(radius, 60.0)

        self.view.camera.center = center
        self.view.camera.scale_factor = radius * 2.4
        self.view.camera.distance = radius * 3.0
        self.view.camera.azimuth = 38
        self.view.camera.elevation = 24


class ConnectomeViewerWindow(QMainWindow):
    neuron_palette = [
        (0.92, 0.18, 0.18, 1.0),
        (0.10, 0.60, 0.95, 1.0),
        (0.20, 0.78, 0.34, 1.0),
        (0.96, 0.60, 0.12, 1.0),
        (0.64, 0.32, 0.92, 1.0),
        (0.05, 0.78, 0.76, 1.0),
        (0.98, 0.88, 0.20, 1.0),
        (0.95, 0.28, 0.64, 1.0),
    ]

    region_palette = [
        (0.96, 0.70, 0.18, 0.36),
        (0.12, 0.64, 0.96, 0.36),
        (0.36, 0.84, 0.48, 0.36),
        (0.92, 0.36, 0.78, 0.36),
        (0.84, 0.84, 0.92, 0.28),
    ]

    def __init__(self, startup_callback=None):
        super().__init__()
        self.setWindowTitle(APP_NAME)
        if APP_ICON_PATH.exists():
            self.setWindowIcon(QIcon(str(APP_ICON_PATH)))
        self.resize(1480, 900)
        self.setAcceptDrops(True)
        self._startup_callback = startup_callback

        self.neuron_records = []
        self.region_records = []
        self.region_meshes = {}
        self.region_index = []
        self.all_region_index = []
        self.region_by_id = {}
        self.axon_color_rules = []
        self.load_thread = None
        self.load_worker = None
        self.selected_neuron_index = None
        self.local_dendrite_viewer = None
        self._report_startup_progress(0.12, "Finding local atlas data")
        self.settings = QSettings(APP_ORG, APP_NAME)
        self.data_root = self._load_data_root()
        self.region_obj_dir = self.data_root / "allobj"
        self.ontology_path = find_ontology_path(self.data_root)
        self.annotation_path = find_annotation_path(self.data_root)

        self._report_startup_progress(0.28, "Preparing 3D viewer")
        self.viewer = NeuronViewer(
            show=False,
            load_default_brain=False,
            atlas_path=None,
            ontology_path=str(self.ontology_path) if self.ontology_path else None,
        )
        self._report_startup_progress(0.48, "Loading brain outline")
        self._load_default_brain_shell()

        self._report_startup_progress(0.66, "Building workspace")
        self._build_widgets()
        self._report_startup_progress(0.82, "Indexing brain regions")
        self._build_region_index()
        self._refresh_region_list()
        self._refresh_axon_region_list()
        self.statusBar().showMessage("Ready")
        self._report_startup_progress(1.0, "Ready")

    def _report_startup_progress(self, value: float, message: str):
        if self._startup_callback is not None:
            self._startup_callback(value, message)

    def _build_widgets(self):
        splitter = QSplitter(Qt.Horizontal)
        splitter.addWidget(self._build_neuron_panel())
        splitter.addWidget(self._build_view_panel())
        splitter.addWidget(self._build_region_panel())
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setStretchFactor(2, 0)
        splitter.setSizes([300, 760, 420])
        self.setCentralWidget(splitter)

    def _make_frosted_card(self, *widgets: QWidget):
        card = FrostedCard()
        shadow = QGraphicsDropShadowEffect(card)
        shadow.setBlurRadius(24)
        shadow.setOffset(0, 8)
        shadow.setColor(QColor(42, 54, 84, 34))
        card.setGraphicsEffect(shadow)

        layout = QVBoxLayout(card)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(8)
        for widget in widgets:
            layout.addWidget(widget, 1 if isinstance(widget, (QListWidget, QTableWidget)) else 0)
        return card

    @staticmethod
    def _prepare_frosted_list_widget(widget):
        widget.setFrameShape(QFrame.NoFrame)
        widget.setAutoFillBackground(False)
        widget.viewport().setAutoFillBackground(False)
        if isinstance(widget, QTableWidget):
            widget.setShowGrid(False)
            widget.verticalHeader().setVisible(False)

    def _build_neuron_panel(self):
        panel = QWidget()
        layout = QVBoxLayout(panel)

        title = QLabel("Neurons")
        title.setStyleSheet("font-weight: 600; font-size: 16px;")
        layout.addWidget(title)

        add_files_button = QPushButton("Add SWC Files")
        add_files_button.clicked.connect(self.choose_swc_files)
        layout.addWidget(add_files_button)

        add_folder_button = QPushButton("Add Folder")
        add_folder_button.clicked.connect(self.choose_swc_folder)
        layout.addWidget(add_folder_button)

        color_button = QPushButton("Change Selected Color")
        color_button.clicked.connect(self.change_selected_neuron_color)
        layout.addWidget(color_button)

        clear_button = QPushButton("Clear Neurons")
        clear_button.clicked.connect(self.clear_neurons)
        layout.addWidget(clear_button)

        self.neuron_table = QTableWidget(0, 3)
        self.neuron_table.setHorizontalHeaderLabels(["Show", "Color", "Name"])
        self.neuron_table.horizontalHeader().setStretchLastSection(True)
        self.neuron_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.neuron_table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.neuron_table.setColumnWidth(0, 56)
        self.neuron_table.setColumnWidth(1, 58)
        self.neuron_table.itemChanged.connect(self.on_neuron_item_changed)
        self.neuron_table.currentCellChanged.connect(self.on_neuron_selection_changed)
        self._prepare_frosted_list_widget(self.neuron_table)
        layout.addWidget(self._make_frosted_card(self.neuron_table), 1)

        self.loading_label = QLabel("Drag SWC files or folders into the window.")
        self.loading_label.setWordWrap(True)
        layout.addWidget(self.loading_label)
        return panel

    def _build_view_panel(self):
        panel = QWidget()
        layout = QVBoxLayout(panel)

        toolbar = QHBoxLayout()
        for label, view_name in [
            ("Anterior", "anterior"),
            ("Posterior", "posterior"),
            ("Left", "left"),
            ("Right", "right"),
            ("Dorsal", "dorsal"),
            ("Ventral", "ventral"),
        ]:
            button = QPushButton(label)
            button.clicked.connect(lambda checked=False, name=view_name: self.viewer.set_named_camera_view(name))
            toolbar.addWidget(button)

        reset_button = QPushButton("Reset View")
        reset_button.clicked.connect(self.viewer.reset_camera_to_default_view)
        toolbar.addWidget(reset_button)
        toolbar.addStretch(1)
        layout.addLayout(toolbar)

        view_splitter = QSplitter(Qt.Vertical)
        main_view = QWidget()
        main_layout = QVBoxLayout(main_view)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.addWidget(self.viewer.canvas.native, 1)
        view_splitter.addWidget(main_view)

        dendrite_panel = QWidget()
        dendrite_layout = QVBoxLayout(dendrite_panel)
        dendrite_layout.setContentsMargins(0, 6, 0, 0)
        self.dendrite_detail_label = QLabel("Selected Dendrite")
        self.dendrite_detail_label.setStyleSheet("font-weight: 600;")
        dendrite_layout.addWidget(self.dendrite_detail_label)
        self.local_dendrite_viewer = LocalDendriteViewer()
        self.local_dendrite_viewer.canvas.native.setMinimumHeight(170)
        dendrite_layout.addWidget(self.local_dendrite_viewer.canvas.native, 1)
        view_splitter.addWidget(dendrite_panel)
        view_splitter.setSizes([650, 220])
        layout.addWidget(view_splitter, 1)
        return panel

    def _build_region_panel(self):
        panel = QWidget()
        panel.setMinimumWidth(380)
        layout = QVBoxLayout(panel)

        title = QLabel("Brain Regions")
        title.setStyleSheet("font-weight: 600; font-size: 16px;")
        layout.addWidget(title)

        self.data_root_label = QLabel()
        self.data_root_label.setWordWrap(True)
        layout.addWidget(self.data_root_label)

        data_root_button = QPushButton("Choose Data Folder")
        data_root_button.clicked.connect(self.choose_data_root)
        layout.addWidget(data_root_button)

        tabs = QTabWidget()
        tabs.addTab(self._build_region_mesh_tab(), "Region Mesh")
        tabs.addTab(self._build_axon_color_tab(), "Axon Colors")
        layout.addWidget(tabs, 1)
        return panel

    def _build_region_mesh_tab(self):
        panel = QWidget()
        layout = QVBoxLayout(panel)

        self.region_search = QLineEdit()
        self.region_search.setPlaceholderText("Search acronym or ID, e.g. HPF, ENT, CA1")
        self.region_search.textChanged.connect(self._refresh_region_list)

        self.region_list = QListWidget()
        self.region_list.itemDoubleClicked.connect(lambda item: self.show_selected_region())
        self._prepare_frosted_list_widget(self.region_list)
        layout.addWidget(self._make_frosted_card(self.region_search, self.region_list), 1)

        show_button = QPushButton("Show Region")
        show_button.clicked.connect(self.show_selected_region)
        layout.addWidget(show_button)

        region_color_button = QPushButton("Change Region Color")
        region_color_button.clicked.connect(self.change_selected_region_color)
        layout.addWidget(region_color_button)

        remove_region_button = QPushButton("Remove Region")
        remove_region_button.clicked.connect(self.remove_selected_region)
        layout.addWidget(remove_region_button)

        self.visible_region_table = QTableWidget(0, 3)
        self.visible_region_table.setHorizontalHeaderLabels(["Show", "Color", "Region"])
        self.visible_region_table.horizontalHeader().setStretchLastSection(True)
        self.visible_region_table.setColumnWidth(0, 56)
        self.visible_region_table.setColumnWidth(1, 58)
        self.visible_region_table.itemChanged.connect(self.on_region_item_changed)
        self._prepare_frosted_list_widget(self.visible_region_table)
        layout.addWidget(self._make_frosted_card(self.visible_region_table), 1)

        note = QLabel("This tab controls brain-region OBJ meshes. Axon segment coloring is in the Axon Colors tab.")
        note.setWordWrap(True)
        layout.addWidget(note)
        return panel

    def _build_axon_color_tab(self):
        panel = QWidget()
        layout = QVBoxLayout(panel)

        self.axon_region_search = QLineEdit()
        self.axon_region_search.setPlaceholderText("Search region for axon coloring, e.g. HPF, CA1, DG")
        self.axon_region_search.textChanged.connect(self._refresh_axon_region_list)

        self.axon_region_list = QListWidget()
        self.axon_region_list.itemDoubleClicked.connect(lambda item: self.add_axon_color_rule())
        self._prepare_frosted_list_widget(self.axon_region_list)
        layout.addWidget(self._make_frosted_card(self.axon_region_search, self.axon_region_list), 1)

        scope_row = QHBoxLayout()
        self.axon_scope_combo = QComboBox()
        self.axon_scope_combo.addItem("This + all children", "descendants")
        self.axon_scope_combo.addItem("Only this region", "exact")
        self.axon_scope_combo.addItem("This + direct children", "children")
        scope_row.addWidget(self.axon_scope_combo, 1)

        add_rule_button = QPushButton("Add Rule")
        add_rule_button.clicked.connect(self.add_axon_color_rule)
        scope_row.addWidget(add_rule_button)
        layout.addLayout(scope_row)

        tolerance_row = QHBoxLayout()
        tolerance_row.addWidget(QLabel("Boundary tolerance"))
        self.axon_tolerance_combo = QComboBox()
        for label, tolerance_um in [
            ("0 um", 0),
            ("10 um", 10),
            ("20 um", 20),
            ("30 um", 30),
            ("50 um", 50),
        ]:
            self.axon_tolerance_combo.addItem(label, tolerance_um)
        self.axon_tolerance_combo.currentIndexChanged.connect(self._apply_axon_color_rules)
        tolerance_row.addWidget(self.axon_tolerance_combo, 1)
        layout.addLayout(tolerance_row)

        rule_buttons = QHBoxLayout()
        rule_color_button = QPushButton("Change Color")
        rule_color_button.clicked.connect(self.change_selected_axon_rule_color)
        rule_buttons.addWidget(rule_color_button)

        remove_rule_button = QPushButton("Remove")
        remove_rule_button.clicked.connect(self.remove_selected_axon_rule)
        rule_buttons.addWidget(remove_rule_button)

        clear_rules_button = QPushButton("Clear")
        clear_rules_button.clicked.connect(self.clear_axon_color_rules)
        rule_buttons.addWidget(clear_rules_button)
        layout.addLayout(rule_buttons)

        self.axon_rule_table = QTableWidget(0, 5)
        self.axon_rule_table.setHorizontalHeaderLabels(["On", "Color", "Region", "Scope", "Hits"])
        self.axon_rule_table.horizontalHeader().setStretchLastSection(True)
        self.axon_rule_table.verticalHeader().setVisible(False)
        self.axon_rule_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.axon_rule_table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.axon_rule_table.setColumnWidth(0, 42)
        self.axon_rule_table.setColumnWidth(1, 50)
        self.axon_rule_table.setColumnWidth(2, 96)
        self.axon_rule_table.setColumnWidth(3, 116)
        self.axon_rule_table.setColumnWidth(4, 44)
        self.axon_rule_table.itemChanged.connect(self.on_axon_rule_item_changed)
        self._prepare_frosted_list_widget(self.axon_rule_table)
        layout.addWidget(self._make_frosted_card(self.axon_rule_table), 1)

        self.axon_rule_note = QLabel(
            "Rules color axon segments by atlas region. Finer regions override broader regions. "
            "For parent regions like TH, all children is usually the right choice. "
            "Boundary tolerance is non-destructive and cached per neuron."
        )
        self.axon_rule_note.setWordWrap(True)
        layout.addWidget(self.axon_rule_note)
        return panel

    def _build_region_index(self):
        self.region_obj_dir = self.data_root / "allobj"
        self.ontology_path = find_ontology_path(self.data_root)
        self.annotation_path = find_annotation_path(self.data_root)
        if hasattr(self, "data_root_label"):
            self.data_root_label.setText(f"Data: {self.data_root}")

        try:
            root = BrainRegion(ontology_path=str(self.ontology_path) if self.ontology_path else None)
        except Exception as exc:
            self.statusBar().showMessage(f"Failed to load region tree: {exc}")
            return

        self.region_by_id = {}
        self.all_region_index = []
        mesh_regions = []

        def is_real_region(region):
            try:
                return int(region.ID) != 0 and region.name != "unknow"
            except (TypeError, ValueError):
                return False

        def collect_descendant_ids(region):
            ids = set()
            if is_real_region(region):
                ids.add(int(region.ID))
            for child in region.children:
                ids.update(collect_descendant_ids(child))
            return ids

        def visit(region, path_names):
            if not is_real_region(region):
                for child in region.children:
                    visit(child, path_names)
                return

            region_id = int(region.ID) if str(region.ID).isdigit() else region.ID
            name = region.name or str(region_id)
            path = [*path_names, name]
            direct_child_ids = {int(child.ID) for child in region.children if is_real_region(child)}
            descendant_ids = collect_descendant_ids(region)

            entry = {
                "id": region_id,
                "name": name,
                "label": f"{name} ({region_id})",
                "path": " > ".join(path),
                "depth": region.st_level if region.st_level is not None else len(path),
                "direct_child_ids": direct_child_ids,
                "descendant_ids": descendant_ids,
            }
            self.region_by_id[region_id] = entry
            self.all_region_index.append(entry)

            obj_path = self.region_obj_dir / f"{region_id}.obj"
            if obj_path.exists():
                mesh_entry = dict(entry)
                mesh_entry["obj_path"] = obj_path
                mesh_regions.append(mesh_entry)

            for child in region.children:
                visit(child, path)

        visit(root, [])
        self.region_index = sorted(mesh_regions, key=lambda item: (str(item["name"]).lower(), int(item["id"])))
        self.all_region_index = sorted(self.all_region_index, key=lambda item: (str(item["name"]).lower(), int(item["id"])))

    @staticmethod
    def _rank_region_search_match(region: dict, query: str):
        if not query:
            return (0, str(region["name"]).lower(), int(region["id"]))

        name = str(region["name"]).lower()
        region_id = str(region["id"]).lower()
        path_parts = [part.strip().lower() for part in str(region.get("path", "")).split(">")]
        path_text = " ".join(path_parts)

        if name == query:
            return (0, name, int(region["id"]))
        if region_id == query:
            return (1, name, int(region["id"]))
        if name.startswith(query):
            return (2, name, int(region["id"]))
        if query in name:
            return (3, name, int(region["id"]))
        if query in path_parts:
            return (4, len(path_parts), name, int(region["id"]))
        if any(part.startswith(query) for part in path_parts):
            return (5, len(path_parts), name, int(region["id"]))
        if query in path_text:
            return (6, len(path_parts), name, int(region["id"]))
        return None

    def _refresh_region_list(self):
        query = self.region_search.text().strip().lower() if hasattr(self, "region_search") else ""
        self.region_list.clear()

        matches = []
        for region in self.region_index:
            rank = self._rank_region_search_match(region, query)
            if rank is None:
                continue
            matches.append((rank, region))

        for _, region in sorted(matches, key=lambda item: item[0]):
            item = QListWidgetItem(region["label"])
            item.setData(Qt.UserRole, region)
            self.region_list.addItem(item)
        if query and self.region_list.count():
            self.region_list.setCurrentRow(0)

    def _refresh_axon_region_list(self):
        if not hasattr(self, "axon_region_list"):
            return

        query = self.axon_region_search.text().strip().lower() if hasattr(self, "axon_region_search") else ""
        self.axon_region_list.clear()

        matches = []
        for region in self.all_region_index:
            rank = self._rank_region_search_match(region, query)
            if rank is None:
                continue
            matches.append((rank, region))

        for _, region in sorted(matches, key=lambda item: item[0]):
            item = QListWidgetItem(f"{region['label']}  |  {region['path']}")
            item.setData(Qt.UserRole, region)
            self.axon_region_list.addItem(item)
        if query and self.axon_region_list.count():
            self.axon_region_list.setCurrentRow(0)

    def choose_swc_files(self):
        paths, _ = QFileDialog.getOpenFileNames(
            self,
            "Choose SWC files",
            str(self.data_root / "swcdata"),
            "SWC files (*.swc)",
        )
        self.load_swc_paths(paths)

    def choose_swc_folder(self):
        folder = QFileDialog.getExistingDirectory(self, "Choose SWC folder", str(self.data_root / "swcdata"))
        if folder:
            self.load_swc_paths([folder])

    def _load_data_root(self) -> Path:
        saved = self.settings.value("data_root", "", type=str)
        if saved and (Path(saved).expanduser() / "allobj").exists():
            return Path(saved).expanduser()
        return find_default_data_root()

    def _load_default_brain_shell(self):
        brain_obj_path = self.data_root / "allobj" / "997.obj"
        if not brain_obj_path.exists():
            return False

        self.viewer.root_brain_obj_path = brain_obj_path
        self.viewer.root_anchor_center = None
        self.viewer.root_anchor_radius = None
        self.viewer._ensure_root_anchor_reference()
        return self.viewer._load_default_brain_model()

    def choose_data_root(self):
        folder = QFileDialog.getExistingDirectory(self, "Choose data/local folder", str(self.data_root))
        if not folder:
            return

        data_root = Path(folder).expanduser()
        if not (data_root / "allobj").exists():
            QMessageBox.warning(self, APP_NAME, "This folder does not contain an allobj directory.")
            return

        self.data_root = data_root
        self.settings.setValue("data_root", str(data_root))
        self.ontology_path = find_ontology_path(self.data_root)
        self.annotation_path = find_annotation_path(self.data_root)
        self.viewer.ontology_path = str(self.ontology_path) if self.ontology_path else None
        self.viewer._brain_region = None
        self.viewer._region_descendant_cache = {}
        self._load_default_brain_shell()
        self.region_index = []
        self.all_region_index = []
        self.region_by_id = {}
        self.region_records = []
        self.axon_color_rules = []
        self.viewer.clear_region_segment_colors()
        for mesh in self.region_meshes.values():
            mesh.parent = None
        self.region_meshes = {}
        self._build_region_index()
        self._refresh_region_list()
        self._refresh_axon_region_list()
        self._refresh_visible_region_table()
        self._refresh_axon_rule_table()
        self.statusBar().showMessage(f"Using data folder: {data_root}")

    def load_swc_paths(self, paths: list[str]):
        swc_paths = find_swc_files(paths)
        if not swc_paths:
            self.statusBar().showMessage("No SWC files found")
            return

        if self.load_thread is not None:
            QMessageBox.information(self, APP_NAME, "A neuron load job is already running.")
            return

        self.loading_label.setText(f"Loading {len(swc_paths)} SWC files...")
        self.statusBar().showMessage("Loading neurons")

        thread = QThread(self)
        worker = NeuronLoadWorker(swc_paths, annotation_path=self.annotation_path)
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.progress.connect(self.on_load_progress)
        worker.finished.connect(self.on_neurons_loaded)
        worker.finished.connect(thread.quit)
        worker.finished.connect(worker.deleteLater)
        thread.finished.connect(thread.deleteLater)
        thread.finished.connect(self._clear_loader_refs)
        self.load_thread = thread
        self.load_worker = worker
        thread.start()

    def on_load_progress(self, index: int, total: int, name: str):
        if index == 0:
            self.loading_label.setText(name)
        else:
            self.loading_label.setText(f"Loading {index}/{total}: {name}")

    def on_neurons_loaded(self, loaded: list, failed: list, atlas_error: str = ""):
        start_index = len(self.neuron_records)
        for offset, (path, tree, atlas_mapped) in enumerate(loaded):
            color = self.neuron_palette[(start_index + offset) % len(self.neuron_palette)]
            self.neuron_records.append(
                {
                    "path": path,
                    "tree": tree,
                    "name": Path(path).name,
                    "color": color,
                    "visible": True,
                    "atlas_mapped": atlas_mapped,
                }
            )

        self._sync_neurons_to_viewer()
        self._refresh_neuron_table()
        self._apply_axon_color_rules()

        if atlas_error:
            self.statusBar().showMessage(f"Loaded {len(loaded)} neurons without atlas mapping: {atlas_error}")
        elif failed:
            first_failed = Path(failed[0][0]).name
            self.statusBar().showMessage(f"Loaded {len(loaded)} neurons, failed {len(failed)}. First failure: {first_failed}")
        else:
            self.statusBar().showMessage(f"Loaded {len(loaded)} neurons")
        mapped_count = sum(1 for record in self.neuron_records if record.get("atlas_mapped"))
        self.loading_label.setText(f"{len(self.neuron_records)} neurons in scene. Atlas mapped: {mapped_count}.")

    def _clear_loader_refs(self):
        self.load_thread = None
        self.load_worker = None

    def _sync_neurons_to_viewer(self):
        trees = [record["tree"] for record in self.neuron_records]
        colors = [record["color"] for record in self.neuron_records]
        self.viewer.set_neuron_trees(trees)
        self.viewer.set_neuron_colors(colors)
        for index, record in enumerate(self.neuron_records):
            self.viewer.set_neuron_visibility(
                show_soma=record["visible"],
                show_axon=record["visible"],
                show_dendrite=record["visible"],
                neuron_index=index,
            )

    def _refresh_neuron_table(self):
        if self.selected_neuron_index is None and self.neuron_records:
            selected_row = 0
        elif self.selected_neuron_index is not None and self.selected_neuron_index < len(self.neuron_records):
            selected_row = self.selected_neuron_index
        else:
            selected_row = None

        self.neuron_table.blockSignals(True)
        self.neuron_table.setRowCount(len(self.neuron_records))
        for row, record in enumerate(self.neuron_records):
            show_item = QTableWidgetItem()
            show_item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsUserCheckable | Qt.ItemIsSelectable)
            show_item.setCheckState(Qt.Checked if record["visible"] else Qt.Unchecked)
            self.neuron_table.setItem(row, 0, show_item)

            color_item = QTableWidgetItem("")
            color_item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
            color_item.setBackground(QBrush(rgba_to_color(record["color"])))
            self.neuron_table.setItem(row, 1, color_item)

            name_item = QTableWidgetItem(record["name"])
            name_item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
            name_item.setToolTip(record["path"])
            self.neuron_table.setItem(row, 2, name_item)
        if selected_row is not None:
            self.neuron_table.selectRow(selected_row)
        self.neuron_table.blockSignals(False)
        self._show_dendrite_detail(selected_row)

    def on_neuron_item_changed(self, item: QTableWidgetItem):
        if item.column() != 0:
            return
        row = item.row()
        if not (0 <= row < len(self.neuron_records)):
            return
        visible = item.checkState() == Qt.Checked
        self.neuron_records[row]["visible"] = visible
        self.viewer.set_neuron_visibility(visible, visible, visible, neuron_index=row)

    def on_neuron_selection_changed(self, current_row: int, current_column: int, previous_row: int, previous_column: int):
        self._show_dendrite_detail(current_row)

    def _show_dendrite_detail(self, row: int | None):
        if row is None or not (0 <= row < len(self.neuron_records)):
            self.selected_neuron_index = None
            if self.local_dendrite_viewer is not None:
                self.local_dendrite_viewer.clear()
            if hasattr(self, "dendrite_detail_label"):
                self.dendrite_detail_label.setText("Selected Dendrite")
            return

        self.selected_neuron_index = row
        record = self.neuron_records[row]
        tree = record["tree"]
        shown = self.local_dendrite_viewer.show_neuron(tree, record["color"])
        if shown:
            self.dendrite_detail_label.setText(
                f"Selected Dendrite: {record['name']}  |  "
                f"{len(tree.dendrite_edges)} branches, {len(tree.dendrite_points)} points"
            )
        else:
            self.dendrite_detail_label.setText(f"Selected Dendrite: {record['name']}  |  no dendrite data")

    def change_selected_neuron_color(self):
        row = self.neuron_table.currentRow()
        if not (0 <= row < len(self.neuron_records)):
            return

        current = rgba_to_color(self.neuron_records[row]["color"])
        chosen = QColorDialog.getColor(current, self, "Choose neuron color")
        if not chosen.isValid():
            return

        self.neuron_records[row]["color"] = color_to_rgba(chosen)
        self.viewer.set_neuron_colors([record["color"] for record in self.neuron_records])
        self.selected_neuron_index = row
        self._refresh_neuron_table()

    def clear_neurons(self):
        self.neuron_records = []
        self.selected_neuron_index = None
        self.viewer.set_neuron_trees([])
        self._refresh_neuron_table()
        self._apply_axon_color_rules()
        self.loading_label.setText("Drag SWC files or folders into the window.")
        self.statusBar().showMessage("Cleared neurons")

    def add_axon_color_rule(self):
        item = self.axon_region_list.currentItem()
        if item is None:
            return

        region = item.data(Qt.UserRole)
        scope = self.axon_scope_combo.currentData()
        region_ids = self._region_ids_for_scope(region, scope)
        color = self.neuron_palette[len(self.axon_color_rules) % len(self.neuron_palette)]
        record = {
            "id": region["id"],
            "name": region["name"],
            "label": region["label"],
            "path": region["path"],
            "depth": region["depth"],
            "scope": scope,
            "scope_label": self.axon_scope_combo.currentText(),
            "region_ids": region_ids,
            "color": color,
            "visible": True,
            "matched_segments": 0,
        }
        self.axon_color_rules.append(record)
        self._apply_axon_color_rules()
        self.statusBar().showMessage(
            f"Added axon color rule: {record['label']} ({record['scope_label']}, {len(region_ids)} atlas IDs)"
        )

    def _region_ids_for_scope(self, region: dict, scope: str) -> set[int]:
        if scope == "exact":
            return {int(region["id"])}
        if scope == "children":
            return {int(region["id"]), *{int(region_id) for region_id in region["direct_child_ids"]}}
        return {int(region_id) for region_id in region["descendant_ids"]}

    def _refresh_axon_rule_table(self):
        if not hasattr(self, "axon_rule_table"):
            return

        self.axon_rule_table.blockSignals(True)
        self.axon_rule_table.setRowCount(len(self.axon_color_rules))
        for row, record in enumerate(self.axon_color_rules):
            show_item = QTableWidgetItem()
            show_item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsUserCheckable | Qt.ItemIsSelectable)
            show_item.setCheckState(Qt.Checked if record["visible"] else Qt.Unchecked)
            self.axon_rule_table.setItem(row, 0, show_item)

            color_item = QTableWidgetItem("")
            color_item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
            color_item.setBackground(QBrush(rgba_to_color(record["color"])))
            self.axon_rule_table.setItem(row, 1, color_item)

            region_item = QTableWidgetItem(record["label"])
            region_item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
            region_item.setToolTip(record["path"])
            self.axon_rule_table.setItem(row, 2, region_item)

            scope_item = QTableWidgetItem(record["scope_label"])
            scope_item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
            self.axon_rule_table.setItem(row, 3, scope_item)

            segment_item = QTableWidgetItem(str(record.get("matched_segments", 0)))
            segment_item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
            self.axon_rule_table.setItem(row, 4, segment_item)

        self.axon_rule_table.blockSignals(False)

    def on_axon_rule_item_changed(self, item: QTableWidgetItem):
        if item.column() != 0:
            return
        row = item.row()
        if not (0 <= row < len(self.axon_color_rules)):
            return
        self.axon_color_rules[row]["visible"] = item.checkState() == Qt.Checked
        self._apply_axon_color_rules()

    def change_selected_axon_rule_color(self):
        row = self.axon_rule_table.currentRow()
        if not (0 <= row < len(self.axon_color_rules)):
            return

        current = rgba_to_color(self.axon_color_rules[row]["color"])
        chosen = QColorDialog.getColor(current, self, "Choose axon segment color", QColorDialog.ShowAlphaChannel)
        if not chosen.isValid():
            return

        self.axon_color_rules[row]["color"] = color_to_rgba(chosen)
        self._apply_axon_color_rules()

    def remove_selected_axon_rule(self):
        row = self.axon_rule_table.currentRow()
        if not (0 <= row < len(self.axon_color_rules)):
            return

        removed = self.axon_color_rules.pop(row)
        self._apply_axon_color_rules()
        self.statusBar().showMessage(f"Removed axon color rule: {removed['label']}")

    def clear_axon_color_rules(self):
        self.axon_color_rules = []
        self._apply_axon_color_rules()
        self.statusBar().showMessage("Cleared axon color rules")

    def _active_axon_rules_for_viewer(self):
        rules = []
        for order, record in enumerate(self.axon_color_rules):
            if not record["visible"]:
                continue
            rules.append(
                {
                    "region_ids": record["region_ids"],
                    "color": record["color"],
                    "depth": record["depth"],
                    "order": order,
                    "visible": record["visible"],
                }
            )
        return rules

    def _apply_axon_color_rules(self):
        tolerance_um = self._current_axon_tolerance_um()
        self._ensure_tolerance_cache(tolerance_um)
        self._update_axon_rule_match_counts(tolerance_um)
        self.viewer.set_region_segment_rules(self._active_axon_rules_for_viewer(), tolerance_um=tolerance_um)
        self._refresh_axon_rule_table()

    def _current_axon_tolerance_um(self):
        if not hasattr(self, "axon_tolerance_combo"):
            return 0
        return int(self.axon_tolerance_combo.currentData() or 0)

    def _ensure_tolerance_cache(self, tolerance_um: int):
        if tolerance_um <= 0 or not self.axon_color_rules or not self.neuron_records:
            return

        missing_trees = []
        for record in self.neuron_records:
            tree = record["tree"]
            cache = getattr(tree, "_axon_region_tolerance_cache", {})
            if tolerance_um not in cache:
                missing_trees.append(tree)

        if not missing_trees:
            return

        if self.annotation_path is None:
            self.statusBar().showMessage("Boundary tolerance needs annotation_10.nrrd, but no atlas was found.")
            return

        try:
            self.statusBar().showMessage(f"Computing {tolerance_um} um boundary tolerance...")
            QApplication.processEvents()
            atlas_data = load_annotation_volume(self.annotation_path)
            for index, tree in enumerate(missing_trees, start=1):
                self.statusBar().showMessage(
                    f"Computing {tolerance_um} um boundary tolerance {index}/{len(missing_trees)}"
                )
                QApplication.processEvents()
                self._compute_tree_tolerance_cache(tree, atlas_data, tolerance_um)
            del atlas_data
            self.statusBar().showMessage(f"Boundary tolerance ready: {tolerance_um} um")
        except Exception as exc:
            self.statusBar().showMessage(f"Failed to compute boundary tolerance: {exc}")

    def _compute_tree_tolerance_cache(self, tree: NeuronTree, atlas_data, tolerance_um: int):
        cache = getattr(tree, "_axon_region_tolerance_cache", {})
        if tolerance_um in cache:
            return

        offsets = self._sphere_offsets_for_tolerance(tolerance_um)
        shape = atlas_data.shape
        point_region_ids = {}

        points = {}
        for edge in tree.axon_edges:
            for point in edge.data:
                points[point.index] = point

        for point in points.values():
            x, y, z = int(point.x / 10), int(point.y / 10), int(point.z / 10)
            region_ids = set()
            for dx, dy, dz in offsets:
                xx, yy, zz = x + dx, y + dy, z + dz
                if 0 <= xx < shape[0] and 0 <= yy < shape[1] and 0 <= zz < shape[2]:
                    region_id = int(atlas_data[xx, yy, zz])
                    if region_id:
                        region_ids.add(region_id)
            point_region_ids[point.index] = region_ids

        cache[tolerance_um] = point_region_ids
        tree._axon_region_tolerance_cache = cache

    @staticmethod
    def _sphere_offsets_for_tolerance(tolerance_um: int):
        radius_voxels = int(np.ceil(float(tolerance_um) / 10.0))
        offsets = []
        for dx in range(-radius_voxels, radius_voxels + 1):
            for dy in range(-radius_voxels, radius_voxels + 1):
                for dz in range(-radius_voxels, radius_voxels + 1):
                    if np.sqrt(dx * dx + dy * dy + dz * dz) * 10.0 <= tolerance_um + 1e-6:
                        offsets.append((dx, dy, dz))
        return offsets

    def _update_axon_rule_match_counts(self, tolerance_um: int = 0):
        for record in self.axon_color_rules:
            region_ids = {int(region_id) for region_id in record["region_ids"]}
            matched_segments = 0
            for neuron_record in self.neuron_records:
                tree = neuron_record["tree"]
                for edge in tree.axon_edges:
                    if edge is None or len(edge.data) < 2:
                        continue
                    matched_points = [
                        self._point_matches_rule(tree, point, region_ids, tolerance_um)
                        for point in edge.data
                    ]
                    matched_segments += sum(
                        1 for start, end in zip(matched_points[:-1], matched_points[1:]) if start or end
                    )
            record["matched_segments"] = matched_segments

    @staticmethod
    def _point_matches_rule(tree: NeuronTree, point, region_ids: set[int], tolerance_um: int):
        if point.pixelvalue is not None and int(point.pixelvalue) in region_ids:
            return True

        if tolerance_um <= 0:
            return False

        cache = getattr(tree, "_axon_region_tolerance_cache", {})
        nearby_region_ids = cache.get(tolerance_um, {}).get(point.index, set())
        return bool(region_ids.intersection(nearby_region_ids))

    def show_selected_region(self):
        item = self.region_list.currentItem()
        if item is None:
            return

        region = item.data(Qt.UserRole)
        region_id = region["id"]
        if region_id in self.region_meshes:
            self.statusBar().showMessage(f"{region['name']} is already visible")
            return

        color = self.region_palette[len(self.region_records) % len(self.region_palette)]
        try:
            vertices, faces, _, _ = io.read_mesh(str(region["obj_path"]))
            mesh = scene.visuals.Mesh(
                vertices=vertices,
                faces=faces,
                color=color,
                shading=None,
                parent=self.viewer.view.scene,
            )
            mesh.set_gl_state("translucent", depth_test=False, cull_face=False)
        except Exception as exc:
            QMessageBox.warning(self, APP_NAME, f"Failed to load region {region['name']}:\n{exc}")
            return

        self.region_meshes[region_id] = mesh
        self.region_records.append(
            {
                "id": region_id,
                "name": region["name"],
                "label": region["label"],
                "color": color,
                "visible": True,
            }
        )
        self._refresh_visible_region_table()
        self.viewer.canvas.update()
        self.statusBar().showMessage(f"Shown region: {region['label']}")

    def _refresh_visible_region_table(self):
        self.visible_region_table.blockSignals(True)
        self.visible_region_table.setRowCount(len(self.region_records))
        for row, record in enumerate(self.region_records):
            show_item = QTableWidgetItem()
            show_item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsUserCheckable | Qt.ItemIsSelectable)
            show_item.setCheckState(Qt.Checked if record["visible"] else Qt.Unchecked)
            self.visible_region_table.setItem(row, 0, show_item)

            color_item = QTableWidgetItem("")
            color_item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
            color_item.setBackground(QBrush(rgba_to_color(record["color"])))
            self.visible_region_table.setItem(row, 1, color_item)

            name_item = QTableWidgetItem(record["label"])
            name_item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
            self.visible_region_table.setItem(row, 2, name_item)
        self.visible_region_table.blockSignals(False)

    def on_region_item_changed(self, item: QTableWidgetItem):
        if item.column() != 0:
            return
        row = item.row()
        if not (0 <= row < len(self.region_records)):
            return

        record = self.region_records[row]
        visible = item.checkState() == Qt.Checked
        record["visible"] = visible
        mesh = self.region_meshes.get(record["id"])
        if mesh is not None:
            mesh.visible = visible
            self.viewer.canvas.update()

    def change_selected_region_color(self):
        row = self.visible_region_table.currentRow()
        if not (0 <= row < len(self.region_records)):
            return

        record = self.region_records[row]
        current = rgba_to_color(record["color"])
        chosen = QColorDialog.getColor(current, self, "Choose region color", QColorDialog.ShowAlphaChannel)
        if not chosen.isValid():
            return

        color = color_to_rgba(chosen)
        record["color"] = color
        mesh = self.region_meshes.get(record["id"])
        if mesh is not None:
            mesh.color = color
        self._refresh_visible_region_table()
        self.viewer.canvas.update()

    def remove_selected_region(self):
        row = self.visible_region_table.currentRow()
        if not (0 <= row < len(self.region_records)):
            return

        record = self.region_records.pop(row)
        mesh = self.region_meshes.pop(record["id"], None)
        if mesh is not None:
            mesh.parent = None
        self._refresh_visible_region_table()
        self.viewer.canvas.update()
        self.statusBar().showMessage(f"Removed region: {record['label']}")

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
        else:
            super().dragEnterEvent(event)

    def dropEvent(self, event):
        paths = [url.toLocalFile() for url in event.mimeData().urls() if url.isLocalFile()]
        self.load_swc_paths(paths)
        event.acceptProposedAction()


def main():
    QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
    QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps, True)
    app = QApplication(sys.argv)
    app.setApplicationName(APP_NAME)
    app.setOrganizationName(APP_ORG)
    if APP_ICON_PATH.exists():
        app.setWindowIcon(QIcon(str(APP_ICON_PATH)))

    splash = StartupSplash()
    splash.show()
    splash.raise_()
    splash.activateWindow()
    splash.set_progress(0.04, "Launching Neurite")

    startup_started = time.monotonic()
    window = ConnectomeViewerWindow(startup_callback=splash.set_progress)

    def finish_startup():
        splash.set_progress(1.0, "Ready")
        window.show()
        window.raise_()
        window.activateWindow()
        splash.close()

    elapsed_ms = int((time.monotonic() - startup_started) * 1000)
    QTimer.singleShot(max(0, MIN_SPLASH_MS - elapsed_ms), finish_startup)
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
