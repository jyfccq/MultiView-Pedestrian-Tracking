"""Main window: ties together all UI panels and business logic."""

import os
import cv2
import numpy as np
from pathlib import Path
from datetime import datetime

from PyQt5.QtWidgets import (
    QMainWindow, QWidget, QHBoxLayout, QVBoxLayout, QFrame, QSizePolicy, QListWidget,
    QFileDialog, QMenuBar, QMessageBox, QShortcut, QApplication, QLineEdit
)
from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtGui import QKeySequence, QColor

from app.config_loader import Config
from app.camera_confidence import adaptive_sources
from app.evaluation_widgets import Selector
from app.main_widgets import action_button, button, glyph, label, separator, stylesheet, u
from app.camera_grid import CameraGrid
from app.toggle_panel import TogglePanel
from app.playback_bar import PlaybackBar
from app.line_panel import LinePanel
from app.video_engine import VideoEngine, PlaybackThread
from app.mask_loader import MaskLoader, DetectionResult
from app.annotator import Annotation, AnnotationSaver
from app.localization import LocalizationEngine
from app.location_layer import LocationLayer
from app.dataset_manager import DatasetManager
from app.calibration_loader import CalibrationLoader
from app.utils import imread_safe, imwrite_safe


class MainWindow(QMainWindow):
    """Main application window."""

    def __init__(self):
        super().__init__()
        self.cfg = Config.instance()
        self.setWindowTitle(self.cfg.get("project", "title", default="Multiview v2"))
        area = self.screen().availableGeometry()
        self.resize(min(u(1440), area.width()-42), min(u(910), area.height()-60))

        # Dataset manager
        self.ds = DatasetManager.instance()
        datasets_yaml = Path(__file__).parent.parent / "datasets.yaml"
        if datasets_yaml.exists():
            self.ds.load(str(datasets_yaml))

        # Engines
        self.video_engine = VideoEngine()
        self.mask_loader = MaskLoader()
        self.localization = LocalizationEngine()
        self.playback_thread = None
        self._play_timer = QTimer(self)
        self._play_timer.timeout.connect(self._on_play_timer_tick)
        self._is_playing = False

        # State
        self._frame_paths: list[list[str]] = []  # [camera_idx][frame_idx] = filepath
        self._total_frames = 0
        self._current_index = 0
        self._play_frame_tracker = 0
        self._annotations: list[Annotation] = []
        self._redo_stack: list[Annotation] = []
        self._detection_frames: set = set()
        self._draw_mode = 0
        self._show_detections = False  # Only show boxes after Open Mask
        self._detection_source_label = "Mask R-CNN"
        self._play_speed = 1.0
        self._ground_dialog = None

        self._setup_ui()
        self._setup_toolbar()
        self._setup_menu()
        self._setup_shortcuts()
        self._connect_signals()
        # Activate Mid Line mode by default so canvas clicks work immediately
        self._on_mode_change(0)

        # Auto-load the first dataset (default to Terrace)
        if self.ds.dataset_names:
            # addItems already selected item zero before the signal was connected.
            self._on_dataset_changed(self._dataset_combo.currentIndex())

    # ─── UI Setup ────────────────────────────────────────────

    def _setup_ui(self):
        self.setWindowIcon(glyph("brand", "#68aaff"))
        central = QWidget()
        central.setObjectName("workspace")
        self.setCentralWidget(central)
        central.setStyleSheet(stylesheet())
        root = QVBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        head = QFrame()
        head.setObjectName("mainHeader")
        self.header = QHBoxLayout(head)
        self.header.setContentsMargins(u(18), u(11), u(18), u(11))
        self.header.setSpacing(u(10))
        logo = label("", "brand")
        logo.setFixedSize(u(38), u(38))
        logo.setAlignment(Qt.AlignCenter)
        logo.setPixmap(glyph("brand", "#ffffff").pixmap(u(28), u(28)))
        self.header.addWidget(logo)
        self.header.addWidget(label("多视角行人检测", "title"))
        self.header.addSpacing(u(10))
        self.header.addWidget(separator())
        self.nav = QMenuBar()
        self.nav.setNativeMenuBar(False)
        self.nav.setSizePolicy(QSizePolicy.Minimum, QSizePolicy.Fixed)
        self.header.addWidget(self.nav)
        self.header.addStretch()
        root.addWidget(head)

        tools = QFrame()
        tools.setObjectName("filters")
        self.tools = QHBoxLayout(tools)
        self.tools.setContentsMargins(u(18), u(10), u(18), u(10))
        self.tools.setSpacing(u(6))
        root.addWidget(tools)

        body = QHBoxLayout()
        body.setContentsMargins(u(14), u(12), u(14), u(12))
        body.setSpacing(u(12))
        root.addLayout(body, 1)
        self._left_layout = QVBoxLayout()
        self._left_layout.setContentsMargins(0, 0, 0, 0)
        self.camera_grid = CameraGrid()
        self._left_layout.addWidget(self.camera_grid, 1)
        body.addLayout(self._left_layout, 1)

        self.tools_panel = QWidget()
        self.tools_panel.setObjectName("sidebar")
        self._side_cards = []
        self._compact = None
        self.tools_panel.setFixedWidth(u(310))
        side = QVBoxLayout(self.tools_panel)
        side.setSpacing(u(9))
        side.setContentsMargins(0, 0, 0, 0)
        body.addWidget(self.tools_panel)

        def section(title, symbol, stretch=0):
            card = QFrame()
            card.setObjectName("panel")
            stack = QVBoxLayout(card)
            self._side_cards.append(stack)
            stack.setSpacing(u(8))
            stack.setContentsMargins(u(13), u(10), u(13), u(12))
            row = QHBoxLayout()
            row.setSpacing(u(7))
            art = label("")
            art.setPixmap(glyph(symbol, "#88baff").pixmap(u(19), u(19)))
            row.addWidget(art)
            row.addWidget(label(title, "section"))
            stack.addLayout(row)
            side.addWidget(card, stretch)
            return row, stack

        title, panel = section("俯视投影", "map", 3)
        title.addStretch()
        self.map_name = label("", "muted")
        title.addWidget(self.map_name)
        self.foot_layer = LocationLayer(self, title)
        self.foot_layer.tracking.toggle.toggled.connect(self._sync_image_speed)
        self._right_layout = QVBoxLayout()
        self._right_layout.setContentsMargins(0, 0, 0, 0)
        self._right_layout.addWidget(self.camera_grid.top_canvas)
        self.map_content = QVBoxLayout()
        self.map_content.setSpacing(u(5))
        self.map_content.addLayout(self._right_layout, 1)
        self.map_content.addWidget(self.foot_layer.controls)
        panel.addLayout(self.map_content, 1)

        title, panel = section("标注工具", "pen")
        title.addStretch()
        title.addWidget(button(" 多视角定位", self._on_full_localization, "target",
                               "把当前标注投影到俯视图和各相机画面", "locate", "#89bfff"))
        self.line_panel = LinePanel()
        panel.addWidget(self.line_panel)

        title, panel = section("本帧标注", "list", 2)
        self.ann_count = label("0", "count")
        title.addWidget(self.ann_count)
        title.addStretch()
        title.addWidget(button("", self._undo_last_annotation, "undo", "撤销 (Ctrl+Z)", "quiet"))
        title.addWidget(button("", self._redo_last_annotation, "redo", "重做 (Ctrl+Y)", "quiet"))
        self._ann_list = QListWidget()
        self._ann_list.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        self._ann_list.setMinimumHeight(u(41))
        self._ann_list.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.ann_empty = label("当前帧暂无标注", "empty")
        self.ann_empty.setAlignment(Qt.AlignCenter)
        self.ann_empty.setMinimumHeight(u(41))
        panel.addWidget(self._ann_list, 1)
        panel.addWidget(self.ann_empty, 1)
        self._ann_list.hide()
        save_row = QHBoxLayout()
        save_row.setSpacing(u(8))
        save_row.addWidget(button(" 载入标注", self._open_annotation, "folder", "载入标注 (Ctrl+L)"), 1)
        save_row.addWidget(button(" 保存标注", self._save_annotation, "save", "保存标注 (Ctrl+S)",
                                  "save", "#ffffff"), 1)
        panel.addLayout(save_row)
        self.playback_bar = PlaybackBar(0)
        self.playback_bar.prev_frame.connect(self._prev_frame)
        self.playback_bar.next_frame.connect(self._next_frame)
        root.addWidget(self.playback_bar)
        self.statusBar().setSizeGripEnabled(False)
        self.statusBar().setStyleSheet(
            f"QStatusBar {{background:#0e1624;color:#9cb0ca;font-size:{u(12)}px;"
            f"padding:0 {u(12)}px;border:0;}} QStatusBar::item {{border:0;}}")
        self.source_status = label("")
        self.source_status.setContentsMargins(0, 0, u(10), 0)
        self.source_status.setStyleSheet(f"color:#98b0ce; font-size:{u(12)}px;")
        self.statusBar().addPermanentWidget(self.source_status)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if not hasattr(self, "_side_cards"):
            return
        compact = self.height() < u(775)
        if compact != self._compact:
            self._compact = compact
            self.map_content.setDirection(QHBoxLayout.LeftToRight if compact else QVBoxLayout.TopToBottom)
            self.foot_layer.set_compact(compact)
            for stack in self._side_cards:
                stack.setSpacing(u(5 if compact else 8))
                stack.setContentsMargins(u(12), u(5 if compact else 10), u(12), u(6 if compact else 12))
            self.tools_panel.layout().setSpacing(u(6 if compact else 9))
            self.line_panel.layout().setSpacing(u(4 if compact else 6))
            self.tools_panel.setStyleSheet(
                f"QWidget#sidebar QPushButton#mode {{min-height:{u(21)}px; padding:{u(2)}px {u(8)}px;}}"
                if compact else "")

    def _setup_toolbar(self):
        self.video_action = action_button(
            self, self.header, "导入视频检测", self._open_video_detection, "film", "#ffffff",
            "选择本地视频并保存检测结果 (Ctrl+I)", "Ctrl+I")
        self.camera_action = action_button(
            self, self.header, "摄像头检测", self._open_camera_detection, "camera", "#67e6cb",
            "进入摄像头设置，手动开始检测 (Ctrl+Shift+I)", "Ctrl+Shift+I")
        self.eval_action = action_button(
            self, self.header, "检测评估", self._open_evaluation, "chart", "#bfa7ff",
            "对比 YOLO 640、YOLO 1280 及 Wildtrack 的 Mask R-CNN 检测结果")
        self.ground_action = action_button(
            self, self.header, "地面占据图", self._open_ground, "map", "#68dcd4",
            "查看 Wildtrack 或 MultiviewX 的多视角融合与跟踪 (Ctrl+Shift+G)", "Ctrl+Shift+G")
        self.ground_btn = self.header.itemAt(self.header.count() - 1).widget()

        bar = self.tools
        bar.addWidget(label("数据集", "muted"))
        self._dataset_combo = Selector()
        self._dataset_combo.setFixedWidth(u(132))
        self._dataset_combo.addItems(self.ds.dataset_names)
        self._dataset_combo.currentIndexChanged.connect(self._on_dataset_changed)
        bar.addWidget(self._dataset_combo)
        bar.addSpacing(u(3))
        bar.addWidget(label("检测源", "muted"))
        self._detection_combo = Selector()
        self._detection_combo.setFixedWidth(u(158))
        self._detection_combo.setToolTip("切换当前帧的检测结果")
        self._detection_combo.currentIndexChanged.connect(self._on_detection_source_changed)
        bar.addWidget(self._detection_combo)
        self.load_btn = button(" 显示检测框", self._toggle_boxes, "eye", "显示或隐藏当前检测结果", "boxes")
        self.load_btn.setCheckable(True)
        bar.addWidget(self.load_btn)
        bar.addSpacing(u(5))
        bar.addWidget(separator())
        bar.addSpacing(u(4))
        self.toggle_panel = TogglePanel(self.cfg.camera_count)
        bar.addWidget(self.toggle_panel)
        bar.addStretch()
        bar.addWidget(button("", self._zoom_out, "minus", "缩小", "iconBtn"))
        bar.addWidget(button("", self._zoom_original, "fit", "适应窗口", "iconBtn"))
        bar.addWidget(button("", self._zoom_in, "plus", "放大", "iconBtn"))
        bar.addWidget(separator())
        bar.addWidget(button(" 截图", self._take_screenshot, "shot", "保存主窗口截图"))

    def _toggle_boxes(self):
        if not self.load_btn.isChecked():
            self.foot_layer.stop()
            self._show_detections = False
            for canvas in self.camera_grid.camera_canvases():
                canvas._clear_overlays()
            self._update_counts()
            self.statusBar().showMessage("已隐藏检测框")
        else:
            self._load_detection_source(preserve_frame=True)
            self._update_counts()

    def _update_counts(self):
        enabled = self._show_detections and self.mask_loader._loaded
        self.load_btn.setChecked(enabled)
        self.load_btn.setText(" 隐藏检测框" if enabled else " 显示检测框")
        for c in self.camera_grid.camera_canvases():
            c.display_counts = enabled
            c.viewport().update()
        if enabled:
            count = sum(len(c._boxes) for c in self.camera_grid.camera_canvases())
            text = f"{self._detection_source_label}   ·   各视角共 {count:,} 框"
            if self.foot_layer.toggle.isChecked():
                text += "   ·   " + self.foot_layer.summary()
            self.source_status.setText(text)
        else:
            self.source_status.setText("检测框未显示")


    def _setup_menu(self):
        menubar = self.nav

        # ── File ──
        file_menu = menubar.addMenu("文件")
        file_menu.addAction(self.video_action)
        file_menu.addAction(self.camera_action)
        file_menu.addAction("打开 Terrace 视频", self._open_videos, QKeySequence("Ctrl+O"))
        file_menu.addAction("加载检测框", self._open_mask, QKeySequence("Ctrl+M"))
        file_menu.addAction("重新加载检测结果", self._open_mask)
        file_menu.addSeparator()
        file_menu.addAction("更改标注保存目录", self._change_save_dir, QKeySequence("Ctrl+R"))
        file_menu.addAction("保存标注", self._save_annotation, QKeySequence("Ctrl+S"))
        file_menu.addAction("打开标注", self._open_annotation, QKeySequence("Ctrl+L"))
        # Auto-save toggle
        self._auto_save_action = file_menu.addAction("切换帧时自动保存")
        self._auto_save_action.setCheckable(True)
        self._auto_save_action.setChecked(False)
        file_menu.addSeparator()
        file_menu.addAction("重置标注", self._reset_all)
        file_menu.addSeparator()
        file_menu.addAction("退出", self.close, QKeySequence("Ctrl+Q"))

        # ── Edit ──
        edit_menu = menubar.addMenu("编辑")
        edit_menu.addAction("撤销", self._undo_last_annotation, QKeySequence("Ctrl+Z"))
        edit_menu.addAction("重做", self._redo_last_annotation, QKeySequence("Ctrl+Y"))
        edit_menu.addSeparator()
        edit_menu.addAction("删除最后一条标注", self._delete_selected)

        # ── View ──
        view_menu = menubar.addMenu("视图")
        view_menu.addAction(self.eval_action)
        view_menu.addAction(self.ground_action)
        view_menu.addSeparator()
        view_menu.addAction("隐藏全部叠加内容", self._hide_all_overlays)
        view_menu.addAction("显示全部叠加内容", self._show_all_overlays)
        view_menu.addSeparator()
        view_menu.addAction("放大", self._zoom_in, QKeySequence("Ctrl++"))
        view_menu.addAction("缩小", self._zoom_out, QKeySequence("Ctrl+-"))
        view_menu.addAction("适应窗口", self._zoom_original, QKeySequence("Ctrl+="))

        # ── Help ──
        help_menu = menubar.addMenu("帮助")
        help_menu.addAction("关于", self._show_about)
        self.nav.setFixedWidth(self.nav.sizeHint().width() + u(16))

    def _setup_shortcuts(self):
        # Keyboard 1-6 for camera toggle
        for i in range(self.cfg.camera_count):
            sc = QShortcut(QKeySequence(str(i + 1)), self)
            sc.setContext(Qt.WindowShortcut)
            sc.activated.connect(lambda idx=i: self._on_camera_shortcut(idx))
        # A/D for prev/next frame
        for key, method in [("A", self._prev_frame), ("D", self._next_frame)]:
            sc = QShortcut(QKeySequence(key), self)
            sc.setContext(Qt.WindowShortcut)
            sc.activated.connect(method)

    def _connect_signals(self):
        # Toggle panel
        self.toggle_panel.view_toggled.connect(self._on_view_toggle)

        # Playback bar
        self.playback_bar.play_clicked.connect(self._on_play_pause)
        self.playback_bar.slider_dragged.connect(self._on_slider_drag)
        self.playback_bar.slider_changed.connect(self._on_slider)
        self.playback_bar.jump_requested.connect(self._jump_to_frame)
        self.playback_bar.prev_person.connect(self._prev_person_frame)
        self.playback_bar.next_person.connect(self._next_person_frame)
        self.playback_bar.speed_changed.connect(self._on_speed_change)

        # Line panel
        self.line_panel.mode_changed.connect(self._on_mode_change)

        # Canvas clicks (detection box click)
        for c in self.camera_grid.camera_canvases():
            c.mouse_clicked.connect(self._on_canvas_click)
            c.box_drawn.connect(self._on_box_drawn)
            c.line_drawn.connect(self._on_line_drawn)

    # ─── Data Loading ────────────────────────────────────────

    def _open_camera_detection(self):
        self._open_video_detection(camera=True)

    def _open_video_detection(self, checked=False, *, camera=False):
        from app.video_dialog import VideoDialog
        if self._is_playing or (self.playback_thread and self.playback_thread.isRunning()):
            self._on_play_pause()
        self._video_dialog = VideoDialog(self)
        if camera:
            self._video_dialog.input_mode.setCurrentIndex(1)
        self._video_dialog.open()

    def _open_evaluation(self):
        """Inspect both saved detection sources without changing annotations or frames."""
        from app.evaluation_dialog import EvaluationDialog
        if self._is_playing or (self.playback_thread and self.playback_thread.isRunning()):
            self._on_play_pause()
        self._evaluation = EvaluationDialog(self)
        self._evaluation.open()

    def _open_ground(self):
        """Open the ground experiment for the selected synchronized dataset."""
        if self.ds.current_name not in ("Wildtrack", "MultiviewX"):
            QMessageBox.information(self, "地面占据图",
                                    "请先在左上角选择 Wildtrack 或 MultiviewX。\n"
                                    "地面占据图使用对应数据集的多路画面和标定。")
            return
        if self._ground_dialog is not None:
            self._ground_dialog.raise_()
            self._ground_dialog.activateWindow()
            return
        if self._is_playing:
            self._on_play_pause()
        try:
            from app.ground_dialog import GroundDialog
            dialog = GroundDialog(self, self.ds.current_cfg, self._get_current_frame_num())
        except Exception as exc:
            QMessageBox.warning(self, "无法打开地面占据图", str(exc))
            return
        self._ground_dialog = dialog
        dialog.setAttribute(Qt.WA_DeleteOnClose)
        dialog.finished.connect(lambda: setattr(self, "_ground_dialog", None))
        dialog.open()

    def _refresh_detection_sources(self):
        """Populate detection choices for the active dataset."""
        cfg = self.ds.current_cfg or {}
        sources = cfg.get("detection_sources", [])
        if not sources:
            sources = [{"label": "Mask R-CNN", "kind": "mask"}]
            yolo_file = cfg.get("yolo_detection_file", "")
            if yolo_file:
                sources.append(
                    {"label": "YOLO 640", "kind": "yolo", "file": yolo_file}
                )

        sources = sources + adaptive_sources(cfg)
        self._detection_combo.blockSignals(True)
        self._detection_combo.clear()
        for source in sources:
            label = source.get("label", "Detection")
            result_file = source.get("file", "")
            is_missing = (
                source.get("kind") == "yolo"
                and result_file
                and not os.path.exists(result_file)
            )
            display_label = f"{label} (缺失)" if is_missing else label
            self._detection_combo.addItem(display_label, source)
            if "camera_profile" in source:
                levels = source["camera_profile"]["thresholds"]
                tip = "YOLO" + label + "    " + "  ".join(
                    f"C{i+1} ≥ {score:.2f}" for i, score in enumerate(levels))
                self._detection_combo.setItemData(self._detection_combo.count()-1, tip, Qt.ToolTipRole)
            if is_missing:
                model = self._detection_combo.model()
                item = model.item(self._detection_combo.count() - 1)
                item.setEnabled(False)
        self._detection_combo.blockSignals(False)

        if self._detection_combo.count():
            self._detection_combo.setCurrentIndex(0)
            self._apply_detection_source(0)

    def _apply_detection_source(self, index: int):
        """Update detection-source state from the combo box."""
        if index < 0:
            return
        source = self._detection_combo.itemData(index) or {}
        kind = source.get("kind", "mask")
        self._detection_source_label = source.get("label", "Detection")
        self.ds.set_detection_source(kind)

    def _on_detection_source_changed(self, index: int):
        """Reload the current frame when the detection source changes."""
        if index < 0:
            return
        self._apply_detection_source(index)
        self._load_detection_source(preserve_frame=True)

    # ─── Dataset Switching ───────────────────────────────────

    def _on_dataset_changed(self, index: int):
        """Handle dataset dropdown selection."""
        if index < 0 or index >= len(self.ds.dataset_names):
            return
        name = self.ds.dataset_names[index]

        # Stop any ongoing playback
        self._play_timer.stop()
        self._is_playing = False
        if self.playback_thread and self.playback_thread.isRunning():
            self.playback_thread.stop()
            self.playback_thread.wait(1000)
            self.playback_thread = None
        self.playback_bar.set_playing(False)

        self.statusBar().showMessage(f"正在载入 {name}…")
        QApplication.processEvents()

        # Clear existing overlays and annotations
        self._annotations.clear()
        self._redo_stack.clear()
        self._prev_frame_num = None
        self._ann_list.clear()
        for c in self.camera_grid.all_canvases():
            c.clear_overlays()

        # Switch dataset
        if not self.ds.switch_dataset(name):
            self.statusBar().showMessage(f"无法载入 {name}")
            return

        self.foot_layer.reset_dataset(name)
        # Sync to local state
        self._sync_from_dataset()
        self._refresh_detection_sources()

        # Reload camera parameters
        self._load_camera_params()

        # Reload detection data
        self._show_detections = False
        self._detection_frames = set()
        self.mask_loader.reset()

        # Rebuild camera grid for the new camera count
        self._rebuild_camera_grid()
        self._reconnect_canvas_signals()
        self.toggle_panel.update_count(self.ds.current_cfg.get("cameras", 4))

        # Update playback bar
        self._current_index = 0
        self.playback_bar.set_total(self._total_frames)
        self.playback_bar.set_current(1)

        # Load first frame
        self._load_current_frame()

        # Update window title
        cfg = self.ds.current_cfg
        self.map_name.setText(name)
        self.setWindowTitle(f"URP 多视角行人检测   ·   {name}   ·   {cfg['cameras']} 路相机")
        self.statusBar().showMessage(f"已载入 {name}   ·   {cfg['cameras']} 路相机   ·   {self._total_frames:,} 帧")

    def _sync_from_dataset(self):
        """Copy dataset state into local variables used by existing code."""
        self._frame_paths = self.ds.frame_paths
        self._total_frames = self.ds.total_frames

    def _load_camera_params(self):
        """Load camera calibration for the current dataset."""
        self.localization.cameras.clear()
        cfg = self.ds.current_cfg
        if cfg is None:
            return
        fmt = cfg.get("param_format", "")
        if fmt == "terrace":
            param_file = cfg.get("param_file", "")
            if os.path.exists(param_file):
                self.localization.load_from_parameter_file(param_file)
        elif fmt == "opencv_xml":
            ext_dir = cfg.get("extrinsic_dir", "")
            int_dir = cfg.get("intrinsic_dir", "")
            cam_count = cfg.get("cameras", 6)
            if os.path.isdir(ext_dir) and os.path.isdir(int_dir):
                cameras = CalibrationLoader.load_opencv_xml(
                    ext_dir, int_dir, cam_count, use_fy=cfg.get('name') == 'Wildtrack')
                # Apply camera remap to calibration list
                remap = cfg.get("camera_remap", None)
                if remap and len(remap) == cam_count:
                    cameras = [cameras[remap[i]] if remap[i] < len(cameras)
                               else cameras[i] for i in range(cam_count)]
                self.localization.cameras = cameras
        # Set frame scale and top-view params for this dataset
        self.localization.frame_scale = cfg.get("frame_scale", 1.0)
        self.localization.scale_for_camera = cfg.get("top_scale", 30.0)
        self.localization.shift = cfg.get("top_shift", 250.0)

    def _rebuild_camera_grid(self):
        """Replace the camera grid widget with one matching the new camera count."""
        cfg = self.ds.current_cfg
        if cfg is None:
            return
        cam_count = cfg.get("cameras", 4)

        # Temporarily change config's camera count for CameraGrid constructor
        old_count = self.cfg.get("cameras", "count", default=4)
        self.cfg._data["cameras"]["count"] = cam_count

        # Remove old grid from left layout
        self.camera_grid.hide()
        self._left_layout.removeWidget(self.camera_grid)
        self.camera_grid.deleteLater()

        # Remove old top_canvas from right layout
        old_top = self._right_layout.takeAt(0)
        if old_top and old_top.widget():
            old_top.widget().hide()
            old_top.widget().deleteLater()

        # Create new grid
        self.camera_grid = CameraGrid()
        self._left_layout.addWidget(self.camera_grid, 1)
        self._right_layout.insertWidget(0, self.camera_grid.top_canvas, 1)

        # Restore config
        self.cfg._data["cameras"]["count"] = old_count

    def _reconnect_canvas_signals(self):
        """Reconnect signals and re-apply draw mode for newly created canvases."""
        for c in self.camera_grid.camera_canvases():
            c.mouse_clicked.connect(self._on_canvas_click)
            c.box_drawn.connect(self._on_box_drawn)
            c.line_drawn.connect(self._on_line_drawn)
        # Re-apply current draw mode to new canvases
        self._on_mode_change(self._draw_mode)

    # ─── File → Open Videos ──────────────────────────────────

    def _open_videos(self):
        """Open Terrace videos: extract frames if needed, then load."""
        # Get Terrace dataset config
        cfg = self.ds.dataset_config("Terrace")
        if not cfg:
            QMessageBox.warning(self, "Error", "Terrace dataset not configured.")
            return

        image_dir = cfg.get("image_dir", "")
        ext = cfg.get("image_ext", ".bmp")
        video_dir = cfg.get("video_dir", "")

        # Check if frames already exist
        has_frames = False
        if os.path.isdir(image_dir):
            subdirs = [d for d in os.listdir(image_dir)
                       if os.path.isdir(os.path.join(image_dir, d))]
            if subdirs:
                has_frames = True

        # Extract frames if needed
        if not has_frames and video_dir:
            os.makedirs(image_dir, exist_ok=True)
            self.statusBar().showMessage("正在提取视频帧…")
            QApplication.processEvents()
            self.video_engine.extract_frames(image_dir, frame_offset=0)
            self.statusBar().showMessage("已完成提取，正在载入…")

        # Use the same switch path so the result files and calibration also change.
        idx = self._dataset_combo.findText("Terrace")
        if self._dataset_combo.currentIndex() == idx:
            self._on_dataset_changed(idx)
        else:
            self._dataset_combo.setCurrentIndex(idx)

        if self._total_frames == 0:
            QMessageBox.warning(self, "Error",
                "No frames found.\n\n"
                "Place .avi files in:\n" + str(video_dir))
            return

    def _load_current_frame(self):
        """Load frame at _current_index into all canvases."""
        if not self._frame_paths or self._current_index >= self._total_frames:
            return

        # Auto-save annotations from previous frame (if toggle is on)
        if self._annotations and self._auto_save_action.isChecked():
            self._save_annotation()

        for i, paths in enumerate(self._frame_paths):
            if i >= self.cfg.camera_count:
                break
            canvas = self.camera_grid.canvas(i + 1)
            if canvas and self._current_index < len(paths):
                canvas.load_file(paths[self._current_index])

        # Load top view from current dataset
        top_path = self.ds.current_cfg.get("top_image", "") if self.ds.current_cfg else ""
        if top_path and os.path.exists(top_path):
            top_img = imread_safe(top_path)
            if top_img is not None:
                self.camera_grid.top_canvas.load_image(top_img)

        self.playback_bar.set_current(self._current_index + 1)
        self.playback_bar.set_frame_info(self._get_current_frame_num())

        # Always clear all overlays before loading new frame
        fn = self._get_current_frame_num()
        for c in self.camera_grid.all_canvases():
            c.clear_overlays()
        self._draw_camera_positions()

        self._refresh_boxes(fn)
        self.statusBar().showMessage(f"{self.ds.current_name}   ·   原始帧号 {fn}   ·   {self._total_frames:,} 帧")
        # Clear annotations for new frame (after auto-saving old frame)
        if not hasattr(self, '_prev_frame_num') or self._prev_frame_num != fn:
            self._annotations.clear()
            self._redo_stack.clear()
            self._prev_frame_num = fn
            # Auto-load saved annotations for this frame if they exist
            self._auto_load_annotation(fn)
        # Safety: if no annotations loaded, ensure user items are clear
        if not self._annotations:
            for c in self.camera_grid.camera_canvases():
                c._clear_user_items()
        self._update_ann_list()

    def _refresh_boxes(self, frame_num):
        """Keep the badge and the boxes on the same frame, including while scrubbing."""
        if self._show_detections and self.mask_loader._loaded:
            boxes = {}
            for det in self.mask_loader.get_detections(frame_num):
                key = self.ds.get_detection_canvas(det.camera)
                boxes.setdefault(key, []).append(det.rect)
            for c in self.camera_grid.camera_canvases():
                c.draw_boxes(boxes.get(c.camera_id, []))
            self.foot_layer.refresh(frame_num)
        self._update_counts()

    def _get_current_frame_num(self) -> int:
        """Get frame number from current file path (delegates to DatasetManager)."""
        if self._current_index < self._total_frames:
            return self.ds.get_frame_num(self._current_index)
        return 0

    # ─── File → Open Mask ────────────────────────────────────

    def _open_mask(self, checked: bool = False):
        """Load the selected detection source for the current dataset."""
        self._load_detection_source(preserve_frame=False)

    def _detection_error(self, message):
        self.foot_layer.stop()
        self._show_detections = False
        self.mask_loader.reset()
        self._detection_frames = set()
        for canvas in self.camera_grid.camera_canvases():
            canvas._clear_overlays()
        self._update_counts()
        self.statusBar().showMessage(message.replace("\n", " "))
        QMessageBox.warning(self, "无法载入检测结果", message)

    def _load_boxes_file(self, path, **options):
        if not path or not os.path.isfile(path):
            self._detection_error(f"未找到检测结果文件\n{path}")
            return False
        try:
            self.mask_loader.load_terrace(path, **options)
            return True
        except (OSError, ValueError, IndexError, OverflowError) as exc:
            self._detection_error(f"读取检测文件失败，{exc}")
            return False

    def _load_detection_source(self, preserve_frame: bool):
        """Load detections, optionally keeping the current frame position."""
        cfg = self.ds.current_cfg
        if cfg is None:
            self.statusBar().showMessage("未加载数据集")
            return

        self.statusBar().showMessage("正在加载检测结果…")
        source = self._detection_combo.currentData() or {}
        source_kind = source.get("kind", "mask")

        if source_kind == "yolo":
            yolo_file = source.get("file") or cfg.get("yolo_detection_file", "")
            if not self._load_boxes_file(yolo_file, is_yolo=True,
                                         camera_profile=source.get("camera_profile")):
                return
        else:
            det_fmt = cfg.get("detection_format", "terrace")
            det_file = cfg.get("detection_file", "")
            ann_dir = cfg.get("annotation_dir", "")
            if det_fmt == "terrace":
                if not self._load_boxes_file(det_file, frame_offset=cfg.get("mask_frame_offset", 0)):
                    return
            elif det_fmt == "multiviewx_json":
                self.mask_loader.load_multiviewx_json(ann_dir, cfg.get("cameras", 6))

        self._detection_frames = self.mask_loader.all_frames
        self._show_detections = True

        # Auto-jump to the first frame that has detections
        if self._detection_frames and not preserve_frame:
            first_fn = min(self._detection_frames)
            idx = self.ds.find_index_for_frame(first_fn)
            if idx < self._total_frames:
                self._current_index = idx

        if preserve_frame:
            self._refresh_boxes(self._get_current_frame_num())
        else:
            self._load_current_frame()
        fn = self._get_current_frame_num()
        self.statusBar().showMessage(
            f"{self._detection_source_label}   ·   {len(self._detection_frames):,} 帧有检测框   ·   当前帧号 {fn}")

    def _auto_load_annotation(self, frame_num: int):
        """Auto-load saved annotations for a frame if they exist."""
        cfg = self.ds.current_cfg
        save_dir = cfg.get("output_dir", self.cfg.output_dir) if cfg else self.cfg.output_dir
        txt_path = os.path.join(save_dir, f"annot_{frame_num}.txt")
        if not os.path.exists(txt_path):
            return
        # Load from TXT
        try:
            with open(txt_path, "r") as f:
                lines = f.readlines()
            for line in lines:
                parts = line.strip().split()
                if len(parts) < 6:
                    continue
                fn_load = int(float(parts[0]))
                cam_load = int(float(parts[1]))
                atype = parts[2] if parts[2] in ("drawn_box", "drawn_line") else "detection"
                if atype == "drawn_box" and len(parts) >= 9:
                    x1, y1, x2, y2 = float(parts[3]), float(parts[4]), float(parts[5]), float(parts[6])
                    topx = float(parts[7]) if len(parts) >= 8 else 0
                    topy = float(parts[8]) if len(parts) >= 9 else 0
                    ann = Annotation(frame=fn_load, camera=cam_load, type="drawn_box",
                                     drawn_box=(x1, y1, x2, y2), top_xy=(topx, topy))
                    self._annotations.append(ann)
                elif atype == "drawn_line" and len(parts) >= 9:
                    x1, y1, x2, y2 = float(parts[3]), float(parts[4]), float(parts[5]), float(parts[6])
                    topx = float(parts[7]) if len(parts) >= 8 else 0
                    topy = float(parts[8]) if len(parts) >= 9 else 0
                    ann = Annotation(frame=fn_load, camera=cam_load, type="drawn_line",
                                     drawn_line=(x1, y1, x2, y2), top_xy=(topx, topy))
                    self._annotations.append(ann)
                elif len(parts) >= 10:
                    box = (float(parts[2]), float(parts[3]), float(parts[4]), float(parts[5]))
                    slope = float(parts[6])
                    inter = float(parts[7])
                    hx, hy = float(parts[8]), float(parts[9])
                    ann = Annotation(frame=fn_load, camera=cam_load + 1, box=box,
                                     midline_slope=slope, midline_intercept=inter,
                                     head_point=(hx, hy), foot_point=(0, 0))
                    self._annotations.append(ann)
            if self._annotations:
                self._redraw_overlays()
                self._update_ann_list()
        except Exception:
            pass

    # ─── File → Save Annotation ──────────────────────────────

    def _save_annotation(self):
        cfg = self.ds.current_cfg
        save_dir = cfg.get("output_dir", self.cfg.output_dir) if cfg else self.cfg.output_dir
        os.makedirs(save_dir, exist_ok=True)
        fn = self._get_current_frame_num()
        xml_path = os.path.join(save_dir, f"annot_{fn}.xml")
        txt_path = os.path.join(save_dir, f"annot_{fn}.txt")
        AnnotationSaver.save_xml(self._annotations, xml_path)
        AnnotationSaver.save_txt(self._annotations, txt_path)
        self.statusBar().showMessage(f"标注已保存至 {xml_path}")

    def _change_save_dir(self):
        d = QFileDialog.getExistingDirectory(self, "选择保存目录")
        if d:
            self.cfg.get("paths")["output_dir"] = d
            self.statusBar().showMessage(f"保存目录已更改为 {d}")

    # ─── Canvas Click ─────────────────────────────────────────

    def _on_canvas_click(self, camera_id: int, x: float, y: float):
        """Handle click on a camera canvas."""
        canvas = self.camera_grid.canvas(camera_id)
        if not canvas:
            return

        fn = self._get_current_frame_num()
        dets = self.mask_loader.get_detections(fn)
        det_cam = self.ds.get_canvas_detection_cam(camera_id)
        camera_dets = [d for d in dets if d.camera == det_cam]

        self.statusBar().showMessage(f"相机 C{camera_id}   ·   帧号 {fn}   ·   坐标 ({x:.0f}, {y:.0f})")

        # Foot Point Manual (mode 5) works anywhere, not just on boxes
        if self._draw_mode == 5:
            self._handle_detection_click(canvas, None, camera_id, fn, click_x=x, click_y=y)
            return

        if not self._show_detections:
            self.statusBar().showMessage("请先显示检测框，或选择手动标注工具")
            return
        # Find which detection box was clicked
        for det in camera_dets:
            box = det.rect
            if box[1] <= x <= box[3] and box[0] <= y <= box[2]:
                self._handle_detection_click(canvas, det, camera_id, fn)
                return
        self.statusBar().showMessage(f"相机 C{camera_id}   ·   点击位置没有检测框")

    def _handle_detection_click(self, canvas, det, camera_id: int, frame_num: int, click_x=0, click_y=0):
        """Handle clicking on a detection box — draws on ALL canvases like old version."""
        if det is None:
            # Free click mode (Foot Point) — project to all views
            src_idx = camera_id - 1
            canvas.draw_point(click_x, click_y, 5, QColor(255, 0, 255))
            tx, ty = self.localization.project_to_top(src_idx, (click_x, click_y))
            self.camera_grid.top_canvas.draw_point(tx, ty, 6, QColor(255, 0, 255))
            for i, c in enumerate(self.camera_grid.camera_canvases()):
                if i != src_idx:
                    ix, iy = self.localization.world_to_image(i, tx, ty, 0)
                    if ix and iy:
                        c.draw_point(ix, iy, 3, QColor(255, 0, 255))
            self._annotations.append(Annotation(
                frame=frame_num, camera=camera_id,
                foot_point=(click_x, click_y), top_xy=(tx, ty)))
            self._update_ann_list()
            return

        box = det.rect
        x_center = (box[1] + box[3]) / 2
        box_h = box[2] - box[0]
        h = box_h / 10
        foot_y = box[2]
        foot_x = x_center

        src_cam_idx = camera_id - 1
        Z = 0

        # Foot point (box bottom) → used for ALL projection (ground level Z=0)
        foot_proj_x, foot_proj_y = self.localization.project_to_top(src_cam_idx, (foot_x, foot_y))

        # Draw line on CLICKED canvas based on mode
        if self._draw_mode == 1:  # Epipolar Line
            head_x, head_y = det.head_x, det.head_y
            # Draw epipolar line through head point across full canvas width
            canvas.draw_line(0, head_y, 360, head_y, QColor(0, 255, 255))
            canvas.draw_point(head_x, head_y, 5, QColor(50, 255, 50))
            color = QColor(0, 255, 255)
        elif self._draw_mode == 0:  # Mid Line — short foot marker
            canvas.draw_line(foot_x, foot_y - h, foot_x, foot_y + h, QColor(255, 50, 50))
            color = QColor(255, 50, 50)
        elif self._draw_mode == 2:  # Least Square — tilted line from mask fit
            k, b_line = det.slope, det.intercept
            ly1, ly2 = foot_y - box_h, foot_y
            lx1, lx2 = k * ly1 + b_line, k * ly2 + b_line
            # Clip to image bounds (360x288)
            img_w, img_h = 360, 288
            if abs(lx1) > img_w * 5 or abs(lx2) > img_w * 5:
                # Extreme values — draw vertical at foot instead
                lx1 = lx2 = foot_x
            canvas.draw_line(lx1, ly1, lx2, ly2, QColor(255, 165, 0))
            color = QColor(255, 165, 0)
        else:  # Vanish — line from head to foot
            canvas.draw_line(det.head_x, det.head_y, foot_x, foot_y, QColor(255, 255, 0))
            color = QColor(255, 255, 0)

        # Draw foot point + head point on clicked canvas
        canvas.draw_point(foot_x, foot_y, 5, QColor(50, 50, 255))
        canvas.draw_point(det.head_x, det.head_y, 5, QColor(50, 255, 50))

        # Project FOOT to top view — draw point AND short line
        self.camera_grid.top_canvas.draw_point(foot_proj_x, foot_proj_y, 6, QColor(255, 0, 0))
        self.camera_grid.top_canvas.draw_line(
            foot_proj_x - 8, foot_proj_y, foot_proj_x + 8, foot_proj_y, QColor(255, 100, 100))

        # Project foot to ALL other camera canvases
        for i, c in enumerate(self.camera_grid.camera_canvases()):
            if i != src_cam_idx:
                ix, iy = self.localization.world_to_image(i, foot_proj_x, foot_proj_y, Z)
                if ix and iy:
                    c.draw_point(ix, iy, 4, QColor(255, 255, 0))

        self._annotations.append(Annotation(
            frame=frame_num, camera=camera_id, box=box,
            midline_slope=det.slope, midline_intercept=det.intercept,
            head_point=(det.head_x, det.head_y),
            foot_point=(foot_x, foot_y), top_xy=(foot_proj_x, foot_proj_y)))
        self._update_ann_list()

    # ─── Free-hand BBox Drawing ──────────────────────────────

    def _estimate_height(self, cam_idx: int, foot_x: float, foot_y: float,
                         head_x: float, head_y: float, max_h: float = 2500.0) -> float:
        """Estimate object height in world units.

        Given foot point at Z=0 giving world (Xw, Yw), find Z such that
        projecting (head_x, head_y) at height Z lands near (Xw, Yw).
        Uses binary search along the camera ray.
        """
        cam = self.localization.cameras[cam_idx]
        # World position of foot at Z=0
        Xw_foot, Yw_foot = self.localization.image_to_world(cam_idx, foot_x, foot_y, 0)

        lo, hi = 0.0, max_h
        for _ in range(25):
            mid = (lo + hi) / 2.0
            wx, wy = self.localization.image_to_world(cam_idx, head_x, head_y, mid)
            # Distance from foot world position
            d = ((wx - Xw_foot) ** 2 + (wy - Yw_foot) ** 2) ** 0.5
            # Check direction: sample a tiny step higher
            wx2, wy2 = self.localization.image_to_world(cam_idx, head_x, head_y, mid + 10.0)
            d2 = ((wx2 - Xw_foot) ** 2 + (wy2 - Yw_foot) ** 2) ** 0.5
            if d2 < d:
                lo = mid   # getting closer to foot → go higher
            else:
                hi = mid   # getting farther → go lower

        return (lo + hi) / 2.0

    def _on_box_drawn(self, camera_id: int, x1: float, y1: float, x2: float, y2: float):
        """Handle user-drawn bounding box: project with correct height to all views."""
        fn = self._get_current_frame_num()
        print(f"[DEBUG] box_drawn on frame={fn} cam={camera_id}")
        src_idx = camera_id - 1
        # Use closest valid localization camera if this one is beyond the loaded set
        loc_idx = min(src_idx, len(self.localization.cameras) - 1)
        if loc_idx < 0:
            self.statusBar().showMessage("未加载相机参数")
            return

        # ── 1. Estimate 3D position ──
        foot_cx = (x1 + x2) / 2.0
        foot_cy = y2  # bottom of box = ground
        head_cx = (x1 + x2) / 2.0
        head_cy = y1  # top of box

        # Foot world position at Z=0
        Xw_foot, Yw_foot = self.localization.image_to_world(loc_idx, foot_cx, foot_cy, 0)

        # Estimate object height
        obj_h = self._estimate_height(loc_idx, foot_cx, foot_cy, head_cx, head_cy)

        # Bottom corners at Z=0
        bl_wx, bl_wy = self.localization.image_to_world(loc_idx, x1, y2, 0)
        br_wx, br_wy = self.localization.image_to_world(loc_idx, x2, y2, 0)

        # ── 2. Project to top view ──
        tc = self.camera_grid.top_canvas
        bl_tx, bl_ty = self.localization.world_to_top(bl_wx, bl_wy)
        br_tx, br_ty = self.localization.world_to_top(br_wx, br_wy)
        color = QColor(0, 255, 0)
        tc.draw_line(bl_tx, bl_ty, br_tx, br_ty, color)          # bottom edge
        tc.draw_point(bl_tx, bl_ty, 3, color)
        tc.draw_point(br_tx, br_ty, 3, color)

        # ── 3. Project to all other camera views ──
        for i, c in enumerate(self.camera_grid.camera_canvases()):
            if i >= len(self.localization.cameras):
                continue  # no parameters for this camera
            if i == src_idx:
                continue  # skip source (already has the drawn box)

            # Project bottom corners at Z=0
            bl_ix, bl_iy = self.localization.world_to_image(i, bl_tx, bl_ty, 0)
            br_ix, br_iy = self.localization.world_to_image(i, br_tx, br_ty, 0)
            # Project top corners at Z = obj_h
            tl_ix, tl_iy = self.localization.world_to_image(i, bl_tx, bl_ty, obj_h)
            tr_ix, tr_iy = self.localization.world_to_image(i, br_tx, br_ty, obj_h)

            if all(v and v != 0 for v in [bl_ix, bl_iy, br_ix, br_iy,
                                           tl_ix, tl_iy, tr_ix, tr_iy]):
                pc = QColor(0, 200, 0)
                # Bottom edge
                c.draw_user_line(bl_ix, bl_iy, br_ix, br_iy, pc)
                # Top edge
                c.draw_user_line(tl_ix, tl_iy, tr_ix, tr_iy, pc)
                # Left / right verticals
                c.draw_user_line(bl_ix, bl_iy, tl_ix, tl_iy, pc)
                c.draw_user_line(br_ix, br_iy, tr_ix, tr_iy, pc)
                # Foot markers
                c.draw_point(bl_ix, bl_iy, 3, pc)
                c.draw_point(br_ix, br_iy, 3, pc)

        # ── 4. Save ──
        self._annotations.append(Annotation(
            frame=fn, camera=camera_id, type="drawn_box",
            drawn_box=(x1, y1, x2, y2),
            top_xy=(bl_tx, bl_ty)))
        self._update_ann_list()
        self.statusBar().showMessage(
            f"相机 C{camera_id}   ·   脚点 ({Xw_foot:.0f}, {Yw_foot:.0f})   ·   高度 {obj_h:.0f} mm")

    # ─── Free-hand Line Drawing ──────────────────────────────

    def _on_line_drawn(self, camera_id: int, x1: float, y1: float, x2: float, y2: float):
        """Handle user-drawn line: project endpoints to top view and all other cameras."""
        fn = self._get_current_frame_num()
        src_idx = camera_id - 1

        # Project both endpoints to top view
        tx1, ty1 = self.localization.project_to_top(src_idx, (x1, y1))
        tx2, ty2 = self.localization.project_to_top(src_idx, (x2, y2))

        # Draw line on top view
        tc = self.camera_grid.top_canvas
        color = QColor(255, 255, 0)
        tc.draw_line(tx1, ty1, tx2, ty2, color)
        tc.draw_point(tx1, ty1, 4, color)
        tc.draw_point(tx2, ty2, 4, color)

        # Project to all other camera views
        for i, c in enumerate(self.camera_grid.camera_canvases()):
            if i == src_idx:
                continue
            ix1, iy1 = self.localization.world_to_image(i, tx1, ty1, 0)
            ix2, iy2 = self.localization.world_to_image(i, tx2, ty2, 0)
            if ix1 and iy1 and ix2 and iy2:
                c.draw_user_line(ix1, iy1, ix2, iy2, QColor(200, 200, 0))
                c.draw_point(ix1, iy1, 3, QColor(200, 200, 0))
                c.draw_point(ix2, iy2, 3, QColor(200, 200, 0))

        # Save annotation
        self._annotations.append(Annotation(
            frame=fn, camera=camera_id, type="drawn_line",
            drawn_line=(x1, y1, x2, y2),
            top_xy=(tx1, ty1)))
        self._update_ann_list()
        self.statusBar().showMessage(f"已在 C{camera_id} 绘制线段")

    # ─── Mode Change ──────────────────────────────────────────

    def _on_mode_change(self, mode: int):
        self._draw_mode = mode
        # Map mode IDs to canvas draw mode strings
        mode_names = {
            0: "midline", 1: "midline", 2: "midline",
            3: "midline", 4: "midline", 5: "foot_point",
            6: "bbox", 7: "line",
        }
        for c in self.camera_grid.camera_canvases():
            c.set_draw_mode(mode_names.get(mode, "midline"))

    # ─── View Toggle ──────────────────────────────────────────

    def _on_view_toggle(self, idx: int):
        if idx >= self.toggle_panel.camera_count:
            return
        self.toggle_panel.mark(idx)
        if idx < 0:
            self.camera_grid.show_all_cameras()
        else:
            self.camera_grid.toggle_camera(idx)
        if self.foot_layer.toggle.isChecked():
            self.foot_layer.refresh(self._get_current_frame_num())
            self._update_counts()

    def _on_camera_shortcut(self, idx: int):
        focused = QApplication.focusWidget()
        if isinstance(focused, QLineEdit):
            return
        self._on_view_toggle(idx)

    # ─── Playback ─────────────────────────────────────────────

    def _image_interval(self):
        fps = self.cfg.get("video", "fps", default=10.0)
        if self.ds.current_name == "Wildtrack" and self.foot_layer.tracking.toggle.isChecked():
            # Source image numbers use a 10 Hz clock, with every fifth image provided.
            fps = 10.0 / self.ds.current_cfg["frame_step"]
        return max(1, round(1000.0 / (fps * self._play_speed)))

    def _sync_image_speed(self):
        if self._is_playing:
            self._play_timer.setInterval(self._image_interval())

    def _on_play_pause(self):
        """Start/stop playback (video-based or image-frame-based)."""
        cfg = self.ds.current_cfg
        ds_type = cfg.get("type", "video") if cfg else "video"

        # ── Image-folder playback (Wildtrack, MultiviewX) ──
        if ds_type == "image_folder":
            if self._is_playing:
                # Pause
                self._play_timer.stop()
                self._is_playing = False
                self.playback_bar.set_playing(False)
                self.statusBar().showMessage("已暂停")
            else:
                # Start playback
                if self._current_index >= self._total_frames - 1:
                    self._current_index = 0
                    self._load_current_frame()
                self._play_timer.start(self._image_interval())
                self._is_playing = True
                self.playback_bar.set_playing(True)
                self.statusBar().showMessage("正在播放…")
            return

        # ── Video playback (Terrace) ──
        if self.playback_thread is None:
            self.video_engine.discover_videos()
            if not self.video_engine.video_urls:
                self.statusBar().showMessage("未找到视频文件")
                return
            self.video_engine.open_captures()
            for i, cap in enumerate(self.video_engine.play_captures):
                if i < len(self.video_engine.video_urls):
                    cap.open(self.video_engine.video_urls[i])
            self.playback_thread = PlaybackThread(self.video_engine)
            self.playback_thread.frame_ready.connect(self._on_playback_frame)
            self._play_frame_tracker = self._current_index
            self.playback_thread.start()
            self.playback_bar.set_playing(True)
            self.statusBar().showMessage("正在播放…")
        elif self.playback_thread.isRunning():
            self.playback_thread.stop()
            self.playback_thread.wait(1000)
            self._current_index = self._play_frame_tracker
            self._load_current_frame()
            self.playback_bar.set_playing(False)
            self.statusBar().showMessage("已暂停")
        else:
            self._play_frame_tracker = self._current_index
            self.playback_thread.start()
            self.playback_bar.set_playing(True)
            self.statusBar().showMessage("正在播放…")

    def _on_speed_change(self, state: int):
        """Handle speed button toggle: 0=1x, 1=1.5x, 2=2x."""
        speeds = [1.0, 1.5, 2.0]
        self._play_speed = speeds[state]
        # Update running timer if playing
        self._sync_image_speed()
        self.statusBar().showMessage(f"播放速度 {self._play_speed} 倍")

    def _on_play_timer_tick(self):
        """Advance one frame during image-folder playback."""
        if self._current_index < self._total_frames - 1:
            self._current_index += 1
            self._load_current_frame()
            self.playback_bar.set_current(self._current_index + 1)
        else:
            self._play_timer.stop()
            self._is_playing = False
            self.playback_bar.set_playing(False)
            self.statusBar().showMessage("播放完毕")

    def _on_playback_frame(self, frames: list, index: int):
        """Handle a frame from the playback thread."""
        self._play_frame_tracker = max(0, index-1)
        for i, frame in enumerate(frames):
            if frame is not None and i < len(self.camera_grid.camera_canvases()):
                canvas = self.camera_grid.canvas(i + 1)
                if canvas:
                    canvas.load_image(frame)
        self.playback_bar.set_current(index)
        self.playback_bar.set_frame_info(self._play_frame_tracker)
        self._refresh_boxes(self._play_frame_tracker)

    def _on_slider_drag(self, value: int):
        """Preview the image and its detection overlay while dragging."""
        idx = value - 1
        if not (0 <= idx < self._total_frames):
            return
        self._current_index = idx
        if not self._frame_paths:
            return
        # Only load images, don't touch slider (user is dragging it)
        for i, paths in enumerate(self._frame_paths):
            if i >= len(self.camera_grid.camera_canvases()):
                break
            canvas = self.camera_grid.canvas(i + 1)
            if canvas and self._current_index < len(paths):
                canvas.load_file(paths[self._current_index])
        self.playback_bar.set_frame_info(self._get_current_frame_num())
        self.playback_bar.set_current(value)
        self._refresh_boxes(self._get_current_frame_num())
        self.statusBar().showMessage(f"原始帧号 {self._get_current_frame_num()}")

    def _on_slider(self, value: int):
        """Full frame load on slider release — includes detection boxes."""
        idx = value - 1
        if 0 <= idx < self._total_frames:
            self._current_index = idx
            self._load_current_frame()

    def _jump_to_frame(self, target: int):
        idx = self.ds.find_index_for_frame(target)
        if idx < self._total_frames:
            self._current_index = idx
            self._load_current_frame()

    def _prev_person_frame(self):
        if not self._detection_frames:
            self._load_detection_source(preserve_frame=True)
        fn = self._get_current_frame_num()
        frames = sorted(self._detection_frames)
        for f in reversed(frames):
            if f < fn:
                self._go_to_frame_num(f)
                return

    def _next_person_frame(self):
        if not self._detection_frames:
            self._load_detection_source(preserve_frame=True)
        fn = self._get_current_frame_num()
        frames = sorted(self._detection_frames)
        for f in frames:
            if f > fn:
                self._go_to_frame_num(f)
                return

    def _go_to_frame_num(self, frame_num: int):
        idx = self.ds.find_index_for_frame(frame_num)
        if idx < self._total_frames and self._current_index != idx:
            self._current_index = idx
            self._load_current_frame()

    # ─── Toolbar Actions ──────────────────────────────────────

    def _undo_last_annotation(self):
        """Undo the last annotation (line/point drawn)."""
        if self._annotations:
            removed = self._annotations.pop()
            self._redo_stack.append(removed)
            self._redraw_overlays()
            self._update_ann_list()
            self.statusBar().showMessage(f"已撤销第 {removed.frame} 帧 C{removed.camera} 的标注")

    def _redo_last_annotation(self):
        """Redo the last undone annotation."""
        if self._redo_stack:
            ann = self._redo_stack.pop()
            self._annotations.append(ann)
            self._update_ann_list()
            self._redraw_overlays()
            self.statusBar().showMessage(f"已恢复第 {ann.frame} 帧 C{ann.camera} 的标注")

    def _redraw_overlays(self):
        """Redraw all overlays from scratch based on current annotations."""
        for c in self.camera_grid.all_canvases():
            c.clear_lines_points()
            c._clear_user_items()
        # Redraw detection boxes (keep existing, they're fine)
        if self._show_detections and self.mask_loader._loaded:
            fn = self._get_current_frame_num()
            dets = self.mask_loader.get_detections(fn)
            from collections import defaultdict
            boxes_by_cam = defaultdict(list)
            for det in dets:
                canvas_id = self.ds.get_detection_canvas(det.camera)
                boxes_by_cam[canvas_id].append(det.rect)
            for cam_id, boxes in boxes_by_cam.items():
                canvas = self.camera_grid.canvas(cam_id)
                if canvas:
                    canvas.draw_boxes(boxes)
        # Redraw annotations
        from PyQt5.QtGui import QColor
        for ann in self._annotations:
            atype = getattr(ann, 'type', 'detection')
            # ── User-drawn box ──
            if atype == "drawn_box" and ann.drawn_box:
                x1, y1, x2, y2 = ann.drawn_box
                canvas = self.camera_grid.canvas(ann.camera)
                if canvas:
                    canvas.draw_user_box(x1, y1, x2, y2)
            # ── User-drawn line ──
            elif atype == "drawn_line" and ann.drawn_line:
                x1, y1, x2, y2 = ann.drawn_line
                canvas = self.camera_grid.canvas(ann.camera)
                if canvas:
                    canvas.draw_user_line(x1, y1, x2, y2)
            # ── Detection-based annotation ──
            elif ann.box:
                canvas = self.camera_grid.canvas(ann.camera)
                if canvas:
                    b = ann.box
                    x_center = (b[1] + b[3]) / 2
                    canvas.draw_line(x_center, b[0], x_center, ann.foot_point[1], QColor(255, 50, 50))
                    canvas.draw_point(ann.head_point[0], ann.head_point[1], 5, QColor(50, 255, 50))
                    canvas.draw_point(ann.foot_point[0], ann.foot_point[1], 5, QColor(50, 50, 255))
            if ann.top_xy != (0, 0):
                self.camera_grid.top_canvas.draw_point(ann.top_xy[0], ann.top_xy[1], 6, QColor(255, 50, 50))

    def _on_full_localization(self):
        """Project ALL current annotations to top view and all camera views."""
        if not self._annotations:
            self.statusBar().showMessage("请先添加标注再定位")
            return
        # Clear previous projections
        self.camera_grid.top_canvas.clear_lines_points()
        self.camera_grid.top_canvas._clear_user_items()
        for c in self.camera_grid.camera_canvases():
            c.clear_lines_points()
            c._clear_user_items()
        # Re-project all annotations
        for ann in self._annotations:
            atype = getattr(ann, 'type', 'detection')
            src_idx = ann.camera - 1
            if atype == "drawn_box" and ann.drawn_box:
                x1, y1, x2, y2 = ann.drawn_box
                loc_idx = min(src_idx, len(self.localization.cameras) - 1)
                if loc_idx < 0:
                    continue
                # Estimate 3D as in _on_box_drawn
                foot_cx = (x1 + x2) / 2.0
                foot_cy = y2
                head_cx = foot_cx
                head_cy = y1
                Xw_foot, Yw_foot = self.localization.image_to_world(loc_idx, foot_cx, foot_cy, 0)
                obj_h = self._estimate_height(loc_idx, foot_cx, foot_cy, head_cx, head_cy)
                bl_wx, bl_wy = self.localization.image_to_world(loc_idx, x1, y2, 0)
                br_wx, br_wy = self.localization.image_to_world(loc_idx, x2, y2, 0)
                bl_tx, bl_ty = self.localization.world_to_top(bl_wx, bl_wy)
                br_tx, br_ty = self.localization.world_to_top(br_wx, br_wy)
                tc = self.camera_grid.top_canvas
                color = QColor(0, 255, 0)
                tc.draw_line(bl_tx, bl_ty, br_tx, br_ty, color)
                tc.draw_point(bl_tx, bl_ty, 3, color)
                tc.draw_point(br_tx, br_ty, 3, color)
                for i, c in enumerate(self.camera_grid.camera_canvases()):
                    if i >= len(self.localization.cameras):
                        continue
                    if i == src_idx:
                        c.draw_user_box(x1, y1, x2, y2)
                        continue
                    bl_ix, bl_iy = self.localization.world_to_image(i, bl_tx, bl_ty, 0)
                    br_ix, br_iy = self.localization.world_to_image(i, br_tx, br_ty, 0)
                    tl_ix, tl_iy = self.localization.world_to_image(i, bl_tx, bl_ty, obj_h)
                    tr_ix, tr_iy = self.localization.world_to_image(i, br_tx, br_ty, obj_h)
                    if all(v and v != 0 for v in [bl_ix, bl_iy, br_ix, br_iy,
                                                   tl_ix, tl_iy, tr_ix, tr_iy]):
                        pc = QColor(0, 200, 0)
                        c.draw_user_line(bl_ix, bl_iy, br_ix, br_iy, pc)
                        c.draw_user_line(tl_ix, tl_iy, tr_ix, tr_iy, pc)
                        c.draw_user_line(bl_ix, bl_iy, tl_ix, tl_iy, pc)
                        c.draw_user_line(br_ix, br_iy, tr_ix, tr_iy, pc)
            elif atype == "drawn_line" and ann.drawn_line:
                x1, y1, x2, y2 = ann.drawn_line
                tx1, ty1 = self.localization.project_to_top(src_idx, (x1, y1))
                tx2, ty2 = self.localization.project_to_top(src_idx, (x2, y2))
                tc = self.camera_grid.top_canvas
                color = QColor(255, 255, 0)
                tc.draw_line(tx1, ty1, tx2, ty2, color)
                tc.draw_point(tx1, ty1, 4, color)
                tc.draw_point(tx2, ty2, 4, color)
                for i, c in enumerate(self.camera_grid.camera_canvases()):
                    if i == src_idx:
                        c.draw_user_line(x1, y1, x2, y2, color)
                    else:
                        ix1, iy1 = self.localization.world_to_image(i, tx1, ty1, 0)
                        ix2, iy2 = self.localization.world_to_image(i, tx2, ty2, 0)
                        if ix1 and iy1 and ix2 and iy2:
                            c.draw_user_line(ix1, iy1, ix2, iy2, QColor(200, 200, 0))
                            c.draw_point(ix1, iy1, 3, QColor(200, 200, 0))
                            c.draw_point(ix2, iy2, 3, QColor(200, 200, 0))
        # Also redraw detection-based annotations
        self._redraw_overlays()
        self._draw_camera_positions()
        n = len(self._annotations)
        self.statusBar().showMessage(f"已在各视角定位 {n} 条标注")

    def _draw_camera_positions(self):
        """Draw camera position triangles on top view (Terrace only)."""
        cfg = self.ds.current_cfg
        if cfg and cfg.get("param_format", "") != "terrace":
            return  # skip for Wildtrack/MultiviewX — different coordinate system
        tc = self.camera_grid.top_canvas
        cam_count = min(len(self.localization.cameras),
                        cfg.get("cameras", 4) if cfg else 4)
        for i in range(cam_count):
            # Camera world position projected to top view
            cam = self.localization.cameras[i]
            cx = cam.mCposx / self.localization.scale_for_camera + self.localization.shift
            cy = cam.mCposy / self.localization.scale_for_camera + self.localization.shift
            # Draw camera marker
            tc.draw_point(cx, cy, 8, QColor(0, 255, 255))
            tc.draw_line(cx - 6, cy, cx + 6, cy, QColor(0, 255, 255))
            tc.draw_line(cx, cy - 6, cx, cy + 6, QColor(0, 255, 255))

    def _open_annotation(self):
        """Load annotations from a saved XML or TXT file."""
        from PyQt5.QtWidgets import QFileDialog
        path, _ = QFileDialog.getOpenFileName(
            self, "打开标注", self.cfg.output_dir,
            "标注文件 (*.xml *.txt);;所有文件 (*)"
        )
        if not path:
            return
        # Simple TXT loader
        try:
            with open(path, "r") as f:
                lines = f.readlines()
            import re
            for line in lines:
                parts = line.strip().split()
                if len(parts) < 6:
                    continue
                fn = int(float(parts[0]))
                cam = int(float(parts[1]))
                # Check for new annotation types
                atype = parts[2] if parts[2] in ("drawn_box", "drawn_line") else "detection"
                if atype == "drawn_box":
                    # fn cam drawn_box x1 y1 x2 y2 topx topy (cam is 1-based)
                    x1, y1, x2, y2 = float(parts[3]), float(parts[4]), float(parts[5]), float(parts[6])
                    topx = float(parts[7]) if len(parts) >= 8 else 0
                    topy = float(parts[8]) if len(parts) >= 9 else 0
                    ann = Annotation(frame=fn, camera=cam, type="drawn_box",
                                     drawn_box=(x1, y1, x2, y2), top_xy=(topx, topy))
                    self._annotations.append(ann)
                elif atype == "drawn_line":
                    # fn cam drawn_line x1 y1 x2 y2 topx topy (cam is 1-based)
                    x1, y1, x2, y2 = float(parts[3]), float(parts[4]), float(parts[5]), float(parts[6])
                    topx = float(parts[7]) if len(parts) >= 8 else 0
                    topy = float(parts[8]) if len(parts) >= 9 else 0
                    ann = Annotation(frame=fn, camera=cam, type="drawn_line",
                                     drawn_line=(x1, y1, x2, y2), top_xy=(topx, topy))
                    self._annotations.append(ann)
                elif len(parts) >= 10:
                    # Legacy format
                    box = (float(parts[2]), float(parts[3]), float(parts[4]), float(parts[5]))
                    slope = float(parts[6])
                    inter = float(parts[7])
                    hx, hy = float(parts[8]), float(parts[9])
                    ann = Annotation(frame=fn, camera=cam + 1, box=box,
                                     midline_slope=slope, midline_intercept=inter,
                                     head_point=(hx, hy), foot_point=(0, 0))
                    self._annotations.append(ann)
            self._redraw_overlays()
            self._update_ann_list()
            self.statusBar().showMessage(f"已载入 {len(self._annotations)} 条标注   ·   {path}")
        except Exception as e:
            self.statusBar().showMessage(f"无法载入标注   ·   {e}")

    def _reset_all(self):
        """Clear all annotations and overlays."""
        self._annotations.clear()
        for c in self.camera_grid.all_canvases():
            c.clear_overlays()
        self._load_current_frame()
        self.statusBar().showMessage("已重置标注")

    def _delete_selected(self):
        """Delete last annotation (same as undo)."""
        self._undo_last_annotation()

    def _hide_all_overlays(self):
        """Hide all boxes, lines, and points."""
        self.foot_layer.stop()
        for c in self.camera_grid.all_canvases():
            c.clear_overlays()
        self._show_detections = False
        self._update_counts()
        self.statusBar().showMessage("已隐藏叠加内容")

    def _show_all_overlays(self):
        """Reload frame and redraw all boxes."""
        self._show_detections = self.mask_loader._loaded
        self._load_current_frame()
        self._redraw_overlays()
        self.statusBar().showMessage("已显示叠加内容")

    def _zoom_original(self):
        """Reset zoom to original size."""
        for c in self.camera_grid.all_canvases():
            c.fitInView(c._scene.sceneRect(), Qt.KeepAspectRatio)
            c._zoom = c.transform().m11()

    def _show_about(self):
        QMessageBox.about(self, "关于",
            "URP 多视角行人检测与标注\n\n"
            "多路画面、行人检测、标注与俯视投影\n"
            f"当前数据集 {self.ds.current_name}   ·   {len(self.camera_grid.camera_canvases())} 路相机")

    def _prev_frame(self):
        if self._current_index > 0:
            self._current_index -= 1
            self._load_current_frame()

    def _next_frame(self):
        if self._current_index < self._total_frames - 1:
            self._current_index += 1
            self._load_current_frame()

    def _zoom_in(self):
        for c in self.camera_grid.camera_canvases():
            c.scale(1.15, 1.15)

    def _zoom_out(self):
        for c in self.camera_grid.camera_canvases():
            c.scale(1 / 1.15, 1 / 1.15)

    # ─── Screenshot ───────────────────────────────────────────

    def _update_ann_list(self):
        """Refresh the annotation list widget."""
        self._ann_list.clear()
        self.ann_count.setText(str(len(self._annotations)))
        self._ann_list.setVisible(bool(self._annotations))
        self.ann_empty.setVisible(not self._annotations)
        for i, ann in enumerate(self._annotations):
            cam = ann.camera if hasattr(ann, 'camera') else '?'
            atype = getattr(ann, 'type', 'detection')
            if atype == "drawn_box":
                self._ann_list.addItem(f"#{i + 1}    C{cam}    矩形框")
            elif atype == "drawn_line":
                self._ann_list.addItem(f"#{i + 1}    C{cam}    线段")
            else:
                self._ann_list.addItem(f"#{i + 1}    C{cam}    脚点 ({ann.foot_point[0]:.0f},{ann.foot_point[1]:.0f})")

    def _take_screenshot(self):
        cfg = self.ds.current_cfg
        save_dir = cfg.get("output_dir", self.cfg.output_dir) if cfg else self.cfg.output_dir
        os.makedirs(save_dir, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = os.path.join(save_dir, f"screenshot_{ts}.png")
        path = os.path.normpath(path)
        pixmap = self.grab()
        pixmap.save(path, "PNG")
        self.statusBar().showMessage(f"截图已保存至 {path}")

    # ─── Helpers ──────────────────────────────────────────────

    @staticmethod
    def _qcolor(r: int, g: int, b: int):
        from PyQt5.QtGui import QColor
        return QColor(r, g, b)
