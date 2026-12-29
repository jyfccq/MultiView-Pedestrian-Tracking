"""Read-only viewer for the Wildtrack and MultiviewX ground experiments."""
import json
from math import dist
from pathlib import Path
import re
from threading import Event

from PyQt5.QtCore import Qt, QTimer, QSignalBlocker, QObject, QRunnable, QThreadPool, pyqtSignal
from PyQt5.QtGui import QImage
from PyQt5.QtWidgets import (
    QDialog, QDoubleSpinBox, QFrame, QGridLayout, QHBoxLayout,
    QPushButton, QSlider, QSpinBox, QVBoxLayout, QLineEdit, QApplication,
    QFileDialog, QMessageBox, QSizePolicy,
)

from app.detection_eval import image_path
from app.ground_geometry import project_points
from app.ground_widgets import CameraView, GroundCanvas, Scale
from app.ground_tracking import build_tracks, parse_id, path_length, export_tracks, without_recovery
from app.main_widgets import button, glyph, label, u


CSS = """
QDialog { background:#0b1321; }
QWidget { color:#e6efff; font:14px "Segoe UI", "Microsoft YaHei UI"; }
QFrame#panel { background:#131f31; border:1px solid #273952; border-radius:12px; }
QLabel { background:transparent; border:none; }
QLabel#title { font-size:22px; font-weight:700; }
QLabel#section { font-size:16px; font-weight:600; }
QLabel#sub { color:#9fb3cc; font-size:13px; }
QLabel#accent { color:#6de3d3; font-weight:600; }
QLabel#chip { background:#1b3957; color:#b4deff; border-radius:7px;
              font-weight:600; padding:7px 12px; }
QPushButton, QSpinBox, QDoubleSpinBox, QLineEdit {
    background:#1c2b41; color:#c4d4eb; border:1px solid #374963;
    border-radius:7px; min-height:24px; padding:3px 9px;
}
QPushButton:hover, QSpinBox:focus, QDoubleSpinBox:focus, QLineEdit:focus { border-color:#779dd6; }
QPushButton#tracking:checked { background:#123c41; color:#70f8da; border-color:#258678; }
QPushButton#dual { color:#b4deff; border-color:#4778b3; font-weight:600; }
QPushButton#dual:hover { background:#25466d; }
QPushButton#dual:checked { background:#205fba; color:white; border-color:#659de9; }
QPushButton#dual:disabled { background:#142137; color:#77869b; border-color:#374963; }
QPushButton#reid { color:#e0d7ff; border-color:#665590; font-weight:600; }
QPushButton#reid:checked { background:#443177; color:#f2edff; border-color:#9878ee; }
QPushButton#same { background:#153c4c; color:#86ecdf; border-color:#358679; }
QPushButton#search { background:#205fba; border-color:#4987d5; color:white; }
QPushButton#search:hover { background:#3477d3; }
QPushButton:checked { background:#304963; color:white; border-color:#7293b8; }
QPushButton#truth:checked { background:#11383e; color:#64f2ca; border-color:#267066; }
QPushButton#baseline:checked { background:#3a2540; color:#ffb2eb; border-color:#875e84; }
QPushButton#play { background:#3076df; color:white; border-color:#4f90f5; font-weight:600; }
QPushButton#play:hover { background:#428aff; }
QPushButton:disabled { background:#142137; color:#77869b; }
QSlider::groove:horizontal { background:#344962; height:6px; border-radius:3px; }
QSlider::sub-page:horizontal { background:#539aff; border-radius:3px; }
QSlider::handle:horizontal { background:#c7dcff; width:14px; margin:-4px 0; border-radius:7px; }
"""


def panel(layout, stretch=0):
    card = QFrame()
    card.setObjectName("panel")
    stack = QVBoxLayout(card)
    stack.setContentsMargins(u(14), u(12), u(14), u(12))
    stack.setSpacing(u(8))
    layout.addWidget(card, stretch)
    return stack


def row(layout):
    line = QHBoxLayout()
    line.setSpacing(u(8))
    layout.addLayout(line)
    return line


class _ReIDSignals(QObject):
    progress = pyqtSignal(str)
    done = pyqtSignal(object, str)


class _ReIDJob(QRunnable):
    """The pool owns the worker, so closing the viewer never destroys a running thread."""
    def __init__(self, store, cfg):
        super().__init__()
        self.store, self.cfg = store, dict(cfg)
        self.stop = Event()
        self.signals = _ReIDSignals()

    def run(self):
        try:
            from app.ground_tracking import adaptive_decisions, adaptive_recovery, optimized_recovery
            legacy = build_tracks(self.store, cancelled=self.stop, reid_config=self.cfg,
                                  progress=self.signals.progress.emit, recover="legacy")
            if legacy is None or self.stop.is_set():
                self.signals.done.emit(None, "")
                return
            self.signals.progress.emit("正在复核断点恢复观测…")
            optimized = optimized_recovery(legacy)
            decisions = adaptive_decisions(optimized)
            adaptive = adaptive_recovery(optimized, decisions=decisions)
            consistent, changes, warning = None, {}, ""
            dual, additions, dual_warning = None, {}, ""
            if self.store.dataset == "MultiviewX":
                try:
                    from app.ground_consistency import refine_tracks
                    self.signals.progress.emit("正在校验多视角观测并平滑轨迹…")
                    pair = refine_tracks(optimized, self.store, self.cfg, cancelled=self.stop,
                                         progress=self.signals.progress.emit)
                    if pair is None or self.stop.is_set():
                        self.signals.done.emit(None, "")
                        return
                    consistent, changes = pair
                except Exception as exc:
                    # The four earlier modes remain usable if supporting views are unavailable.
                    warning = str(exc) or type(exc).__name__
                if consistent is not None:
                    try:
                        from app.ground_dual import dual_tracks
                        self.signals.progress.emit("正在用 YOLO26s 1280 复查轨迹缺口…")
                        pair = dual_tracks(consistent, self.store, self.cfg, cancelled=self.stop,
                                           progress=self.signals.progress.emit)
                        if pair is None or self.stop.is_set():
                            self.signals.done.emit(None, "")
                            return
                        dual, additions = pair
                    except Exception as exc:
                        # YOLO26s is optional. Keep the six-view baseline on any failure.
                        dual_warning = str(exc) or type(exc).__name__
            self.signals.done.emit((legacy, without_recovery(legacy), optimized, adaptive, decisions,
                                    consistent, changes, warning, dual, additions, dual_warning), "")
        except Exception as error:
            self.signals.done.emit(None, str(error) or type(error).__name__)


class GroundDialog(QDialog):
    def __init__(self, parent, cfg, frame=0):
        from app.ground_store import GroundStore

        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            store = GroundStore(cfg)
            tracks = build_tracks(store)
        finally:
            QApplication.restoreOverrideCursor()
        super().__init__(parent)
        self.cfg, self.store = cfg, store
        self.dataset = store.dataset
        self.cameras = cfg["cameras"]
        self.tracks, self.selected_id = tracks, None
        self._track_modes = {False: tracks}
        self._decisions = {}
        self._consistent, self._changes = None, {}
        self.consistency_btn = self.consistency_compare_btn = None
        self.consistency_report = None
        self._dual, self._additions = None, {}
        self.dual_btn = self.dual_compare_btn = None
        self.dual_report = None
        if self.dataset == "MultiviewX":
            report = store.root.parent/"MultiviewX一致性校验"/"consistency_metrics.json"
            self.consistency_report = Path(cfg.get("consistency_report", report))
            dual = store.root.parent/"MultiviewX双模型协同"/"dual_metrics.json"
            self.dual_report = Path(cfg.get("dual_report", dual))
        self.reid_job = None
        self._same_peak = None
        self._before_focus = None
        self.frames = tuple(store.frames)
        self.test_frames = self.frames[-80:]
        self.frame = None
        count = "七" if self.cameras == 7 else "六"
        self.setWindowTitle(f"地面占据图   ·   {self.dataset} {count}视角特征融合")
        self.setWindowFlag(Qt.WindowMaximizeButtonHint, True)
        self.setWindowFlag(Qt.WindowContextHelpButtonHint, False)
        self.setWindowIcon(glyph("map", "#70e3d4"))
        self.setStyleSheet(re.sub(r"(\d+)px", lambda m: f"{u(int(m[1]))}px", CSS))
        area = self.screen().availableGeometry()
        self.resize(min(u(1460), area.width()-40), min(u(857), area.height()-54))
        self.timer = QTimer(self, interval=500)
        self.timer.timeout.connect(self._advance)
        self.finished.connect(self.timer.stop)
        self.finished.connect(self._stop_reid)
        root = QVBoxLayout(self)
        root.setContentsMargins(u(18), u(14), u(18), u(14))
        root.setSpacing(u(11))
        head = row(root)
        head.addWidget(label("地面占据图", "title"))
        head.addSpacing(u(5))
        self.reid_btn = button("ReID 重识别 · 关", role="reid",
                               tip="用多视角外观特征辅助运动跟踪。G 和 R 独立编号，同号不代表同一人。")
        self.reid_btn.setCheckable(True)
        self.reid_btn.clicked.connect(self._request_reid)
        head.addWidget(self.reid_btn)
        self.recover_btn = button("断点恢复 · 开", role="tracking",
            tip="只在轨迹断点查找 0.10 至常规阈值之间的真实峰，需位置与前后外观吻合。可能增加误检。")
        self.recover_btn.setCheckable(True)
        self.recover_btn.setChecked(True)
        self.recover_btn.clicked.connect(self._recovery_changed)
        self.recover_btn.hide()
        head.addWidget(self.recover_btn)
        self.legacy_btn = button("原版", lambda: self._select_recovery(self._legacy), role="tracking",
                                 tip="使用原版断点恢复，保留原规则接受的所有低概率观测")
        self.optimized_btn = button("优化版", lambda: self._select_recovery(self._optimized), role="tracking",
                                    tip="仅检查离边界不足 1 米、占据概率低于 0.25 的恢复点。保留原有编号和常规观测。")
        self.adaptive_btn = button("自适应", lambda: self._select_recovery(self._adaptive), role="tracking",
                                   tip="根据移速、出界方向、相机支持、遮挡和邻近行人复核边缘恢复点。悬停同步视角上方的提示查看原因。")
        self._recovery_buttons = (self.legacy_btn, self.optimized_btn, self.adaptive_btn)
        for mode in self._recovery_buttons:
            mode.setCheckable(True)
            mode.hide()
            head.addWidget(mode)
        self.preferred_recovery = store.metrics.get("preferred_recovery", "adaptive")
        if self.consistency_report is not None:
            self.consistency_btn = button("多视角校验", lambda: self._select_recovery(self._consistent),
                                          role="tracking", tip="以优化版为基础，复核六路观测、补全缺口并平滑轨迹。")
            self.dual_btn = button("双模型协同", lambda: self._select_recovery(self._dual), role="dual",
                                   tip="保留 YOLO11s 640 的多视角校验轨迹，用 YOLO26s 1280 补漏，必要时结合 YOLO11s 1280 复核。")
            for mode in (self.consistency_btn, self.dual_btn):
                mode.setCheckable(True)
                mode.hide()
            self.preferred_recovery = "optimized"
            for path, name in ((self.consistency_report, "consistent"), (self.dual_report, "dual")):
                if not path.is_file():
                    continue
                try:
                    archive = self._consistency_archive(dual=name == "dual")
                    if archive.get("preferred_mode", archive["settings"].get("preferred_mode")) == name:
                        self.preferred_recovery = name
                except (OSError, ValueError, KeyError, TypeError, AttributeError):
                    # The comparison button reports the specific archive error.
                    pass
        preferred = {"legacy": self.legacy_btn, "optimized": self.optimized_btn,
                     "consistent": self.consistency_btn, "dual": self.dual_btn}
        preferred.get(self.preferred_recovery, self.adaptive_btn).setChecked(True)
        self.reid_info = label("", "sub")
        self.reid_info.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        head.addWidget(self.reid_info, 1)
        self.same_peak_btn = button("", self._focus_same_peak, role="same",
                                    tip="在当前跟踪模式中查看同一帧、同一地面观测点对应的轨迹。")
        self.same_peak_btn.hide()
        head.addWidget(self.same_peak_btn)
        self.split = label("", "chip")
        self.split.setToolTip(f"训练 {self.frames[0]}–{self.frames[279]} 帧，"
                              f"验证 {self.frames[280]}–{self.frames[319]} 帧，"
                              f"留出测试 {self.test_frames[0]}–{self.test_frames[-1]} 帧")
        head.addWidget(self.split)
        head.addWidget(button("跳到测试集", self._test_start))
        self._track_bar(row(root))
        body = QHBoxLayout()
        body.setSpacing(u(11))
        root.addLayout(body, 1)
        self._map_panel(panel(body, 1))
        self._test_panel(panel(body))
        self._camera_panel(panel(root))
        self._playback(row(root))
        for btn in self.findChildren(QPushButton):
            btn.setAutoDefault(False)
        self._mode_hint()
        self.seek(frame)
        if frame > self.frames[-1]:
            self.split.setText(f"第 {frame} 帧无标注，显示测试集第 {self.frame} 帧")

    def _mode_hint(self):
        self.reid_info.setText(f"{self.dataset} · R 跟踪" if self.tracks.reid
                               else f"{self.dataset}  /  G 运动跟踪  ·  G 与 R 独立编号")

    def _request_reid(self, enabled):
        self._pause()
        if self.reid_job is not None:
            self._stop_reid()
            self.reid_btn.setEnabled(False)
            self.reid_info.setText("正在取消，保留运动跟踪结果…")
        elif enabled in self._track_modes:
            self._switch_tracks(enabled)
        else:
            self.reid_btn.setText("取消 ReID")
            self.reid_info.setText("正在计算外观特征，当前仍显示 G 编号…")
            self.reid_job = _ReIDJob(self.store, self.cfg)
            self.reid_job.signals.progress.connect(self._reid_progress)
            self.reid_job.signals.done.connect(self._reid_done)
            QThreadPool.globalInstance().start(self.reid_job)

    def _stop_reid(self):
        if self.reid_job is not None:
            self.reid_job.stop.set()

    def _reid_progress(self, text):
        if self.reid_job is not None and not self.reid_job.stop.is_set():
            self.reid_info.setText(text)

    def _reid_done(self, result, error):
        cancelled = self.reid_job.stop.is_set()
        self.reid_job = None
        self.reid_btn.setEnabled(True)
        if cancelled or result is None:
            self.reid_btn.setChecked(False)
            self.reid_btn.setText("ReID 重识别 · 关")
            self._mode_hint()
            if not cancelled:
                QMessageBox.warning(self, "未能启用 ReID", "已保留 G 运动跟踪结果。\n" + (error or "未生成轨迹"))
            return
        (self._legacy, self._strict, self._optimized, self._adaptive, self._decisions,
         self._consistent, self._changes, warning, self._dual, self._additions, dual_warning) = result
        if warning:
            self.preferred_recovery = "optimized"
            self.consistency_btn.setChecked(False)
            self.consistency_btn.setEnabled(False)
            self.consistency_btn.setToolTip("多视角校验未完成，已保留原有跟踪模式。\n" + warning)
            self.optimized_btn.setChecked(True)
        if self.dual_btn is not None and self._dual is None:
            self.dual_btn.setChecked(False)
            self.dual_btn.setEnabled(False)
            self.dual_btn.setToolTip("双模型协同未完成，已保留可用的跟踪模式。\n" + (dual_warning or warning))
            if self.preferred_recovery == "dual":
                self.preferred_recovery = "consistent"
                self.consistency_btn.setChecked(True)
        preferred = {"legacy": self._legacy, "optimized": self._optimized,
                     "consistent": self._consistent, "dual": self._dual}
        self._track_modes[True] = preferred.get(self.preferred_recovery, self._adaptive)
        self._switch_tracks(True)

    def _select_recovery(self, tracks):
        self._track_modes[True] = tracks
        self.recover_btn.setChecked(True)
        self._recovery_changed(True)

    def _recovery_changed(self, enabled):
        self._pause()
        self.recover_btn.setText("断点恢复 · 开" if enabled else "断点恢复 · 关")
        self.tracks = self._track_modes[True] if enabled else self._strict
        for btn, tracks in zip(self._recovery_buttons, (self._legacy, self._optimized, self._adaptive)):
            btn.setChecked(self.tracks is tracks)
        if self.consistency_btn is not None:
            self.consistency_btn.setChecked(self.tracks is self._consistent)
            self.dual_btn.setChecked(self.tracks is self._dual)
        if self._same_peak is not None and not any(
                s.track_id == self._same_peak for s in self.tracks.by_frame[self.frame]):
            self._same_peak = None
            self.same_peak_btn.hide()
            self._mode_hint()
        self._layers()

    def _switch_tracks(self, enabled):
        # Compare raw peak coordinates only. Smoothing differs between modes and
        # identical numerical IDs need not describe the same pedestrian.
        old = next((s for s in self.tracks.by_frame[self.frame]
                    if s.track_id == self.selected_id), None)
        had_selection = self.selected_id is not None
        self.tracks = self._track_modes[enabled]
        for mode in (self.recover_btn, *self._recovery_buttons):
            mode.setVisible(enabled)
        if self.consistency_btn is not None:
            self.consistency_btn.setVisible(enabled)
            self.dual_btn.setVisible(enabled)
        if enabled and not self.recover_btn.isChecked():
            self.tracks = self._strict
        self.reid_btn.setText("ReID 重识别 · 开" if enabled else "ReID 重识别 · 关")
        self._same_peak = None
        self.same_peak_btn.hide()
        with QSignalBlocker(self.tracking):
            self.tracking.setChecked(True)
        self.trails.setEnabled(True)
        self.search_edit.setPlaceholderText("搜索 R 编号" if enabled else "搜索 G 编号")
        self.show_all()
        self._mode_hint()
        if had_selection:
            peers = [s for s in self.tracks.by_frame[self.frame]
                     if old is not None and s.world == old.world]
            if len(peers) == 1:
                self._same_peak = peers[0].track_id
                self.reid_info.setText(f"原 {old.label}")
                self.same_peak_btn.setText(f"同点 {peers[0].label}")
                self.same_peak_btn.setToolTip(f"本帧 {old.label} 和 {peers[0].label} 使用同一地面观测。点击查看对应轨迹。")
                self.same_peak_btn.show()
            else:
                self.reid_info.setText("本帧无对应点")

    def _focus_same_peak(self):
        if self._same_peak is not None:
            self.focus_track(self._same_peak, jump=False)

    def _track_bar(self, bar):
        self.tracking = button("行人跟踪", role="tracking",
                               tip=f"用固定阈值 {self.store.threshold:.2f} 的融合峰值跟踪。编号仅在本次地面实验中有效。")
        self.trails = button("运动轨迹", role="tracking", tip="显示当前行人的最近 10 个采样时刻，单人模式下显示完整路线")
        for b in (self.tracking, self.trails):
            b.setCheckable(True)
            b.setChecked(True)
            bar.addWidget(b)
        self.tracking.toggled.connect(self._tracking_changed)
        self.trails.toggled.connect(self._layers)
        bar.addSpacing(u(5))
        self.search_edit = QLineEdit()
        self.search_edit.setMaxLength(12)
        self.search_edit.setFixedWidth(u(124))
        self.search_edit.setPlaceholderText("搜索 G 编号")
        self.search_edit.setToolTip("输入当前模式的编号或纯数字，按回车查看完整轨迹。")
        self.search_edit.setAccessibleName("搜索地面跟踪编号")
        self.search_edit.setClearButtonEnabled(True)
        self.search_edit.returnPressed.connect(self.find_track)
        self.find_btn = button("查看完整轨迹", self.find_track, role="search")
        self.all_btn = button("全部行人", self.show_all)
        self.start_btn = button("起点", lambda: self._jump_track(0))
        self.end_btn = button("终点", lambda: self._jump_track(-1))
        self.export_btn = button("导出 CSV", self._save_tracks, tip="单人模式导出当前编号，否则导出所有轨迹")
        for w in (self.search_edit, self.find_btn, self.all_btn, self.start_btn, self.end_btn):
            bar.addWidget(w)
        self.track_status = label("", "accent")
        self.track_status.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.track_status.setAlignment(Qt.AlignCenter)
        bar.addWidget(self.track_status, 1)
        bar.addWidget(self.export_btn)

    def _pause(self):
        if self.timer.isActive():
            self._toggle()

    def _tracking_changed(self, enabled):
        if not enabled and self.selected_id is not None:
            self.show_all()
        self.trails.setEnabled(enabled)
        self._layers()

    def find_track(self):
        self._pause()
        key = parse_id(self.search_edit.text(), reid=self.tracks.reid)
        if key not in self.tracks.paths and not (
                (self.tracks is self._consistent or self.tracks is self._dual) and key in self._optimized.paths):
            prefix = "R" if self.tracks.reid else "G"
            text = (f"请输入 {prefix} 编号或纯数字，G 与 R 独立编号" if key is None
                    else f"找不到编号 {prefix}{key:03d}，请核对地面跟踪编号")
            self.track_note.setText(text)
            self.track_note.setStyleSheet("color:#ffbf72")
            self.track_status.setText("未找到轨迹")
            self.search_edit.selectAll()
            self.search_edit.setFocus()
            return
        self.focus_track(key)

    def _limit(self, first, last):
        with QSignalBlocker(self.slider), QSignalBlocker(self.frame_edit):
            self.slider.setRange(self.frames.index(first), self.frames.index(last))
            self.frame_edit.setRange(first, last)

    def focus_track(self, key, jump=True):
        self._pause()
        # Keep a common timeline when calibration trims endpoints or rejects an ID.
        path = self.tracks.paths.get(key)
        if self.tracks.reid and self._consistent is not None:
            path = self._optimized.paths.get(key) or path
        if not path:
            return
        if self.selected_id is None:
            self._before_focus = tuple(b.isChecked() for b in self.toggles)
        for b in self.toggles:
            with QSignalBlocker(b):
                b.setChecked(False)
        for b in (self.tracking, self.trails):
            with QSignalBlocker(b):
                b.setChecked(True)
        self.trails.setEnabled(True)
        self.canvas.selected = None
        self.selected_id = key
        self.search_edit.setText(path[0].label)
        first, last = path[0].frame, path[-1].frame
        if self.tracks.reid and self._consistent is not None:
            adjusted = self._consistent.paths.get(key)
            if adjusted:
                first, last = min(first, adjusted[0].frame), max(last, adjusted[-1].frame)
        self._limit(first, last)
        self.seek(path[0].frame if jump else self.frame)

    def show_all(self):
        self._pause()
        self.selected_id = None
        if self._before_focus is not None:
            for b, checked in zip(self.toggles, self._before_focus):
                with QSignalBlocker(b):
                    b.setChecked(checked)
            self._before_focus = None
        self.search_edit.clear()
        self.canvas.selected = None
        self._project(None)
        self._limit(self.frames[0], self.frames[-1])
        self.seek(self.frame)

    def _jump_track(self, index):
        self._pause()
        path = self.tracks.paths.get(self.selected_id)
        if path:
            self.seek(path[index].frame)

    def _test_start(self):
        self.show_all()
        self.seek(self.test_frames[0])

    def _map_pin(self, world):
        if world is None and self.selected_id is not None:
            self.show_all()
        else:
            self._project(world)

    def _update_tracks(self):
        active = self.tracking.isChecked()
        key = self.selected_id
        dual = self.tracks is self._dual
        calibrated = dual or self.tracks is self._consistent
        self.canvas.set_tracks(self.tracks if active else None, self.frame, key, self.trails.isChecked())
        self.track_note.setStyleSheet("")
        self.track_note.setToolTip("")
        self.all_btn.setEnabled(key is not None)
        self.start_btn.setEnabled(key is not None)
        self.end_btn.setEnabled(key is not None)
        self.export_btn.setEnabled(bool(self.tracks.paths))
        self.export_btn.setText("导出单人" if key is not None else "导出 CSV")
        current = self.tracks.by_frame[self.frame]
        self.track_status.setToolTip("")
        if key is None:
            self.track_status.setText(
                f"当前 {len(current)} 条   ·   全程 {len(self.tracks.paths)} 条" if active else "跟踪图层已关闭")
            recovery = self.tracks.reid and self.recover_btn.isChecked()
            cutoff = f"常规 {self.store.threshold:.2f}   ·   恢复 ≥ 0.10" if recovery else f"跟踪阈值 {self.store.threshold:.2f}"
            if self.tracks is self._consistent:
                cutoff = "六视角校验与轨迹平滑"
            elif dual:
                cutoff = "YOLO11s 640/1280 + YOLO26s 1280"
                self.track_note.setToolTip("双模型协同只在缺口补点，地面占据图和右侧定位分数保持不变。")
            self.track_note.setText(
                cutoff + "   ·   点击编号查看单人   ·   每格 10 cm"
                if active else "当前帧格心 25 cm 内有人  ·  每格 10 cm  ·  细线间距 1 m")
            return
        addition = self._additions.get((self.frame, key)) if calibrated else None
        change = addition or (self._changes.get((self.frame, key)) if self.tracks.reid else None)
        cameras = getattr(change, "cameras", "")
        reason = change.reason if change else ""
        if addition:
            reason = "YOLO11s 640 主轨迹 · YOLO26s 1280 辅助 · YOLO11s 1280 复核\n" + reason
            if addition.evidence and addition.evidence not in reason:
                reason += "\n" + addition.evidence
        if cameras:
            reason += "\n支持视角   " + cameras
        path = self.tracks.paths.get(key)
        if not path:
            self.start_btn.setEnabled(False)
            self.end_btn.setEnabled(False)
            self.export_btn.setEnabled(False)
            self.track_status.setText(f"R{key:03d} · 校验移除整条轨迹")
            self.track_note.setText("切回「优化版」查看原轨迹   ·   右键返回全部")
            self.canvas.selected = None
            self._project(None)
            self.pin.setText(f"R{key:03d} · 校验移除整条轨迹，当前无可导出的观测")
            if change:
                self.pin.setToolTip(reason)
            return
        item = next((s for s in current if s.track_id == key), None)
        missing = sum(s.gap for s in path)
        removed = (len(self._legacy.paths[key])-len(path)
                   if self.tracks.reid and self.tracks is not self._strict
                   and not calibrated else 0)
        gaps = f"原缺 {missing-removed} · 过滤 {removed}" if removed else f"缺 {missing} 点"
        if self.tracks.reid and self.tracks is self._adaptive and removed:
            extra = len(self._optimized.paths[key])-len(path)
            gaps = f"原缺 {missing-removed} · 已滤 {removed-extra} · 新滤 {extra}"
        if dual:
            count = len(path) - len(self._consistent.paths[key])
            gaps = f"补 {count} · 缺 {missing} 点"
        elif self.tracks is self._consistent:
            before = {s.frame for s in self._optimized.paths[key]}
            after = {s.frame for s in path}
            gaps = f"补 {len(after-before)} · 移除 {len(before-after)} · 缺 {missing} 点"
        note = f"{path[0].label} · {path[0].frame}–{path[-1].frame} 帧 · {len(path)} 点 · {path_length(path):.1f} m"
        self.track_status.setText(note)
        self.track_status.setToolTip(note + f"。缺失 {missing} 个采样点，里程不计跨缺口距离。")
        similarity = ""
        if self.tracks.reid and item is not None and item.similarity is not None:
            recovered = f"恢复点 {item.group.score:.2f}  ·  " if item.recovered else ""
            similarity = recovered + f"外观余弦 {item.similarity:.2f}  ·  "
        self.track_note.setToolTip("恢复点后的数字是占据概率。外观余弦越大越相似，并非身份正确的概率。")
        if dual:
            similarity = "双模型协同  ·  "
            self.track_note.setToolTip("补点数相对多视角校验统计，缺点数仅统计当前首尾观测之间的空位。")
        elif self.tracks is self._consistent:
            similarity = "多视角校验  ·  "
            self.track_note.setToolTip("补点和移除数相对优化版统计，缺点数仅统计当前首尾观测之间的空位。")
        self.track_note.setText(similarity + (
            f"青色已走  ·  蓝色后续  ·  {gaps}  ·  右键返回" if self.trails.isChecked()
            else "运动轨迹已隐藏，右键返回全部"))
        self.canvas.selected = None
        self._project(None if item is None else item.position)
        if change and calibrated:
            tag = {"fill": "校验补点", "remove": "校验移除", "correct": "位置校正",
                   "smooth": "轨迹平滑"}.get(change.action, "多视角校验")
            message = "点「优化版」对照原位置" if item is None else (
                f"X {item.position[0]/100:.2f} m   Y {item.position[1]/100:.2f} m")
            if addition:
                if dual:
                    tag = "协同补点"
                    if cameras:
                        message = f"{cameras} 支持   ·   {message}"
                else:
                    tag, message = "本帧无观测", "点「双模型协同」查看补点"
            if not self.pin.toolTip():
                self.pin.setText(f"{path[0].label} · {tag}   ·   {message}   ·   悬停查看依据")
            self.pin.setToolTip((self.pin.toolTip()+"\n" if self.pin.toolTip() else "") + reason)
            return
        decision = self._decisions.get((self.frame, key)) if self.tracks.reid else None
        if item is None:
            legacy_point = self.tracks.reid and next((
                p for p in self._legacy.by_frame[self.frame] if p.track_id == key and p.recovered), None)
            if decision and not decision.keep and self.tracks is self._adaptive:
                self.pin.setText(f"{path[0].label} · 自适应已过滤   {legacy_point.group.score:.3f} < "
                                 f"{decision.score_floor:.3f}   ·   点「优化版」对照")
            elif legacy_point and self.tracks is not self._strict:
                self.pin.setText(f"{path[0].label}   ·   优化版已过滤此恢复点，点「原版」可对照")
            else:
                self.pin.setText(f"{path[0].label}   ·   本帧没有观测，未补点")
        elif not self.pin.toolTip():
            x, y = item.position
            self.pin.setText(f"{item.label}   ·   黄圈为跟踪位置投影，可能被遮挡    X {x/100:.2f} m    Y {y/100:.2f} m")
        if change and self.tracks is self._optimized and change.action in ("fill", "remove"):
            tag = "多视角校验会补回此点" if change.action == "fill" else "多视角校验会移除此点"
            if not self.pin.toolTip():
                self.pin.setText(f"{path[0].label} · {tag}   ·   点击「多视角校验」对照")
            self.pin.setToolTip((self.pin.toolTip()+"\n" if self.pin.toolTip() else "") + reason)
        elif decision and self.tracks is not self._strict and not calibrated:
            verdict = "自适应保留" if decision.keep else "自适应过滤"
            tip = self.pin.toolTip()
            self.pin.setToolTip((tip + "\n" if tip else "") + verdict + " · " + decision.reason)

    def _save_tracks(self):
        self._pause()
        key = self.selected_id
        if key is not None and not self.tracks.paths.get(key):
            return
        name = ("ReID全部轨迹" if self.tracks.reid else "全部轨迹") if key is None else self.tracks.paths[key][0].label
        if self.tracks.reid:
            name += ("_无恢复" if self.tracks is self._strict else
                     "_双模型协同" if self.tracks is self._dual else
                     "_多视角校验" if self.tracks is self._consistent else
                     "_自适应恢复" if self.tracks is self._adaptive else
                     "_优化恢复" if self.tracks is self._optimized else "_原版恢复")
        target, _ = QFileDialog.getSaveFileName(self, "保存地面运动轨迹",
                                                 str(self.store.root/f"{self.dataset}_{name}.csv"),
                                                 "CSV 表格 (*.csv)")
        if target:
            try:
                export_tracks(target, self.tracks, key)
                self.track_note.setText(f"已导出 {name} 的轨迹")
            except OSError as exc:
                QMessageBox.warning(self, "无法保存轨迹", str(exc))

    def _map_panel(self, layout):
        options = row(layout)
        self.show_pred = button("融合预测")
        self.truth_name = "数据标注" if self.dataset == "MultiviewX" else "人工标注"
        self.show_truth = button(self.truth_name, role="truth")
        self.show_baseline = button("几何基线", role="baseline")
        self.toggles = (self.show_pred, self.show_truth, self.show_baseline)
        for toggle in self.toggles:
            toggle.setCheckable(True)
            toggle.setChecked(toggle is not self.show_baseline)
            toggle.toggled.connect(self._layers)
            options.addWidget(toggle)
        options.addStretch()
        options.addWidget(label("预测阈值", "sub"))
        self.threshold = QDoubleSpinBox()
        self.threshold.setButtonSymbols(QDoubleSpinBox.PlusMinus)
        self.threshold.setRange(.01, 1.)
        self.threshold.setSingleStep(.01)
        self.threshold.setValue(self.store.threshold)
        self.threshold.setToolTip("只保留达到阈值的局部峰值。调大后预测点通常会变少，底图保持不变。")
        self.threshold.valueChanged.connect(self._layers)
        options.addWidget(self.threshold)
        options.addWidget(button("重置", lambda: self.threshold.setValue(self.store.threshold),
                                 tip=f"还原验证集选出的阈值 {self.store.threshold:.2f}"))
        self.canvas = GroundCanvas(self.dataset)
        self.canvas.picked.connect(self._map_pin)
        self.canvas.trackPicked.connect(lambda key: self.focus_track(key, jump=False))
        layout.addWidget(self.canvas, 1)
        legend = row(layout)
        legend.addWidget(label("占据概率", "sub"))
        legend.addWidget(Scale())
        legend.addStretch()
        self.track_note = label("", "sub")
        self.track_note.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.track_note.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        legend.addWidget(self.track_note, 10)
        self.canvas.setWhatsThis("当前帧格心 25 cm 内有人的概率。每格 10 cm，细线间距 1 m。")

    def _test_panel(self, layout):
        if self.consistency_btn is not None:
            layout.setSpacing(u(4))
        layout.addWidget(label("留出测试集 · 定位", "section"))
        layout.addWidget(label(f"末 80 帧   ·   固定阈值 {self.store.threshold:.2f}", "sub"))
        metrics = self.store.metrics
        grid = QGridLayout()
        grid.setHorizontalSpacing(u(16))
        grid.setVerticalSpacing(u(3 if self.consistency_btn is not None else 6))
        layout.addLayout(grid, 1)
        grid.addWidget(label("指标", "sub"), 0, 0)
        grid.addWidget(label("融合", "accent"), 0, 1, Qt.AlignRight)
        grid.addWidget(label("几何", "sub"), 0, 2, Qt.AlignRight)
        for i, (key, name, tip) in enumerate([
            ("precision", "精确率", "预测点中成功匹配标注的比例"),
            ("recall", "召回率", "标注中被检测到的比例"),
            ("f1", "F1", "精确率和召回率的调和平均值，越高越好"),
            ("moda", "MODA", "1 − (误检数 + 漏检数) / 标注人数，越高越好"),
            ("mae", "人数误差", "每帧预测人数和标注人数之差的绝对值取平均，单位为人"),
            ("mean_cm", "距离误差", "已匹配预测点到标注点的平均距离，单位为厘米"),
        ], 1):
            name_label = label(name)
            name_label.setToolTip(tip)
            grid.addWidget(name_label, i, 0)
            for col, method in enumerate(("model", "baseline"), 1):
                value = metrics[method][key]
                text = f"{value:.3f}".rstrip('0').rstrip('.') + " 人" if key == "mae" else (
                    f"{value:.1f} cm" if key == "mean_cm" else f"{value:.1%}")
                grid.addWidget(label(text, "accent" if col == 1 else "sub"), i, col, Qt.AlignRight)
        if self.consistency_btn is not None:
            hint = label("定位匹配 50 cm  ·  编号固定", "sub")
            hint.setToolTip("定位按地面距离 50 cm 一对一匹配。调阈值仅改变白点，切换跟踪模式不改变定位分数。")
            layout.addWidget(hint)
        else:
            layout.addWidget(label("匹配半径 50 cm  ·  一对一匹配", "sub"))
            layout.addWidget(label("调阈值仅改变白点，编号固定", "sub"))
        if self.dataset == "Wildtrack":
            default = self.store.root.parent/"Wildtrack地面重识别"/"reid_metrics.json"
            recovery = self.store.root.parent/"Wildtrack断点优化"/"recovery_metrics.json"
            adaptive = self.store.root.parent/"Wildtrack自适应恢复"/"adaptive_metrics.json"
        else:
            default = self.store.root/"reid_metrics.json"
            recovery = self.store.root/"recovery_metrics.json"
            adaptive = self.store.root/"adaptive_metrics.json"
        self.report_path = Path(self.cfg.get("ground_reid_report", default))
        self.recovery_report = Path(self.cfg.get("recovery_report", recovery))
        self.adaptive_report = Path(self.cfg.get("adaptive_report", adaptive))
        has_recovery = self.adaptive_report.is_file() or self.recovery_report.is_file()
        if self.report_path.is_file() or has_recovery:
            reports = row(layout)
            if self.report_path.is_file():
                self.compare_btn = button("跟踪对比", self._compare_tracks, role="same",
                                          tip="查看运动、ReID 和原版断点恢复的换号与断轨次数")
                reports.addWidget(self.compare_btn, 1)
            if has_recovery:
                self.recovery_compare_btn = button("恢复评估", lambda: self._compare_tracks(True),
                                                    role="same", tip="比较不同断点恢复模式的归档测试指标")
                reports.addWidget(self.recovery_compare_btn, 1)
        if self.consistency_btn is not None:
            controls = row(layout)
            controls.addWidget(self.consistency_btn, 1)
            if self.consistency_report.is_file():
                self.consistency_compare_btn = button("校验评估", self._compare_consistency,
                    role="same", tip="对照优化版和多视角校验，查看测试段与全程结果")
                controls.addWidget(self.consistency_compare_btn, 1)
            controls = row(layout)
            controls.addWidget(self.dual_btn, 1)
            if self.dual_report.is_file():
                self.dual_compare_btn = button("协同评估", self._compare_dual, role="same",
                    tip="对照多视角校验和双模型协同的误检、漏检、断轨及换号，跳转查看协同补点")
                controls.addWidget(self.dual_compare_btn, 1)

    def _consistency_archive(self, dual=False):
        path = self.dual_report if dual else self.consistency_report
        modes = ("consistent", "dual") if dual else ("optimized", "consistent")
        archive = json.loads(path.read_text(encoding="utf-8-sig"))
        settings = archive["settings"]
        if dual and (settings.get("primary") != "YOLO11s 640" or
                     settings.get("auxiliary") != "YOLO26s 1280" or
                     settings.get("cross_check") != "YOLO11s 1280"):
            raise ValueError("评估报告与当前主检测器或辅助检测器不一致")
        if (settings["dataset"] != self.dataset or
                settings.get("occupancy_threshold", self.store.threshold) != self.store.threshold or
                settings.get("match_cm", 50) != 50):
            raise ValueError("评估报告与当前数据集、跟踪阈值或匹配半径不一致")
        for part, frames in (("test", self.test_frames), ("all", self.frames)):
            values = archive[part]
            if (values.get("first", frames[0]) != frames[0] or values.get("last", frames[-1]) != frames[-1]
                    or any(values[k].get("frames", len(frames)) != len(frames) for k in modes)):
                raise ValueError("评估报告帧号不符")
        return archive

    def _compare_dual(self):
        self._compare_refinement(dual=True)

    def _compare_consistency(self):
        self._compare_refinement(dual=False)

    def _compare_refinement(self, *, dual):
        self._pause()
        modes = ("consistent", "dual") if dual else ("optimized", "consistent")
        headings = ["多视角校验", "双模型协同"] if dual else ["优化版", "多视角校验"]
        title = "双模型协同评估" if dual else "多视角校验评估"
        metrics = (("误检", "fp"), ("漏检", "fn"), ("断轨", "fragments"),
                   ("相邻换号", "switches"), ("重连后换号", "relink_switches"), ("身份 F1", "idf1"))
        try:
            archive = self._consistency_archive(dual)
            stats = [archive[split][mode] for split in ("test", "all") for mode in modes]
            data = [(name, [format(s[key], ".2%" if key == "idf1" else "d") for s in stats])
                    for name, key in metrics]
            if dual:
                test = archive["test"]
                filled = test["changes"]["fill"]
                matched = test["added_matched"]
                audit = f"测试段新增 {filled:d} 点，匹配标注 {matched:d} 点，未匹配 {filled-matched:d} 点。"
            delta = "  ·  ".join(f"{name} {stats[1][key]-stats[0][key]:+d}"
                                 if stats[1][key] != stats[0][key] else name+"持平"
                                 for name, key in metrics[:5])
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
            QMessageBox.warning(self, "无法读取" + title, str(error))
            return
        dlg = QDialog(self)
        dlg.setWindowTitle(self.dataset + " · " + title)
        box = QVBoxLayout(dlg)
        box.setContentsMargins(*[u(24)]*4)
        box.setSpacing(u(14))
        box.addWidget(label("双模型协同检测" if dual else "多视角校验与轨迹平滑", "title"))
        source = "YOLO11s 640/1280 + YOLO26s 1280" if dual else "同一组地面观测"
        box.addWidget(label(f"{self.dataset}   ·   {source}   ·   50 cm 内一对一匹配", "sub"))
        grid = QGridLayout()
        grid.setHorizontalSpacing(u(28))
        grid.setVerticalSpacing(u(11))
        box.addLayout(grid)
        grid.addWidget(label("测试段  320–399 帧", "section"), 0, 1, 1, 2, Qt.AlignCenter)
        grid.addWidget(label("全程  0–399 帧", "section"), 0, 3, 1, 2, Qt.AlignCenter)
        for i, (name, values) in enumerate([("指标", headings*2)] + data, 1):
            grid.addWidget(label(name, "sub" if i == 1 else ""), i, 0)
            for j, value in enumerate(values, 1):
                grid.addWidget(label(value, "accent" if j == 2 else "sub" if i == 1 else ""),
                               i, j, Qt.AlignRight)
        box.addWidget(label("测试段变化    " + delta, "accent"))
        if dual:
            box.addWidget(label(audit, "sub"))
        box.addWidget(label("全程包含训练和验证段。断轨按连续标注中断匹配后再次匹配计次。", "sub"))
        jumps = {}
        if dual and self.tracks.reid and self._dual is not None:
            choices = sorted((f, key) for f, key in self._additions if f in self.test_frames)
            if choices:
                jumps[2] = ("查看下一处协同补点", self._dual, choices)
        elif not dual and self.tracks.reid and self._consistent is not None:
            for action, title, tracks in (("fill", "查看下一处补点", self._consistent),
                                          ("remove", "查看下一处移除", self._optimized)):
                choices = sorted((f, key) for (f, key), change in self._changes.items()
                                 if change.action == action and f in self.test_frames and tracks.paths.get(key))
                if choices:
                    jumps[len(jumps)+2] = (title, tracks, choices)
            before = {(f, p.track_id): p.position for f in self.test_frames
                      for p in self._optimized.by_frame[f]}
            shifts = {(f, p.track_id): dist(before[f, p.track_id], p.position)
                      for f in self.test_frames for p in self._consistent.by_frame[f]
                      if (f, p.track_id) in before and (f, p.track_id) in self._changes
                      and self._changes[f, p.track_id].action == "smooth"}
            if shifts:
                largest = max(shifts, key=shifts.get)
                jumps[len(jumps)+2] = ("查看最大平滑位移", self._consistent, [largest])
        if jumps:
            box.addWidget(label(f"跳转后切换「{headings[0]}」和「{headings[1]}」可在同一帧对照。", "sub"))
        elif not self.tracks.reid:
            box.addWidget(label("在地面图开启 ReID 重识别后，可逐帧查看跟踪变化。", "sub"))
        elif dual and self._dual is None:
            box.addWidget(label("表中为归档结果。当前协同模式不可用，请悬停模式按钮查看原因。", "sub"))
        footer = row(box)
        footer.addWidget(button("返回地面图", dlg.accept))
        for code, (title, _, _) in jumps.items():
            footer.addWidget(button(title, lambda code=code: dlg.done(code), role="search"))
        choice = dlg.exec_()
        dlg.deleteLater()
        if choice in jumps:
            _, tracks, points = jumps[choice]
            current = (self.frame, self.selected_id if self.selected_id is not None else -1)
            frame, key = next((p for p in points if p > current), points[0])
            self._select_recovery(tracks)
            self.focus_track(key)
            self.seek(frame)

    def _compare_tracks(self, recovery=False):
        """Archived runs are kept separate from the live display threshold."""
        self._pause()
        metrics = [
            ("误检", "fp", "d"), ("漏检", "fn", "d"),
            ("相邻换号", "switches", "d"), ("断轨", "fragments", "d"),
            ("断轨重连后换号", "relink_switches", "d"), ("身份 F1", "idf1", ".2%")]
        adaptive = recovery and self.adaptive_report.is_file()
        if adaptive:
            path = self.adaptive_report
            keys = ("strict_reid", "legacy", "optimized", "adaptive")
            title, headings = "断点恢复评估", ["关闭恢复", "原版", "优化版", "自适应"]
        elif recovery:
            path, keys = self.recovery_report, ("strict_reid", "legacy", "optimized")
            title, headings = "断点恢复评估", ["关闭恢复", "原版", "优化版"]
        else:
            path, keys = self.report_path, ("motion", "strict_reid", "reid")
            title, headings = "换号与断轨", ["仅运动", "仅加 ReID", "ReID + 原版恢复"]
        try:
            archive = json.loads(path.read_text(encoding="utf-8-sig"))
            test = archive["test"]
            if (archive.get("settings", {}).get("dataset", self.dataset) != self.dataset or
                    test.get("first", self.test_frames[0]) != self.test_frames[0] or
                    test.get("last", self.test_frames[-1]) != self.test_frames[-1]):
                raise ValueError(f"评估存档与当前 {self.dataset} 测试段不一致")
            values = [test[name] for name in keys]
            rows = [(name, [format(stats[key], fmt) for stats in values])
                    for name, key, fmt in metrics]
            if recovery:
                rows.append(("恢复点匹配 / 总数", ["—"] + [
                    f"{s['recovered_matched']} / {s['recovered']}" for s in values[1:]]))
                rows.append(("其中误检", ["—"] + [
                    str(s['recovered']-s['recovered_matched']) for s in values[1:]]))
                changes = []
                for name, key in (("误检", "fp"), ("漏检", "fn"), ("断轨", "fragments"), ("换号", "switches")):
                    diff = values[-1][key] - values[-2][key]
                    changes.append(f"{name} {diff:+d}" if diff else name + "不变")
                change = "  ·  ".join(changes)
        except (OSError, ValueError, KeyError, TypeError) as error:
            QMessageBox.warning(self, "无法读取跟踪对比", str(error))
            return
        dlg = QDialog(self)
        dlg.setWindowTitle(self.dataset + " · " + title)
        box = QVBoxLayout(dlg)
        box.setContentsMargins(*[u(24)]*4)
        box.setSpacing(u(14))
        box.addWidget(label(title, "title"))
        origin = "同一测试段复测" if recovery and self.dataset == "Wildtrack" else self.dataset
        span = f"{self.test_frames[0]}–{self.test_frames[-1]}"
        box.addWidget(label(f"{origin}   ·   {span} 帧   ·   80 个时刻   ·   50 cm 内一对一匹配", "sub"))
        grid = QGridLayout()
        grid.setHorizontalSpacing(u(32))
        grid.setVerticalSpacing(u(12))
        box.addLayout(grid)
        highlight = (keys.index(self.preferred_recovery)+1
                     if recovery and self.preferred_recovery in keys else len(headings))
        for i, (name, data) in enumerate([("指标", headings)] + rows):
            grid.addWidget(label(name, "sub" if not i else ""), i, 0)
            for j, value in enumerate(data, 1):
                grid.addWidget(label(value, "accent" if j == highlight else "sub" if not i else ""),
                               i, j, Qt.AlignRight)
        box.addWidget(label("断轨指同一人中间失配、之后再次匹配。恢复只采用有外观证据的低概率峰。", "sub"))
        differences = []
        if recovery:
            box.addWidget(label(f"{headings[-1]}相对{headings[-2]}    " + change, "accent"))
            if adaptive and self.tracks.reid:
                differences = sorted((frame, key) for (frame, key), decision in self._decisions.items()
                                     if not decision.keep and frame in self.test_frames)
            if adaptive and self.preferred_recovery == "optimized" and values[-2]["recovered"] and not values[-2]["recovered_unmatched"]:
                box.addWidget(label(f"优化版补回的 {values[-2]['recovered']} 个点全部匹配到标注。当前数据集默认使用优化版。", "sub"))
            if differences:
                box.addWidget(label(f"测试段额外过滤 {len(differences)} 个恢复点。跳转后切换「优化版」可同帧对照。", "sub"))
            elif adaptive and not self.tracks.reid:
                box.addWidget(label("在地面图开启 ReID 后，可逐帧查看自适应与优化版的差异。", "sub"))
            else:
                box.addWidget(label("表中为归档结果，手动调整地面预测阈值不改变跟踪数据。", "sub"))
        else:
            box.addWidget(label("三组均为归档结果，当前按钮设置不改变表中数值。", "accent"))
        footer = row(box)
        footer.addWidget(button("返回地面图", dlg.accept, role="" if differences else "search"))
        jump = QDialog.Accepted + 1
        if differences:
            footer.addWidget(button("查看下一处差异", lambda: dlg.done(jump), role="search"))
        if dlg.exec_() == jump and differences:
            current = (self.frame, self.selected_id if self.selected_id is not None else -1)
            frame, key = next((p for p in differences if p > current), differences[0])
            self._select_recovery(self._adaptive)
            self.focus_track(key)
            self.seek(frame)
        dlg.deleteLater()

    def _camera_panel(self, layout):
        head = row(layout)
        head.addWidget(label("同步视角", "section"))
        head.addWidget(label("点击画面放大", "sub"))
        head.addStretch()
        self.pin = label("点击概率图，在各视角标出同一位置", "sub")
        head.addWidget(self.pin)
        self.views = []
        views = row(layout)
        for camera in range(self.cameras):
            view = CameraView(camera)
            view.clicked.connect(lambda _, item=view: self._enlarge(item))
            views.addWidget(view, 1)
            self.views.append(view)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        height = max(u(67), min((self.width()-u(114))*9//(16*self.cameras), self.height()//7))
        for view in self.views:
            view.setFixedHeight(height)

    def _playback(self, bar):
        self.prev = button("", lambda: self._step(-1), "prev", "上一帧")
        self.play_btn = button(" 播放", self._toggle, "play", "每秒播放 2 个采样帧", "play", "#ffffff")
        self.next = button("", self._advance, "next", "下一帧")
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setRange(0, len(self.frames)-1)
        self.slider.valueChanged.connect(lambda i: self.seek(self.frames[i]))
        self.progress = label("", "sub")
        self.frame_edit = QSpinBox()
        self.frame_edit.setButtonSymbols(QSpinBox.PlusMinus)
        self.frame_edit.setRange(self.frames[0], self.frames[-1])
        self.frame_edit.setSingleStep(self.frames[1]-self.frames[0])
        self.frame_edit.setKeyboardTracking(False)
        self.frame_edit.setToolTip("输入原始帧号，按回车跳到最近的采样帧")
        self.frame_edit.valueChanged.connect(self.seek)
        for control in (self.prev, self.play_btn, self.next, self.slider, self.progress,
                        label("原始帧号"), self.frame_edit):
            bar.addWidget(control, int(control is self.slider))

    def seek(self, frame):
        index = min(range(len(self.frames)), key=lambda i: abs(self.frames[i]-frame))
        index = max(self.slider.minimum(), min(self.slider.maximum(), index))
        with QSignalBlocker(self.slider), QSignalBlocker(self.frame_edit):
            self.slider.setValue(index)
            self.frame_edit.setValue(self.frames[index])
        changed = self.frame != self.frames[index]
        if changed or self.selected_id is not None:
            self._same_peak = None
            self.same_peak_btn.hide()
            if self.reid_job is None:
                self._mode_hint()
        self.frame = self.frames[index]
        self.prev.setEnabled(index > self.slider.minimum())
        self.next.setEnabled(index < self.slider.maximum())
        if not self.next.isEnabled() and self.timer.isActive():
            self._toggle()
        split = "训练集" if index < 280 else "验证集" if index < 320 else "留出测试集"
        self.split.setText(f"{split} · 第 {self.frame} 帧")
        self.progress.setText(f"{index-self.slider.minimum()+1}  /  {self.slider.maximum()-self.slider.minimum()+1}    ")
        if not changed:
            self._layers()
            return
        self.canvas.set_probability(self.store.probability(self.frame))
        self._layers()
        sheet = QImage(str(self.store.root / "thumbnails" / f"{self.frame:08d}.jpg"))
        for view in self.views:
            if sheet.width() == 448 and sheet.height() == 252*self.cameras:
                view.image = sheet.copy(0, 252*view.camera, 448, 252)
            else:
                path = image_path(self.cfg, self.frame, view.camera)
                view.image = QImage(str(path)).scaledToWidth(448, Qt.SmoothTransformation)
            view.update()

    def _layers(self):
        pred = self.store.predict(self.frame, self.threshold.value())
        truth = self.store.truth(self.frame)
        baseline = self.store.baseline(self.frame)
        for toggle, name, points in zip(self.toggles, ("●  融合预测", f"○  {self.truth_name}", "◇  几何基线"),
                                        (pred, truth, baseline)):
            toggle.setText(f"{name}  {len(points)}")
        self.canvas.pred = pred if self.show_pred.isChecked() else ()
        self.canvas.truth = truth if self.show_truth.isChecked() else ()
        self.canvas.baseline = baseline if self.show_baseline.isChecked() else ()
        self._update_tracks()
        self.canvas.update()

    def _step(self, delta):
        self.slider.setValue(self.slider.value()+delta)

    def _advance(self):
        self._step(1)

    def _toggle(self):
        if self.timer.isActive():
            self.timer.stop()
            self.play_btn.setText(" 播放")
            self.play_btn.setIcon(glyph("play", "#ffffff"))
        else:
            if not self.next.isEnabled():
                self.seek(self.frames[self.slider.minimum()])
            self.timer.start()
            self.play_btn.setText(" 暂停")
            self.play_btn.setIcon(glyph("pause", "#ffffff"))

    def _project(self, world):
        pixels = [None]*self.cameras
        self.pin.setToolTip("")
        if world is None:
            self.pin.setText("点击概率图，在各视角标出同一位置")
        else:
            try:
                pixels = project_points(self.cfg, [world])[:, 0]
                self.pin.setText(f"黄圈标出地面位置   X {world[0]/100:.2f} m   Y {world[1]/100:.2f} m   ·   右键取消")
            except (KeyError, OSError, ValueError) as error:
                self.pin.setText("标定不可用，无法在画面中标出位置")
                self.pin.setToolTip(str(error))
        for view, pixel in zip(self.views, pixels):
            view.pixel = pixel
            view.update()

    def _enlarge(self, view):
        if self.timer.isActive():
            self._toggle()
        dialog = QDialog(self)
        dialog.setWindowTitle(f"{self.dataset}   ·   C{view.camera+1}   ·   第 {self.frame} 帧   ·   点击返回")
        dialog.setWindowFlag(Qt.WindowMaximizeButtonHint, True)
        camera = CameraView(view.camera)
        camera.image = QImage(str(image_path(self.cfg, self.frame, view.camera)))
        if camera.image.isNull():
            camera.image = view.image
            dialog.setWindowTitle(f"C{view.camera+1}   ·   第 {self.frame} 帧   ·   缺少原图，仅显示缩略图")
        camera.pixel = view.pixel
        camera.clicked.connect(dialog.accept)
        QVBoxLayout(dialog).addWidget(camera)
        dialog.resize(self.width()-u(24), self.height()-u(24))
        dialog.exec_()
        dialog.deleteLater()
