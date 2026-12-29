"""Local video and camera inference and review, independent of the annotation dataset."""
import base64
import csv
from datetime import datetime
import json
from pathlib import Path
import re
import sys
import tempfile

import cv2
from PyQt5.QtCore import Qt, QProcess, QProcessEnvironment, QTimer, QUrl, QPointF, QRectF
from PyQt5.QtGui import QDesktopServices, QImage, QPixmap, QPainter, QColor, QPen, QPolygonF
from PyQt5.QtWidgets import (QApplication, QDialog, QFrame, QFileDialog, QHBoxLayout,
                             QVBoxLayout, QProgressBar, QMessageBox, QSizePolicy,
                             QSlider, QDoubleSpinBox, QLineEdit, QSpinBox)

from app.evaluation_widgets import button, label, icon, Segments, Selector
from app.flow import DEFAULT_ZONE

ROOT = Path(__file__).resolve().parents[1]
WORKER = ROOT / "app/video_worker.py"
TRACK_WORKER = ROOT / "app/single_worker.py"
VIDEO_FILTER = "视频文件 (*.mp4 *.avi *.mov *.mkv *.m4v *.webm *.wmv *.mpg *.mpeg *.ts);;所有文件 (*)"


class Preview(QFrame):
    def __init__(self):
        super().__init__()
        self.setMinimumSize(230, 170)
        self.pix = QPixmap()
        self.show_zone = False
        self.zone_counts = None
        self.hint = "选择本地视频后，这里会显示第一帧"
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

    def show_frame(self, frame):
        h, w = frame.shape[:2]
        self.pix = QPixmap.fromImage(QImage(frame.data, w, h, frame.strides[0], QImage.Format_BGR888))
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor("#090f19"))
        if self.pix.isNull():
            p.setPen(QColor("#9eb4d2"))
            mid = self.height()//2
            side = self.fontMetrics().height()*3
            icon("detect", "#608fcc").paint(p, (self.width()-side)//2, mid-side, side, side)
            p.drawText(0, mid+12, self.width(), side, Qt.AlignHCenter,
                       self.hint)
        else:
            size = self.pix.size().scaled(self.size(), Qt.KeepAspectRatio)
            p.setRenderHint(QPainter.SmoothPixmapTransform)
            x, y = (self.width()-size.width())//2, (self.height()-size.height())//2
            p.drawPixmap(x, y, size.width(), size.height(), self.pix)
            if self.show_zone:
                self._draw_zone(p, x, y, size)

    def _draw_zone(self, painter, x, y, size):
        # The overlay is a display layer only, never painted into the saved frames.
        polygon = QPolygonF([QPointF(x + a*(size.width()-1), y + b*(size.height()-1))
                             for a,b in DEFAULT_ZONE])
        painter.setRenderHint(QPainter.Antialiasing)
        painter.setPen(QPen(QColor(10,30,46,175),4))
        painter.drawPolygon(polygon)
        painter.setPen(QPen(QColor("#69f4d6"),2))
        painter.drawPolygon(polygon)
        stats = self.zone_counts
        text = (f"区内 {stats['count']} 人    进入 {stats['entries']} 次    离开 {stats['exits']} 次"
                if stats is not None else "等待轨迹确认…")
        font = painter.font()
        font.setBold(True)
        painter.setFont(font)
        metrics = painter.fontMetrics()
        badge = QRectF(9, 8, metrics.horizontalAdvance(text)+24, metrics.height()+12)
        painter.setBrush(QColor(9,23,39,226))
        painter.setPen(Qt.NoPen)
        painter.drawRoundedRect(badge, 6, 6)
        painter.setPen(QColor("#93ffdf"))
        painter.drawText(badge, Qt.AlignCenter, text)


class VideoDialog(QDialog):
    def __init__(self, parent):
        super().__init__(parent)
        self.cfg = parent.cfg
        self.setObjectName("videoDetector")
        self.setWindowTitle("导入视频检测  ·  YOLO11s")
        self.setWindowModality(Qt.WindowModal)
        self.setAttribute(Qt.WA_DeleteOnClose)
        self.setWindowFlag(Qt.WindowContextHelpButtonHint, False)
        self.setWindowFlag(Qt.WindowMaximizeButtonHint, True)
        self.source = self.process = self.result_dir = self.player = None
        self.tracking_stage = self.run_tracking = False
        self.focus_id = 0
        self.focus_error = False
        self.replay_name = "annotated.mp4"
        self.close_when_stopped = False
        self.output = ROOT.parent / "视频检测结果"
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._play_frame)
        area = self.screen().availableGeometry()
        factor = max(.91, min(1.55, area.width()/1600, area.height()/930))
        self.s = lambda n: max(1, round(n*factor))
        self.resize(min(self.s(1190), area.width()-36), min(self.s(735), area.height()-55))
        styles = ROOT/"resources/styles"
        css = (styles/"evaluation.qss").read_text(encoding="utf-8").replace("#evaluation", "#videoDetector")
        css += (styles/"video.qss").read_text(encoding="utf-8")
        css += """
        QDialog#videoDetector QPushButton#trackOption {padding:4px 8px; font-weight:600;}
        QDialog#videoDetector QPushButton#trackOption:checked {
            background:#114740; border-color:#258a7c; color:#9affea;}
        QDialog#videoDetector QPushButton#trackOption:disabled {
            background:#172334; border-color:#34445d; color:#8293a9;}
        QDialog#videoDetector QPushButton#tracks:enabled {
            background:#145553; border-color:#2e958e; color:#cafff6; font-weight:600;}
        QDialog#videoDetector QPushButton#tracks:hover {background:#1c6a67;}
        QDialog#videoDetector QLineEdit:focus {border-color:#79b5ff;}
        """
        self.setStyleSheet(re.sub(r"(\d+)px", lambda m: f"{self.s(int(m[1]))}px", css))
        self._build()
        QApplication.instance().aboutToQuit.connect(self._shutdown)

    def _build(self):
        s = self.s
        layout = QVBoxLayout(self)
        layout.setContentsMargins(s(22), s(18), s(22), s(18))
        layout.setSpacing(s(15))
        head = QHBoxLayout()
        head.setSpacing(s(12))
        brand = label("", "brand")
        brand.setFixedSize(s(40), s(40))
        brand.setAlignment(Qt.AlignCenter)
        brand.setPixmap(icon("detect", "#83c3ff").pixmap(s(30), s(30)))
        head.addWidget(brand)
        head.addWidget(label("视频检测", "title"))
        head.addWidget(label("YOLO11s   /   本地处理", "dim"))
        head.addStretch()
        self.input_mode = Segments(["视频文件", "电脑摄像头"], "输入来源")
        head.addWidget(self.input_mode)
        self.choose_btn = button("选择视频", self._choose, role="export")
        head.addWidget(self.choose_btn)
        self.devices = QFrame()
        device_row = QHBoxLayout(self.devices)
        device_row.setContentsMargins(0, 0, 0, 0)
        device_row.setSpacing(s(9))
        device_row.addWidget(label("设备编号", "dim"))
        self.camera_id = QSpinBox()
        self.camera_id.setRange(0, 15)
        self.camera_id.setFixedWidth(s(46))
        self.camera_id.setButtonSymbols(QSpinBox.NoButtons)
        self.camera_id.setAlignment(Qt.AlignCenter)
        self.camera_id.setToolTip("默认设备通常为 0。多路摄像头可尝试 1、2 等编号。")
        previous = button("", self.camera_id.stepDown, "prev", "iconButton", s(14))
        following = button("", self.camera_id.stepUp, "next", "iconButton", s(14))
        previous.setToolTip("上一个设备编号")
        following.setToolTip("下一个设备编号")
        device_row.addWidget(previous)
        device_row.addWidget(self.camera_id)
        device_row.addWidget(following)
        self.camera_api = Selector()
        if sys.platform == "win32":
            self.camera_api.addItem("DirectShow", "dshow")
            self.camera_api.addItem("Media Foundation", "msmf")
        else:
            self.camera_api.addItem("系统默认", "auto")
        self.camera_api.setMinimumWidth(s(157))
        self.camera_api.setToolTip("采集接口，如果无法打开可切换。不同接口的设备编号可能不同。")
        device_row.addWidget(self.camera_api)
        self.devices.hide()
        head.addWidget(self.devices)
        layout.addLayout(head)

        center = QHBoxLayout()
        center.setSpacing(s(16))
        layout.addLayout(center, 1)
        display = QFrame()
        display.setObjectName("stats")
        center.addWidget(display, 1)
        left = QVBoxLayout(display)
        left.setContentsMargins(1, s(10), 1, s(10))
        left.setSpacing(s(9))
        title = QHBoxLayout()
        title.setContentsMargins(s(14), 0, s(14), 0)
        self.mode = label("原片预览", "section")
        title.addWidget(self.mode)
        self.filename = label("尚未选择视频", "dim")
        self.filename.setTextFormat(Qt.PlainText)
        self.filename.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.filename.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        title.addWidget(self.filename, 1)
        left.addLayout(title)
        self.preview = Preview()
        left.addWidget(self.preview, 1)
        # This row stays interactive while the settings panel is locked.
        self.focus_bar = QFrame()
        focus = QHBoxLayout(self.focus_bar)
        focus.setContentsMargins(s(14), 0, s(14), 0)
        focus.setSpacing(s(8))
        focus.addWidget(label("实时聚焦", "dim"))
        self.focus_edit = QLineEdit()
        self.focus_edit.setAccessibleName("实时行人编号")
        self.focus_edit.setPlaceholderText("如 12 或 T012")
        self.focus_edit.setFixedWidth(s(136))
        self.focus_edit.setMaxLength(24)
        self.focus_edit.setClearButtonEnabled(True)
        self.focus_edit.returnPressed.connect(self._find_live)
        self.focus_edit.textEdited.connect(self._edit_focus)
        self.focus_btn = button("查找", self._find_live, role="tracks")
        self.all_btn = button("全部", lambda: self._set_focus(0))
        self.focus_status = label("", "dim")
        self.focus_status.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.focus_bar.setToolTip("录制时输入行人编号后按回车。仅改变实时预览，录像仍包含所有人。")
        for widget in (self.focus_edit, self.focus_btn, self.all_btn):
            focus.addWidget(widget)
        focus.addWidget(self.focus_status, 1)
        self.live_zone_btn = button("区域统计", None, role="trackOption")
        self.live_zone_btn.setCheckable(True)
        self.live_zone_btn.setToolTip("预览默认区域内全部行人的人数与累计进出人次，延迟一次检测。停止后可自定义区域。")
        self.live_zone_btn.toggled.connect(self._toggle_zone)
        focus.addWidget(self.live_zone_btn)
        self.focus_bar.setEnabled(False)
        left.addWidget(self.focus_bar)
        foot = QHBoxLayout()
        foot.setContentsMargins(s(14), 0, s(14), 0)
        self.info = label("支持 MP4、AVI、MOV、MKV 等本机可解码视频", "dim")
        self.info.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        foot.addWidget(self.info, 1)
        self.replay = button("回放结果", self._replay)
        self.replay.setEnabled(False)
        foot.addWidget(self.replay)
        self.tracks_btn = button("编号搜索 / 轨迹", lambda: self._show_tracks(), role="tracks")
        self.tracks_btn.setEnabled(False)
        self.tracks_btn.setToolTip("跟踪完成后，按行人编号查看完整路线并回放。")
        foot.addWidget(self.tracks_btn)
        self.flow_btn = button("人流统计", lambda: self._show_tracks(flow=True), role="tracks")
        self.flow_btn.setToolTip("自定义区域，统计人数和进出人次，查看人流热力图。")
        self.flow_btn.setEnabled(False)
        foot.addWidget(self.flow_btn)
        left.addLayout(foot)

        self.settings = QFrame()
        self.settings.setObjectName("stats")
        self.settings.setFixedWidth(s(322))
        center.addWidget(self.settings)
        panel = QVBoxLayout(self.settings)
        panel.setContentsMargins(s(18), s(15), s(18), s(15))
        panel.setSpacing(s(8))
        panel.addWidget(label("检测设置", "section"))
        panel.addSpacing(s(3))
        row = QHBoxLayout()
        row.addWidget(label("检测目标", "dim"))
        row.addStretch()
        self.target = Segments(["仅行人", "全部类别"], "检测目标")
        self.target.setToolTip("全部类别包括模型支持的人、车、动物和常见物品等")
        row.addWidget(self.target)
        panel.addLayout(row)
        row = QHBoxLayout()
        row.addWidget(label("输入尺寸", "dim"))
        row.addStretch()
        self.size_choice = Segments(["640", "1280"], "输入尺寸")
        self.size_choice.setToolTip("640 速度较快，1280 更适合观察远处小目标")
        row.addWidget(self.size_choice)
        panel.addLayout(row)
        row = QHBoxLayout()
        row.addWidget(label("置信度阈值", "dim"))
        row.addStretch()
        self.conf = QDoubleSpinBox()
        self.conf.setRange(.01, .99)
        self.conf.setSingleStep(.05)
        self.conf.setValue(.25)
        self.conf.setDecimals(2)
        self.conf.setAlignment(Qt.AlignCenter)
        self.conf.setButtonSymbols(QDoubleSpinBox.NoButtons)
        self.conf.setFixedWidth(s(70))
        row.addWidget(self.conf)
        panel.addLayout(row)
        self.threshold = QSlider(Qt.Horizontal)
        self.threshold.setRange(1, 99)
        self.threshold.setValue(25)
        self.threshold.valueChanged.connect(lambda value: self.conf.setValue(value / 100))
        self.conf.valueChanged.connect(lambda value: self.threshold.setValue(round(value * 100)))
        panel.addWidget(self.threshold)
        panel.addWidget(label("门槛越高，保留的框越少，可能漏检。", "hint"))
        panel.addSpacing(s(4))
        row = QHBoxLayout()
        row.addWidget(label("计算设备", "dim"))
        row.addStretch()
        self.device = Selector()
        self.device.addItems(["自动 · 优先显卡", "CPU"])
        self.device.setMinimumWidth(s(159))
        row.addWidget(self.device)
        panel.addLayout(row)
        self.tracking_options = QFrame()
        options = QVBoxLayout(self.tracking_options)
        options.setContentsMargins(0, s(4), 0, 0)
        options.setSpacing(s(6))
        row = QHBoxLayout()
        self.tracking_btn = button("", None, role="trackOption")
        self.reid_btn = button("", None, role="trackOption")
        for control in (self.tracking_btn, self.reid_btn):
            control.setCheckable(True)
            control.setChecked(True)
            row.addWidget(control, 1)
        self.tracking_btn.setToolTip("给行人分配连续编号，绘制画面中的移动轨迹。关闭后只保存检测结果。")
        self.reid_btn.setToolTip("比较行人外观，辅助判断遮挡后再次出现的行人是否沿用原编号。")
        options.addLayout(row)
        self.tracking_hint = label("", "hint")
        self.tracking_hint.setWordWrap(True)
        options.addWidget(self.tracking_hint)
        self.tracking_btn.toggled.connect(self._tracking_options)
        self.reid_btn.toggled.connect(self._tracking_options)
        panel.addWidget(self.tracking_options)
        panel.addStretch()
        row = QHBoxLayout()
        row.addWidget(label("保存位置", "section"))
        row.addStretch()
        self.output_btn = button("更改目录", self._folder, role="quiet")
        row.addWidget(self.output_btn)
        panel.addLayout(row)
        self.path = QLineEdit(str(self.output))
        self.path.setReadOnly(True)
        self.path.setToolTip(str(self.output))
        panel.addWidget(self.path)
        self.output_note = label("", "hint")
        self.output_note.setWordWrap(True)
        panel.addWidget(self.output_note)
        self._tracking_options()

        line = QHBoxLayout()
        self.status = label("请选择视频，确认设置后开始检测。", "section")
        self.status.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.status.setTextFormat(Qt.PlainText)
        line.addWidget(self.status, 1)
        self.details = label("", "dim")
        line.addWidget(self.details)
        layout.addLayout(line)
        self.progress = QProgressBar()
        self.progress.setTextVisible(False)
        self.progress.setRange(0, 1000)
        self.progress.setValue(0)
        self.progress.setFixedHeight(s(7))
        layout.addWidget(self.progress)
        actions = QHBoxLayout()
        actions.setSpacing(s(10))
        self.open_btn = button("打开结果目录", self._open_results)
        self.open_btn.setEnabled(False)
        actions.addWidget(self.open_btn)
        self.history_btn = button("载入历史轨迹", self._history)
        self.history_btn.setToolTip("选择以往的跟踪结果文件夹，无需重新检测。")
        actions.addWidget(self.history_btn)
        actions.addStretch()
        self.stop_btn = button("停止检测", self._stop)
        self.stop_btn.setEnabled(False)
        self.start_btn = button(" 开始检测", self._start, "detect", "export", s(18), "#ffffff")
        self.start_btn.setEnabled(False)
        self.start_btn.setMinimumWidth(s(145))
        actions.addWidget(self.stop_btn)
        actions.addWidget(self.start_btn)
        layout.addLayout(actions)
        self.input_mode.currentIndexChanged.connect(self._input_changed)
        self.camera_id.valueChanged.connect(self._input_changed)
        self.camera_api.currentIndexChanged.connect(self._input_changed)
        self.stop_timeout = QTimer(self)
        self.stop_timeout.setSingleShot(True)
        self.stop_timeout.timeout.connect(self._stop_timeout)

    @property
    def live(self):
        return self.input_mode.currentIndex() == 1

    def _tracking_options(self):
        enabled = self.tracking_btn.isChecked()
        self.reid_btn.setEnabled(enabled)
        appearance = enabled and self.reid_btn.isChecked()
        self.tracking_btn.setText("行人跟踪 · " + ("开" if enabled else "关"))
        self.reid_btn.setText("ReID · " + ("开" if appearance else "关"))
        self.tracking_hint.setText("仅跟踪行人，结合位置和外观分配编号。" if appearance else
                                   "仅按位置和运动跟踪行人，不比较外观。" if enabled else
                                   "仅检测，不生成行人编号和轨迹。")
        if not enabled:
            note = "每次新建独立文件夹，保存带框视频（无声）、检测明细、逐帧统计和参数。"
        elif self.live:
            note = "本机保存无声原片和全员轨迹录像、检测表及编号索引。实时聚焦仅影响预览。"
        else:
            note = "分别保存带框和带轨迹的无声视频、逐帧数据及编号索引。请保留原片以便搜索回放。"
        self.output_note.setText(note)
        self.focus_bar.setVisible(self.live and enabled and not self.result_dir)
        self.focus_status.setText("开始录制后可按编号查找")

    def _edit_focus(self):
        self.focus_error = False

    def _find_live(self):
        match = re.fullmatch(r"[TtＴｔ]?\s*(\d{1,12})", self.focus_edit.text().strip())
        if not match or int(match[1]) == 0:
            self.focus_error = True
            self.focus_status.setText("请输入正整数编号，如 T012")
            self.focus_edit.setFocus()
            self.focus_edit.selectAll()
            return
        self._set_focus(int(match[1]))

    def _set_focus(self, key):
        if not (self.live and self.process and self.run_tracking and self.stop_btn.isEnabled()):
            return
        if key != self.focus_id:
            # The worker sees either the previous number or the complete new one.
            path = self.result_dir / "focus.txt"
            tmp = path.with_suffix(".tmp")
            try:
                tmp.write_text(str(key), encoding="ascii")
                tmp.replace(path)
            except OSError:
                self.focus_error = True
                self.focus_status.setText("切换失败，请重试")
                return
            self.focus_id = key
        self.focus_error = False
        self.focus_edit.setText(f"T{key:03d}" if key else "")
        self.focus_edit.selectAll()
        self.focus_status.setText(f"正在查找 T{key:03d}…" if key else "正在显示全部…")

    def _live_status(self, data):
        self.preview.zone_counts = data.get("zone_counts")
        if self.focus_error or data.get("focus", 0) != self.focus_id:
            return
        key = self.focus_id
        ids = data.get("active_ids", [])
        count = data.get("tracks", 0)
        if not key:
            hint = f"当前 {len(ids)} 人   ·   累计 {count} 个编号"
        elif key in ids:
            hint = f"T{key:03d}   ·   正在跟踪"
        elif key > count:
            hint = f"T{key:03d}   ·   该编号尚未出现"
        else:
            hint = f"T{key:03d}   ·   暂时未匹配"
        self.focus_status.setText(hint)

    def _toggle_zone(self, enabled):
        self.preview.show_zone = enabled
        self.preview.update()

    def _input_changed(self):
        if self.process:
            return
        self._stop_player()
        self.result_dir = None
        self.replay_name = "annotated.mp4"
        self.tracks_btn.setEnabled(False)
        self.flow_btn.setEnabled(False)
        self.focus_id = 0
        self.focus_edit.clear()
        self._tracking_options()
        self.replay.setEnabled(False)
        self.open_btn.setEnabled(False)
        self.devices.setVisible(self.live)
        self.choose_btn.setVisible(not self.live)
        self.start_btn.setEnabled(self.live or self.source is not None)
        self.details.clear()
        self.progress.setValue(0)
        self.mode.setStyleSheet("")
        self.filename.setToolTip("")
        self.preview.pix = QPixmap()
        if self.live:
            self.setWindowTitle("摄像头实时检测  ·  YOLO11s")
            self.mode.setText("摄像头未启动")
            self.filename.setText(f"设备 {self.camera_id.value()}   ·   {self.camera_api.currentText()}")
            self.preview.hint = "点击「开始检测并保存」后才会启用摄像头"
            self.info.setText("本机无声录像，停止后释放摄像头。")
            self.status.setText("准备就绪  ·  请确认设备编号")
            self.start_btn.setText(" 开始检测并保存")
        else:
            self.setWindowTitle("导入视频检测  ·  YOLO11s")
            self.mode.setText("原片预览")
            self.start_btn.setText(" 开始检测")
            self.preview.hint = "选择本地视频后，这里会显示第一帧"
            if self.source:
                self.preview.show_frame(self.original)
                self.filename.setText(self.source.name)
                self.filename.setToolTip(str(self.source))
                self.info.setText(self.source_info)
                self.status.setText("视频已就绪")
            else:
                self.status.setText("请选择视频，确认设置后开始检测。")
                self.filename.setText("尚未选择视频")
                self.info.setText("支持 MP4、AVI、MOV、MKV 等本机可解码视频")
        self.preview.update()

    def _stop_timeout(self):
        if self.process:
            self.status.setText("设备未响应，正在结束检测进程…")
            self.process.kill()

    def _choose(self):
        filename, _ = QFileDialog.getOpenFileName(
            self, "选择本地视频", str(self.source.parent if self.source else Path.home()/"Videos"),
            VIDEO_FILTER)
        if not filename:
            return
        source = Path(filename)
        if not source.is_file():
            QMessageBox.warning(self, "无法导入", "请选择存在的本地视频文件。")
            return
        self._stop_player()
        cap = cv2.VideoCapture(str(source))
        try:
            ok, image = cap.read()
            if not ok:
                raise ValueError("无法读取视频，请检查文件或改用 H.264 编码的 MP4。")
            fps = cap.get(cv2.CAP_PROP_FPS)
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if not 0 < fps < float("inf"):
                raise ValueError("视频未提供有效帧率，请重新编码后导入。")
        except (ValueError, cv2.error) as exc:
            QMessageBox.warning(self, "无法导入", str(exc))
            return
        finally:
            cap.release()
        self.source = source
        self.original = image
        count = f"  ·  {total:,} 帧  ·  约 {total/fps:.1f} 秒" if total > 0 else ""
        self.source_info = f"{image.shape[1]} × {image.shape[0]}  ·  {fps:.2f} fps{count}"
        self._input_changed()

    def _folder(self):
        initial = self.output if self.output.is_dir() else self.output.parent
        dest = QFileDialog.getExistingDirectory(self, "选择结果保存位置", str(initial))
        if dest:
            self.output = Path(dest)
            self.path.setText(str(dest))
            self.path.setToolTip(str(dest))

    def _start(self):
        if self.process or (not self.live and not self.source):
            return
        self._stop_player()
        weights = ROOT.parent/"yolo11s.pt"
        if not weights.is_file() or (not self.live and not self.source.is_file()):
            QMessageBox.warning(self, "文件缺失", f"请检查视频和权重是否存在。\n{self.source}\n{weights}")
            return
        try:
            # Ultralytics falls back to the program directory if this parent is absent.
            yolo_cache = Path(tempfile.gettempdir())/"URP_YOLO"
            (yolo_cache/"Ultralytics").mkdir(parents=True, exist_ok=True)
            self.output.mkdir(parents=True, exist_ok=True)
            name = f"摄像头{self.camera_id.value()}" if self.live else self.source.stem[:38]
            stem = name + datetime.now().strftime("_%Y%m%d_%H%M%S_")
            folder = Path(tempfile.mkdtemp(prefix=stem, dir=str(self.output)))
        except OSError as exc:
            QMessageBox.warning(self, "无法创建结果目录", f"请更改保存位置后重试。\n{exc}")
            return
        self.result_dir = folder
        self.cancel = folder/".stop"
        self.replay_name = "annotated.mp4"
        self.tracks_btn.setEnabled(False)
        self.flow_btn.setEnabled(False)
        self.tracking_stage = False
        self.run_tracking = self.tracking_btn.isChecked()
        self.run_reid = self.run_tracking and self.reid_btn.isChecked()
        if self.live:
            self.focus_id = 0
            self.focus_error = False
            self.focus_edit.clear()
            self.focus_status.setText("准备跟踪   ·   录像保留全部行人")
            self.preview.pix = QPixmap()
            self.preview.hint = "启动中，稍后将显示实时检测结果"
            self.preview.update()
            self.info.setText("准备录制  ·  仅保存本地无声视频和检测数据")
        else:
            self.preview.show_frame(self.original)
        self.open_btn.setEnabled(False)
        self.replay.setEnabled(False)
        self.mode.setText("正在准备" if self.live else "检测预览")
        self.progress.setRange(0, 0)
        self.details.clear()
        self.status.setText("正在启动检测…")
        self._busy(True)
        args = ["-B", "-u", "-X", "utf8", str(WORKER), "--folder", str(folder),
                "--cancel", str(self.cancel), "--weights", str(weights),
                "--conf", str(self.conf.value()), "--size", self.size_choice.currentText(),
                "--target", ("person" if not self.target.currentIndex() else "all")]
        if self.live:
            args += ["--camera", str(self.camera_id.value()), "--backend", self.camera_api.currentData(),
                     "--watch-dialog"]
        else:
            args += ["--source", str(self.source)]
        exe = Path(sys.executable)
        if exe.name.lower() == "pythonw.exe":
            exe = exe.with_name("python.exe")
        if self.live and self.run_tracking:
            args.append("--tracking")
            if self.run_reid:
                args += ["--reid-python", str(exe)]
        alternate = Path(self.cfg.get("video", "detector_python", default="")).expanduser()
        if self.device.currentIndex() == 1:
            args.append("--cpu")
        elif alternate.is_file() and alternate.resolve() != exe.resolve():
            exe = alternate
            if self.cfg.get("video", "share_gui_packages", default=False):
                args += ["--packages", str(Path(sys.prefix)/"Lib/site-packages")]

        env = QProcessEnvironment.systemEnvironment()
        for key, value in {"YOLO_OFFLINE": "true", "YOLO_AUTOINSTALL": "false",
                           "YOLO_CONFIG_DIR": str(yolo_cache),
                           "OMP_NUM_THREADS": "2", "PYTHONIOENCODING": "utf-8"}.items():
            env.insert(key, value)
        self._launch(exe, args, env)

    def _launch(self, exe, args, env):
        self.done = {}
        self.err = b""
        proc = self.process = QProcess(self)
        proc.setWorkingDirectory(str(ROOT))
        proc.setProcessEnvironment(env)
        proc.readyReadStandardOutput.connect(self._read)
        proc.readyReadStandardError.connect(self._read_err)
        proc.finished.connect(self._finished)
        proc.errorOccurred.connect(self._error)
        proc.start(str(exe), args)

    def _start_tracking(self):
        # OpenVINO and SciPy belong to the GUI Python, not the CUDA detector environment.
        self.detection_result = self.done
        self.tracking_stage = True
        self.status.setText("2/2   正在加载行人跟踪模型…" if self.run_reid else "2/2   正在整理行人检测框…")
        self.mode.setText("跟踪预览")
        self.details.clear()
        self.progress.setRange(0, 1000)
        self.progress.setValue(500)
        self.stop_btn.setText("停止跟踪")
        exe = Path(sys.executable)
        if exe.name.lower() == "pythonw.exe":
            exe = exe.with_name("python.exe")
        args = ["-B", "-u", "-X", "utf8", str(TRACK_WORKER), "--source", str(self.source),
                "--folder", str(self.result_dir), "--cancel", str(self.cancel)]
        if self.run_reid:
            args.append("--reid")
        env = QProcessEnvironment.systemEnvironment()
        env.insert("PYTHONIOENCODING", "utf-8")
        self._launch(exe, args, env)

    def _busy(self, busy):
        searching = self.live and self.run_tracking and busy
        if not searching:
            self.live_zone_btn.setChecked(False)
            self.preview.zone_counts = None
        self.focus_bar.setVisible(searching)
        self.focus_bar.setEnabled(searching)
        self.tracks_btn.setVisible(not (self.live and busy))
        self.flow_btn.setVisible(not (self.live and busy))
        self.replay.setVisible(not (self.live and busy))
        self.input_mode.setEnabled(not busy)
        self.devices.setEnabled(not busy)
        self.choose_btn.setEnabled(not busy)
        self.history_btn.setEnabled(not busy)
        self.stop_btn.setText("停止并保存" if self.live and busy else "停止检测")
        self.start_btn.setEnabled(not busy)
        self.settings.setEnabled(not busy)
        self.stop_btn.setEnabled(busy)

    def _stop(self):
        if not self.process:
            return
        if self.live:
            self.focus_bar.setEnabled(False)
            self.process.closeWriteChannel()
            self.stop_timeout.start(15000)
        try:
            self.cancel.touch()
        except OSError as exc:
            if not self.live:
                QMessageBox.warning(self, "停止失败", str(exc))
                return
        self.status.setText("正在停止跟踪，保留原检测结果…" if self.tracking_stage else "正在停止并保存已检测的帧…")
        self.stop_btn.setEnabled(False)

    def _read_err(self):
        self.err = (self.err + bytes(self.process.readAllStandardError()))[-3000:]

    def _read(self):
        proc = self.process
        while proc and proc.canReadLine():
            line = bytes(proc.readLine())
            if not line.startswith(b"URP:"):
                continue
            try:
                data = json.loads(line[4:])
            except ValueError:
                continue
            if data["event"] == "end":
                self.done = data
            elif not self.stop_btn.isEnabled():
                continue
            elif data["event"] == "status":
                self.status.setText(self._prefix() + data["message"])
            elif data["event"] == "progress":
                n, total = data["frames"], data["total"]
                if total:
                    self.progress.setRange(0, 1000)
                    units = 500 if self.run_tracking else 1000
                    fraction = data.get("fraction", n/total)
                    self.progress.setValue(min(999, (500 if self.tracking_stage else 0) + round(fraction*units)))
                if self.live:
                    if self.run_tracking:
                        self._live_status(data)
                    self.mode.setText("●  正在录制")
                    self.mode.setStyleSheet("color:#ff8291;")
                    duration = int(data["elapsed"])
                    self.info.setText(f"{data['width']} × {data['height']}   ·   已录制 "
                                      f"{duration//60:02d}:{duration%60:02d}   ·   无声" +
                                      ("   ·   全员统计，延迟一次检测" if self.preview.show_zone else ""))
                pos = f"{n:,} / {total:,} 帧" if total else f"{n:,} 帧"
                phase = data.get("stage", "跟踪中") if self.tracking_stage else "检测中"
                if self.live and self.run_tracking:
                    phase = self._live_method(data)
                self.status.setText(f"{self._prefix()}{phase}   {pos}   ·   本帧 {data['count']} 框")
                self.details.setText(f"{data['device']}   ·   {data['speed']:.1f} 帧/秒   ·   累计 {data['boxes']:,} 框")
                if data["preview"]:
                    self.preview.pix.loadFromData(base64.b64decode(data["preview"]), "JPG")
                    self.preview.update()

    def _live_method(self, data):
        if data.get("reid_interrupted") or (self.run_reid and not data.get("reid")):
            return "ReID 中断，已切换运动跟踪"
        return "ReID 跟踪" if data.get("reid") else "运动跟踪"

    def _prefix(self):
        if self.live or not self.run_tracking:
            return ""
        return "2/2   " if self.tracking_stage else "1/2   "

    def _error(self, error):
        if error == QProcess.FailedToStart:
            self.done = {"error": self.process.errorString()}
            self._finished(-1)

    def _finished(self, code):
        if not self.process or (self.sender() is not None and self.sender() is not self.process):
            return
        self._read()
        self._read_err()
        self.stop_timeout.stop()
        self.process.deleteLater()
        data = self.done
        cancelled = self.cancel.is_file() or self.close_when_stopped
        if (not self.live and self.run_tracking and not self.tracking_stage and not code and
                data.get("status") == "completed" and not cancelled):
            self._start_tracking()
            return
        self.process = None
        self._busy(False)
        self.start_btn.setText(" 开始检测并保存" if self.live else " 重新检测")
        if self.live:
            self.mode.setStyleSheet("")
            self.mode.setText("摄像头已关闭")
            self.preview.hint = "点击「开始检测并保存」后才会启用摄像头"
            self.preview.update()
            self.info.setText("摄像头已关闭")
        self.open_btn.setEnabled(True)
        self.open_btn.setToolTip(str(self.result_dir))
        try:
            self.cancel.unlink(missing_ok=True)
            if self.live and self.run_tracking:
                (self.result_dir/"focus.txt").unlink(missing_ok=True)
        except OSError:
            pass
        self.progress.setRange(0, 1000)
        if self.tracking_stage:
            self._tracking_finished(code, data)
            return
        if code or data.get("status") not in ("completed", "cancelled", "partial"):
            self.status.setText("检测失败，请检查提示后重试")
            self.details.clear()
            message = data.get("error") or self.err.decode("utf-8", "replace").strip() or f"进程异常退出 ({code})"
            tip = ("请先确认摄像头空闲、允许桌面应用访问相机，或切换编号及采集接口。"
                   if self.live else "请检查文件、保存位置或检测环境。")
            if self.live and self.run_reid and ("ReID" in message or "OpenVINO" in message):
                tip = "请检查 ReID 模型与运行库，也可关闭 ReID 后重试。"
            else:
                tip += "显卡异常时可切换 CPU 重试。"
            QMessageBox.warning(self, "检测失败", f"{tip}\n{message[-650:]}")
            if self.close_when_stopped:
                self.reject()
            return
        n, total = data["frames"], data["reported_frames"]
        completed = data["status"] == "completed"
        self.progress.setValue(1000 if completed else min(999, round(1000*n/max(1,total))))
        self.replay.setEnabled(n > 0)
        if self.live:
            if n:
                self.mode.setText("结果预览")
                self.info.setText(f"摄像头已关闭   ·   录像 {data['duration_s']:.1f} 秒   ·   已检测 {n:,} 帧")
        else:
            self.mode.setText("结果预览" if n else "原片预览")
        reason = {"completed": "检测完成", "cancelled": "已停止", "partial": "部分完成"}[data["status"]]
        if not self.live and self.run_tracking and completed and cancelled:
            reason = "已停止跟踪，检测完成"
        if self.live and n and data.get("tracking"):
            count = data["tracks"]
            self.tracks_btn.setEnabled(count > 0)
            self.flow_btn.setEnabled(count > 0)
            method = self._live_method(data)
            summary = f"{count:,} 个轨迹编号" if count else "未形成连续行人轨迹"
            self.status.setText(f"{reason}   ·   {method}   ·   {summary}")
        elif self.live and n:
            self.status.setText(f"{reason}   ·   录像已保存   ·   累计 {data['boxes']:,} 框")
        else:
            self.status.setText(f"{reason}   ·   已保存 {n:,} 帧   ·   累计 {data['boxes']:,} 框")
        self.details.setText(f"YOLO {data['imgsz']}   ·   阈值 {data['conf']:.2f}   ·   {data.get('device_name','')}")
        if data.get("warning"):
            QMessageBox.warning(self, "部分完成", data["warning"])
        if self.close_when_stopped:
            self.reject()

    def _tracking_finished(self, code, data):
        self.tracking_stage = False
        self.replay.setEnabled((self.result_dir/"annotated.mp4").is_file())
        if (not code and data.get("status") == "completed" and data.get("tracking") and
                all((self.result_dir/name).is_file() for name in ("tracked.mp4", "tracks.csv"))):
            count = data["tracks"]
            self.replay_name = "tracked.mp4" if count else "annotated.mp4"
            self.replay.setEnabled(True)
            self.progress.setValue(1000)
            self.mode.setText("轨迹预览" if count else "检测结果")
            self.tracks_btn.setEnabled(count > 0)
            self.flow_btn.setEnabled(count > 0)
            self.status.setText(f"跟踪完成   ·   {data['frames']:,} 帧   ·   {count:,} 个轨迹编号" if count else
                                "未形成连续行人轨迹，可回放检测结果。")
            method = "ReID 外观辅助" if data["reid"] else "运动跟踪"
            self.details.setText(f"YOLO {data['imgsz']}   ·   {method}   ·   {data['tracked_boxes']:,} 个框已关联")
        else:
            # Even a failed second pass leaves the complete detection export usable.
            self.done = self.detection_result
            self.mode.setText("检测结果")
            self.preview.show_frame(self.original)
            self.details.setText(f"YOLO {self.done['imgsz']}   ·   {self.done['frames']:,} 帧已保存")
            if data.get("status") == "cancelled":
                self.status.setText("跟踪已停止   ·   可回放检测结果")
            else:
                self.status.setText("跟踪失败   ·   可回放检测结果")
                error = data.get("error") or self.err.decode("utf-8", "replace").strip() or "跟踪结果不完整。"
                QMessageBox.warning(self, "跟踪失败", f"检测文件已保留。\n{error[-650:]}")
        if self.close_when_stopped:
            self.reject()

    def _history(self):
        if self.process:
            return
        initial = self.output if self.output.is_dir() else self.output.parent
        selected = QFileDialog.getExistingDirectory(self, "选择包含 tracks.csv 的跟踪结果目录", str(initial))
        if selected:
            self._show_tracks(Path(selected))

    @staticmethod
    def _saved_source(folder, data):
        # Result files may be copied to another machine. Never treat metadata as a URL.
        for value in (data.get("source"), data.get("source_path")):
            if not isinstance(value, str) or not value or "\x00" in value:
                continue
            if value.replace("\\", "/").startswith("//") or "://" in value:
                continue
            path = Path(value)
            if path.suffix.lower() not in (".mp4", ".avi", ".mov", ".mkv", ".m4v", ".webm",
                                           ".wmv", ".mpg", ".mpeg", ".ts"):
                continue
            if value == path.name:
                path = folder/path
            elif not path.is_absolute():
                continue
            if path.is_file():
                return path
        return None

    def _show_tracks(self, folder=None, *, flow=False):
        if self.process:
            return
        self._stop_player()
        focus = self.focus_id if self.live and folder is None else 0
        try:
            if folder is None:
                folder = self.result_dir
                if not folder:
                    return
                source = folder/"capture.mp4" if self.live else self.source
            else:
                with (folder/"summary.json").open(encoding="utf-8-sig") as stream:
                    data = json.load(stream)
                if (not isinstance(data, dict) or not data.get("tracking") or
                        not (folder/"tracks.csv").is_file()):
                    raise ValueError("请选择完整的行人跟踪结果目录，需包含 summary.json 和 tracks.csv。")
                if data.get("status") != "completed" and not (
                        data.get("source_type") == "camera" and data.get("status") == "partial"):
                    raise ValueError("跟踪结果未保存完成，请选择其他目录。")
                source = self._saved_source(folder, data)
            if not source or not source.is_file():
                name, _ = QFileDialog.getOpenFileName(self, "请选择这次检测的原始视频", str(folder), VIDEO_FILTER)
                if not name:
                    return
                source = Path(name)
                if not source.is_file():
                    raise ValueError("请选择本地原始视频。")
            if flow:
                from app.flow_dialog import FlowDialog
                dialog = FlowDialog(self, source, folder)
            else:
                from app.single_dialog import SingleTrackDialog
                dialog = SingleTrackDialog(self, source, folder)
                if focus and focus in dialog.paths:
                    dialog.search_edit.setText(str(focus))
                    dialog.find_track()
            dialog.exec_()
            dialog.deleteLater()
        except (OSError, ValueError, RuntimeError, TypeError, KeyError, IndexError, csv.Error, cv2.error) as exc:
            QMessageBox.warning(self, "无法载入人流统计" if flow else "无法载入轨迹", str(exc))

    def _open_results(self):
        if self.result_dir and not QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.result_dir))):
            QMessageBox.information(self, "结果位置", str(self.result_dir))

    def _stop_player(self):
        self.timer.stop()
        if self.player is not None:
            self.player.release()
            self.player = None
        self.replay.setText("回放结果")

    def _replay(self):
        if self.player is None:
            self.player = cv2.VideoCapture(str(self.result_dir/self.replay_name))
            if not self.player.isOpened():
                self._stop_player()
                QMessageBox.warning(self, "回放失败", f"请检查已保存的 {self.replay_name} 是否存在。")
                return
        if self.timer.isActive():
            self.timer.stop()
            self.replay.setText("继续播放")
        else:
            self.timer.start(max(1, round(1000/self.done["fps"])))
            self.replay.setText("暂停")
            self._play_frame()

    def _play_frame(self):
        ok, frame = self.player.read()
        if ok:
            self.preview.show_frame(frame)
        else:
            self._stop_player()

    def reject(self):
        if self.process:
            if self.live:
                self.close_when_stopped = True
                if self.stop_btn.isEnabled():
                    self._stop()
                return
            prompt = "停止跟踪并保留已完成的检测结果吗？" if self.tracking_stage else "停止检测并保存已处理的部分吗？"
            if self.stop_btn.isEnabled() and QMessageBox.question(
                    self, "正在处理", prompt,
                    QMessageBox.Yes | QMessageBox.No, QMessageBox.No) == QMessageBox.Yes:
                self._stop()
            return
        self._stop_player()
        super().reject()

    def _shutdown(self):
        self._stop_player()
        if self.process:
            proc = self.process
            self._stop()
            if not proc.waitForFinished(12000):
                proc.kill()
                proc.waitForFinished(2000)
