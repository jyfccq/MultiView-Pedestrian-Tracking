"""Read-only synchronized camera groups and pairwise verification for Wildtrack."""
from pathlib import Path
import re

from PyQt5.QtCore import Qt, QRectF, QThreadPool, pyqtSlot
from PyQt5.QtGui import QColor, QPainter, QPen
from PyQt5.QtWidgets import (QDialog, QFileDialog, QHBoxLayout, QHeaderView, QMessageBox,
                             QGraphicsItem, QStackedWidget, QVBoxLayout, QWidget)

from app.fusion import export_groups
from app.fusion_eval import check_frame, evaluate_fusion, write_csv
from app.location_dialog import CSS, InspectMap, EvaluationJob, fill, table
from app.location_layer import group_color, marker
from app.main_widgets import button, label, u


class Members(QWidget):
    """Show the selected group's original camera regions without saving crops."""
    def __init__(self, grid):
        super().__init__()
        self.grid = grid
        self.group = None
        self.setMinimumHeight(u(114))
        self.setMaximumHeight(u(196))

    def paintEvent(self, event):
        if self.group is None:
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.SmoothPixmapTransform)
        painter.setRenderHint(QPainter.Antialiasing)
        people = self.group.members
        gap = u(6)
        width = min(u(126), (self.width() - (len(people)-1)*gap)/len(people))
        painter.setPen(Qt.NoPen)
        font = self.font()
        font.setPixelSize(u(12))
        font.setBold(True)
        painter.setFont(font)
        for i, pt in enumerate(people):
            frame = QRectF(i*(width+gap), 0, width, self.height())
            painter.setPen(Qt.NoPen)
            painter.setBrush(QColor("#18263a"))
            painter.drawRoundedRect(frame, u(7), u(7))
            header = QRectF(frame.left(), 0, width, u(25))
            painter.setPen(QColor(group_color(self.group)))
            painter.drawText(header, Qt.AlignCenter, f"C{pt.camera+1}   #{pt.number}")
            canvas = self.grid.canvas(pt.camera+1)
            pix = canvas.original_pixmap
            if pix is None or pt.number > len(canvas._boxes):
                continue
            box = canvas._boxes[pt.number-1].rect()
            pad = max(2., box.width()*.08)
            crop = box.adjusted(-pad, -pad, pad, pad).intersected(QRectF(pix.rect()))
            if crop.isEmpty():
                continue
            target = frame.adjusted(4, u(25), -4, -u(5))
            scale = min(target.width()/crop.width(), target.height()/crop.height())
            image = QRectF(0, 0, crop.width()*scale, crop.height()*scale)
            image.moveCenter(target.center())
            painter.drawPixmap(image, pix, crop)
        painter.end()


class FusionDialog(QDialog):
    def __init__(self, parent, layer):
        super().__init__(parent)
        self.setObjectName("locations")
        self.setWindowTitle("Wildtrack · 多视角匹配")
        self.setWindowModality(Qt.WindowModal)
        self.setWindowFlag(Qt.WindowMaximizeButtonHint, True)
        self.setWindowFlag(Qt.WindowContextHelpButtonHint, False)
        self.setAttribute(Qt.WA_DeleteOnClose)
        self.setStyleSheet(re.sub(r"(\d+)px", lambda m: f"{u(int(m[1]))}px", CSS))
        area = parent.screen().availableGeometry()
        self.resize(min(u(1240), area.width()-36), min(u(770), area.height()-68))
        self.cfg = parent.ds.current_cfg
        self.source = parent._detection_source_label
        self.frame = layer.frame
        self.radius = layer.radius.currentData()
        self.groups = list(layer.groups)
        self.invalid = list(layer.invalid)
        self.check_warning = ""
        try:
            self.checks = check_frame(self.cfg, self.frame, self.groups,
                                      parent.mask_loader.get_detections(self.frame),
                                      parent.ds.get_detection_canvas)
        except (OSError, ValueError, TypeError, KeyError, IndexError) as exc:
            self.check_warning = f"当前帧标注无法读取，{exc}"
            self.checks = {g.label: "未核对" for g in self.groups if g.multi}
        self.busy = False
        self.stats = None
        self.markers = {}
        self.selected = None
        self.projector = layer.projector
        self.focus = "全部视角"
        shown = [c.camera_id for c in parent.camera_grid.camera_canvases() if not c.isHidden()]
        if len(shown) == 1:
            self.focus = f"含 C{shown[0]} 的组"
        root = QVBoxLayout(self)
        root.setContentsMargins(u(19), u(16), u(19), u(14))
        root.setSpacing(u(12))
        header = QHBoxLayout()
        header.addWidget(label("多视角匹配", "title"))
        header.addSpacing(u(14))
        self.tabs = []
        for i, text in enumerate(("本帧分组", "匹配评估")):
            tab = button(text, lambda index=i: self.switch(index))
            tab.setCheckable(True)
            self.tabs.append(tab)
            header.addWidget(tab)
        header.addStretch()
        self.export = button("导出 CSV", self.save, role="export")
        header.addWidget(self.export)
        header.addWidget(button("返回主界面", self.reject))
        root.addLayout(header)
        self.info = label("")
        self.info.setWordWrap(True)
        root.addWidget(self.info)
        self.pages = QStackedWidget()
        root.addWidget(self.pages, 1)
        self.hint = label("", "muted")
        self.hint.setWordWrap(True)
        root.addWidget(self.hint)
        self._build_groups(parent.camera_grid)
        self._build_metrics()
        self.switch(0)

    def _build_groups(self, grid):
        page = QWidget()
        self.pages.addWidget(page)
        body = QHBoxLayout(page)
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(u(16))
        self.map = InspectMap(self.cfg["top_scale"])
        self.map.setMinimumWidth(u(210))
        pix = grid.top_canvas.original_pixmap
        self.map.original_pixmap = pix
        self.map._pixmap_item.setPixmap(pix)
        self.map.scene().setSceneRect(QRectF(pix.rect()))
        body.addWidget(self.map, 9)
        side = QVBoxLayout()
        side.setSpacing(u(10))
        body.addLayout(side, 11)
        self.coords = table(["组号", "相机", "间距", "X (m)", "Y (m)", "标注核对"])
        self.coords.setMinimumWidth(u(535))
        self.coords.horizontalHeaderItem(5).setToolTip(
            "一致表示整组都匹配同一名标注行人。误合表示至少两人。待核实表示有框未匹配且无法确定误合。")
        header = self.coords.horizontalHeader()
        header.setSectionResizeMode(1, header.Fixed)
        header.resizeSection(1, u(170))
        self.coords.setRowCount(len(self.groups))
        side.addWidget(self.coords, 3)
        self.selection = label("当前视图没有可投影的检测框")
        self.selection.setWordWrap(True)
        side.addWidget(self.selection)
        self.members = Members(grid)
        side.addWidget(self.members, 2)
        for i, g in enumerate(self.groups):
            color = group_color(g)
            xy = self.projector.to_map(*g.world)
            if 0 <= xy[0] < pix.width() and 0 <= xy[1] < pix.height():
                item = marker(self.map.scene(), xy, g, 6 if g.multi else 3, color)
                item.setData(0, i)
                item.setZValue(5 if g.multi else 3)
                self.markers[i] = item
            spread = f"{g.diameter_cm:.0f} cm" if g.multi else "单路"
            coords = [f"{v/100:.2f}" for v in g.world] if i in self.markers else ["图外", "图外"]
            verdict = self.checks.get(g.label, "—")
            fill(self.coords, i, [g.label, g.cameras, spread, *coords, verdict], color)
            ink = {"一致": "#60e5be", "误合": "#ff8096", "待核实": "#f6c975"}
            self.coords.item(i, 5).setForeground(QColor(ink.get(verdict, "#9eafc8")))
            self.coords.item(i, 0).setToolTip(g.description())
        r = u(11)
        self.ring = self.map.scene().addEllipse(-r, -r, 2*r, 2*r, QPen(QColor("#ffffff"), 2))
        self.ring.setFlag(QGraphicsItem.ItemIgnoresTransformations)
        self.ring.setZValue(9)
        self.ring.hide()
        self.coords.currentCellChanged.connect(self.select)
        self.map.picked.connect(self.coords.selectRow)
        if self.groups:
            self.coords.selectRow(next(iter(self.markers), 0))

    def select(self, row, *_):
        if not 0 <= row < len(self.groups):
            return
        if self.selected in self.markers:
            self.markers[self.selected].setZValue(5 if self.groups[self.selected].multi else 3)
        self.selected = row
        g = self.groups[row]
        self.members.group = g
        self.members.update()
        point = self.markers.get(row)
        self.ring.setVisible(point is not None)
        if point is not None:
            point.setZValue(8)
            self.ring.setPos(point.pos())
            self.map.ensureVisible(point)
        mode = f"{len(g.members)} 路匹配" if g.multi else "单路保留"
        x, y = g.world
        location = ("在底图外，定位可能不准" if point is None else f"X {x/100:.2f} m     Y {y/100:.2f} m")
        self.selection.setText(f"{g.label}    ·    {mode}    ·    {location}")

    def _build_metrics(self):
        page = QWidget()
        self.pages.addWidget(page)
        stack = QVBoxLayout(page)
        stack.setContentsMargins(0, 0, 0, 0)
        stack.setSpacing(u(10))
        stack.addWidget(label("跨相机点对  ·  同一个人是否分到了同一组"))
        self.pairs = table(["检测源", "可判断对", "无法判断", "正确合并", "误合", "误拆", "精确率", "召回率", "F1"])
        stack.addWidget(self.pairs, 1)
        note = label("仅对两个框都能与标注匹配的点对计分。误合指不同人分到同一组，误拆指同一个人被分开。", "muted")
        note.setWordWrap(True)
        stack.addWidget(note)
        stack.addSpacing(u(8))
        stack.addWidget(label("融合位置  ·  整组都与同一名标注行人匹配时的地面误差"))
        self.locations = table(["检测源", "符合条件的组", "中位误差", "平均误差", "P90 误差", "≤ 50 cm"])
        for widget in (self.pairs, self.locations):
            widget.verticalHeader().setSectionResizeMode(QHeaderView.Stretch)
        stack.addWidget(self.locations, 1)
        self.progress = label("", "muted")
        self.progress.setWordWrap(True)
        stack.addWidget(self.progress)

    def switch(self, index):
        self.pages.setCurrentIndex(index)
        for i, b in enumerate(self.tabs):
            b.setChecked(index == i)
        self.export.setEnabled(index == 0 or self.stats is not None)
        if not index:
            n = sum(g.multi for g in self.groups)
            self.info.setText(f"第 {self.frame} 帧   ·   {self.source}   ·   {self.focus}   ·   间距 ≤ {self.radius} cm"
                              f"      /      多路 {n} 组   ·   单路 {len(self.groups)-n} 点   ·   无法投影 {len(self.invalid)} 框")
            self.hint.setText(self.check_warning or (
                "点选地图或表格可查看各路原图。彩色 G 为多路组，灰色 S 为单路点。组号仅本帧有效。"
                "标注只作事后核对，待核实表示证据不足。组数不能直接当作人数。"))
            return
        self.info.setText(f"Wildtrack   ·   400 帧 × 7 路   ·   最大间距 {self.radius} cm   ·   YOLO ≥ 0.15   ·   标注匹配 IoU ≥ 0.50")
        self.hint.setText("标注只用于事后判分。点对指标未计入漏检和无法判断的点对，定位误差只统计可核实且正确的多路组。")
        if self.stats is None and not self.busy:
            self.busy = True
            self.progress.setText("正在独立分组并核对 400 帧的结果…")
            job = EvaluationJob(self.cfg, evaluate_fusion, self.radius)
            job.signals.done.connect(self.evaluated, Qt.QueuedConnection)
            QThreadPool.globalInstance().start(job)

    @pyqtSlot(object, str)
    def evaluated(self, rows, error):
        self.busy = False
        if rows is None:
            self.progress.setText(f"评估失败，{error}。点击匹配评估重试。")
            return
        self.stats = rows
        self.pairs.setRowCount(len(rows))
        self.locations.setRowCount(len(rows))
        def percent(value):
            return "—" if value is None else f"{value:.2%}"
        for i, s in enumerate(rows):
            counts = [s.tp+s.fp, s.unknown_pairs, s.tp, s.fp, s.fn]
            fill(self.pairs, i, [s.source, *[f"{v:,}" for v in counts],
                                 percent(s.precision), percent(s.recall), percent(s.f1)], "#7ce7d0")
            errors = ["—" if v is None else f"{v:.2f} cm" for v in (s.median_cm, s.mean_cm, s.p90_cm)]
            fill(self.locations, i, [s.source, f"{s.pure_groups:,}", *errors, percent(s.within_50cm)], "#7ce7d0")
        self.export.setEnabled(True)
        self.progress.setText("各检测源的样本不同。P90 表示 90% 的误差不超过这一数值。"
                              + ("  未找到完整的 Mask R-CNN 预测。" if len(rows)<3 else ""))

    def save(self):
        evaluation = self.pages.currentIndex() == 1
        stem = "Wildtrack_fusion" if evaluation else f"Wildtrack_{self.frame}_{self.source}_groups"
        filename = f"{stem}_{self.radius}cm.csv"
        path, _ = QFileDialog.getSaveFileName(self, "保存匹配结果", str(Path.home()/filename), "CSV (*.csv)")
        if not path:
            return
        try:
            if evaluation:
                write_csv(path, self.stats)
            else:
                export_groups(path, self.source, self.frame, self.radius, self.groups, self.invalid, self.checks)
            self.hint.setText(f"已保存到 {path}")
        except OSError as exc:
            QMessageBox.warning(self, "无法导出", str(exc))
