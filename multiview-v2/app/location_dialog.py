"""Interactive inspection and export of automatic Wildtrack projections."""
import re
from pathlib import Path

from PyQt5.QtCore import Qt, QObject, QRunnable, QThreadPool, pyqtSignal, pyqtSlot, QRectF
from PyQt5.QtGui import QColor, QPainter, QPen
from PyQt5.QtWidgets import (QAbstractItemView, QDialog, QFileDialog, QGraphicsItem, QHBoxLayout,
                             QHeaderView, QMessageBox, QStackedWidget, QTableWidget,
                             QTableWidgetItem, QVBoxLayout, QWidget)

from app.auto_eval import evaluate_locations, write_csv
from app.auto_location import export_frame
from app.canvas_view import CameraCanvas
from app.location_layer import COLORS, marker
from app.main_widgets import button, label, u

CSS = """
QDialog#locations {background:#0e1624;}
QDialog#locations QWidget {font-family:"Segoe UI","Microsoft YaHei UI"; font-size:14px; color:#dde8fa;}
QDialog#locations QLabel {background:transparent; border:none;}
QDialog#locations QLabel#title {font-size:21px; font-weight:700; color:#f5f9ff;}
QDialog#locations QLabel#muted {font-size:13px; color:#a9bbd2;}
QDialog#locations QPushButton {background:#1b2a41; border:1px solid #3a4e6a; border-radius:7px;
                               padding:7px 13px; font-weight:600;}
QDialog#locations QPushButton:hover {background:#293f61;}
QDialog#locations QPushButton:checked {background:#224978; border-color:#528ace; color:#ecf6ff;}
QDialog#locations QPushButton#export {background:#3176dc; border-color:#5994ed; color:white;}
QDialog#locations QPushButton:disabled {color:#8494ac; background:#1a2b47; border-color:#32435d;}
QDialog#locations QGraphicsView {background:#0a101a; border:1px solid #31415a; border-radius:9px;}
QDialog#locations QTableWidget {background:#131e30; alternate-background-color:#192639;
    border:1px solid #2f415c; border-radius:8px; selection-background-color:#264c77; selection-color:#fff;}
QDialog#locations QTableWidget::item {padding:3px; border:0;}
QDialog#locations QHeaderView::section {background:#21304a; color:#bcd1eb; font-weight:600;
    border:0; padding:7px 1px;}
"""


class _Signals(QObject):
    done = pyqtSignal(object, str)


class EvaluationJob(QRunnable):
    def __init__(self, cfg, evaluate=evaluate_locations, *args):
        super().__init__()
        self.cfg = cfg
        self.evaluate = evaluate
        self.args = args
        self.signals = _Signals()

    def run(self):
        try:
            rows = self.evaluate(self.cfg, *self.args)
        except Exception as exc:
            self.signals.done.emit(None, str(exc))
        else:
            self.signals.done.emit(rows, "")


def table(headers):
    widget = QTableWidget(0, len(headers))
    widget.setHorizontalHeaderLabels(headers)
    widget.setShowGrid(False)
    widget.setAlternatingRowColors(True)
    widget.setEditTriggers(QAbstractItemView.NoEditTriggers)
    widget.setSelectionMode(QAbstractItemView.SingleSelection)
    widget.setSelectionBehavior(QAbstractItemView.SelectRows)
    widget.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
    widget.verticalHeader().hide()
    widget.verticalHeader().setDefaultSectionSize(u(32))
    widget.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
    widget.setFocusPolicy(Qt.StrongFocus)
    return widget


def fill(widget, row, values, color=None):
    for col, value in enumerate(values):
        item = QTableWidgetItem(str(value))
        item.setTextAlignment(Qt.AlignCenter)
        if col == 0 and color:
            item.setForeground(QColor(color))
        widget.setItem(row, col, item)


class InspectMap(CameraCanvas):
    picked = pyqtSignal(int)

    def __init__(self, scale):
        super().__init__(0)
        self.cm_per_pixel = scale

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            hits = []
            for item in self.items(event.pos()):
                index = item.data(0)
                if index is not None:
                    delta = self.mapFromScene(item.pos()) - event.pos()
                    hits.append((delta.x()**2 + delta.y()**2, index))
            if hits:
                self.picked.emit(min(hits)[1])
                event.accept()
                return
        super().mousePressEvent(event)

    def mouseDoubleClickEvent(self, event):
        self.fitInView(self.sceneRect(), Qt.KeepAspectRatio)
        self._zoom = self.transform().m11()

    def paintEvent(self, event):
        super().paintEvent(event)
        px_per_m = self.transform().m11() * 100 / self.cm_per_pixel
        distance = next((m for m in (10, 5, 2, 1, .5, .2, .1) if m*px_per_m <= u(90)), None)
        if not distance or distance*px_per_m < u(12):
            return
        p = QPainter(self.viewport())
        y = self.viewport().height() - u(18)
        x, end = u(20), u(20) + round(distance*px_per_m)
        p.fillRect(u(10), y-u(13), end + u(60), u(26), QColor(10, 19, 33, 230))
        p.setPen(QPen(QColor("#c8ddf8"), 2))
        p.drawLine(x, y, end, y)
        for i in (x, end):
            p.drawLine(i, y-u(4), i, y+u(4))
        p.drawText(end+u(9), y+u(5), f"{distance:g} m")
        p.end()


class LocationDialog(QDialog):
    def __init__(self, parent, frame, rows):
        super().__init__(parent)
        self.setWindowTitle("Wildtrack · 自动定位")
        self.setObjectName("locations")
        self.setAttribute(Qt.WA_DeleteOnClose)
        self.setWindowModality(Qt.WindowModal)
        self.setWindowFlag(Qt.WindowMaximizeButtonHint, True)
        self.setWindowFlag(Qt.WindowContextHelpButtonHint, False)
        self.setStyleSheet(re.sub(r"(\d+)px", lambda m: f"{u(int(m[1]))}px", CSS))
        area = parent.screen().availableGeometry()
        self.resize(min(u(1180), area.width()-36), min(u(760), area.height()-72))
        self.cfg = parent.ds.current_cfg
        self.source = parent._detection_source_label
        self.frame, self.rows = frame, rows
        self.stats = None
        self.busy = False
        self.markers = {}
        root = QVBoxLayout(self)
        root.setContentsMargins(u(20), u(16), u(20), u(14))
        root.setSpacing(u(13))
        head = QHBoxLayout()
        head.addWidget(label("自动定位", "title"))
        head.addSpacing(u(18))
        self.pages = QStackedWidget()
        self.tabs = []
        for i, text in enumerate(("本帧坐标", "定位评估")):
            b = button(text, lambda index=i: self.switch(index))
            b.setCheckable(True)
            self.tabs.append(b)
            head.addWidget(b)
        head.addStretch()
        self.export = button("导出 CSV", self.save, role="export")
        head.addWidget(self.export)
        head.addWidget(button("返回主界面", self.reject))
        root.addLayout(head)
        self.info = label("")
        self.info.setWordWrap(True)
        root.addWidget(self.info)
        root.addWidget(self.pages, 1)
        page = QWidget()
        self.pages.addWidget(page)
        body = QHBoxLayout(page)
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(u(14))
        left = QVBoxLayout()
        body.addLayout(left, 1)
        self.map = InspectMap(self.cfg["top_scale"])
        self.map.setMinimumWidth(u(210))
        pix = parent.camera_grid.top_canvas.original_pixmap
        self.map.original_pixmap = pix
        self.map._pixmap_item.setPixmap(pix)
        self.map.scene().setSceneRect(QRectF(pix.rect()))
        left.addWidget(self.map, 1)
        legend = QHBoxLayout()
        for camera in sorted({p.camera for p in rows}):
            key = label(f"● C{camera+1}")
            key.setStyleSheet(f"color:{COLORS[camera]}; font-weight:600;")
            key.setAlignment(Qt.AlignCenter)
            legend.addWidget(key)
        left.addLayout(legend)
        self.coords = table(["相机", "框序号", "X (m)", "Y (m)", "置信度", "位置"])
        self.coords.setMinimumWidth(u(454))
        body.addWidget(self.coords, 1)
        self.coords.setRowCount(len(rows))
        for i, p in enumerate(rows):
            if p.top is not None:
                self.markers[i] = marker(self.map.scene(), p.top, p, 4)
                self.markers[i].setData(0, i)
            xy = ("—", "—") if p.world is None else tuple(f"{v/100:.2f}" for v in p.world)
            score = "—" if p.score is None else f"{p.score:.3f}"
            fill(self.coords, i, [f"● C{p.camera+1}", p.number, *xy, score, p.status], COLORS[p.camera])
        r = u(10)
        self.ring = self.map.scene().addEllipse(-r, -r, 2*r, 2*r, QPen(QColor("#ffffff"), 2))
        self.ring.setFlag(QGraphicsItem.ItemIgnoresTransformations)
        self.ring.setZValue(8)
        self.ring.hide()
        self.coords.currentCellChanged.connect(self.highlight)
        self.map.picked.connect(self.coords.selectRow)
        if self.markers:
            self.coords.selectRow(next(iter(self.markers)))
        self.metrics = table(["检测源", "相机", "匹配框", "有效定位", "中位误差", "平均误差", "P90 误差", "≤ 50 cm"])
        self.pages.addWidget(self.metrics)
        self.hint = label("", "muted")
        self.hint.setWordWrap(True)
        root.addWidget(self.hint)
        self.switch(0)

    def highlight(self, row, *_):
        point = self.markers.get(row)
        for item in self.markers.values():
            item.setZValue(6 if item is point else 4)
        self.ring.setVisible(point is not None)
        if point is not None:
            self.ring.setPos(point.pos())
            self.map.ensureVisible(point)

    def switch(self, index):
        self.pages.setCurrentIndex(index)
        for i, tab in enumerate(self.tabs):
            tab.setChecked(index == i)
        self.export.setEnabled(not index or self.stats is not None)
        if index == 0:
            outside = sum(p.status == "图外" for p in self.rows)
            invalid = sum(p.world is None for p in self.rows)
            self.info.setText(f"Wildtrack   ·   第 {self.frame} 帧   ·   {self.source}     /     "
                              f"当前视图 {len(self.rows)} 框   ·   图内 {len(self.markers)}   ·   "
                              f"图外 {outside}   ·   无法投影 {invalid}")
            self.hint.setText("点选地图或表格可相互定位。滚轮缩放，拖动平移，双击复位。"
                              "框序号仅在本帧单路内有效，跨相机未去重。触及下沿的框可能定位不准。")
            return
        self.hint.setText("按相机分别匹配标注，只统计匹配成功且能投影的框。"
                          "P90 表示 90% 的定位误差不超过这一数值。最后一列是误差在 50 cm 内的比例。")
        if self.stats is not None:
            self.show_summary()
            return
        self.info.setText("正在核对 400 个标注帧的脚点与地面坐标…")
        if not self.busy:
            self.busy = True
            job = EvaluationJob(self.cfg)
            job.signals.done.connect(self.evaluated, Qt.QueuedConnection)
            QThreadPool.globalInstance().start(job)

    def show_summary(self):
        self.info.setText("Wildtrack   ·   全数据集   ·   400 帧 × 7 路   ·   YOLO ≥ 0.15   ·   IoU ≥ 0.50"
                          + ("   ·   Mask R-CNN 固定预测" if any(s.score is None for s in self.stats)
                             else "   ·   缺少可用的 Mask R-CNN 预测"))

    @pyqtSlot(object, str)
    def evaluated(self, rows, error):
        self.busy = False
        if rows is None:
            if self.pages.currentIndex() == 1:
                self.info.setText(f"评估失败，{error}。点击定位评估可重试。")
            return
        self.stats = sorted(rows, key=lambda s: (s.camera != "全部", s.camera))
        self.metrics.setRowCount(len(self.stats))
        for i, s in enumerate(self.stats):
            distances = ["—" if v is None else f"{v:.2f} cm" for v in
                         (s.median_cm, s.mean_cm, s.p90_cm)]
            ratio = "—" if s.within_50cm is None else f"{s.within_50cm:.2%}"
            fill(self.metrics, i, [s.source, s.camera, f"{s.matched:,}", f"{s.valid:,}", *distances, ratio],
                 "#73e7cd" if s.camera == "全部" else None)
        self.export.setEnabled(True)
        if self.pages.currentIndex() == 1:
            self.show_summary()

    def save(self):
        evaluation = self.pages.currentIndex() == 1
        filename = "Wildtrack_location.csv" if evaluation else f"Wildtrack_{self.frame}_{self.source}_xy.csv"
        path, _ = QFileDialog.getSaveFileName(self, "保存定位数据", str(Path.home()/filename), "CSV (*.csv)")
        if path:
            try:
                if evaluation:
                    write_csv(path, self.stats)
                else:
                    export_frame(path, self.source, self.frame, self.rows)
                self.hint.setText(f"已保存到 {path}")
            except OSError as exc:
                QMessageBox.warning(self, "无法导出", str(exc))
