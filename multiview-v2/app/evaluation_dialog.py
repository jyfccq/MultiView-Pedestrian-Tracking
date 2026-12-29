"""Read-only side-by-side 2D evaluation of saved person detections."""
import re
from pathlib import Path

from PyQt5.QtCore import (Qt, QObject, QRunnable, QThreadPool, QRectF, QPointF,
                          pyqtSignal, pyqtSlot)
from PyQt5.QtGui import QPainter, QPen, QColor, QPixmap
from PyQt5.QtWidgets import (QDialog, QWidget, QToolTip, QSpinBox,
                             QVBoxLayout, QHBoxLayout, QGridLayout, QFrame,
                             QFileDialog, QMessageBox, QSlider, QSizePolicy)

from app.detection_eval import (SIZES, MASK, SOURCES, SCORES, evaluate, has_mask,
                                comparison_pairs, evaluation_label, image_path, WIDTH, HEIGHT)
from app.evaluation_widgets import (ACCENTS, COLORS, STYLES, icon, label, button,
                                    Selector, Segments, Metric)
from app.camera_confidence import fit_plans, write_report

LABELS = ("匹配 TP", "未匹配预测 FP", "漏检 FN", "全部标注 GT")


class _Signals(QObject):
    ready = pyqtSignal(object, str)


class _Evaluate(QRunnable):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.signals = _Signals()

    def run(self):
        try:
            result = evaluate(self.cfg, include_yolo26=True)
            plans = fit_plans(result)
        except Exception as exc:
            self.signals.ready.emit(None, str(exc))
        else:
            self.signals.ready.emit((result, plans), "")


class Comparison(QWidget):
    """All views of a single original image, sharing zoom and pan."""
    zoomed = pyqtSignal(float)

    def __init__(self, unit):
        super().__init__()
        self.unit = unit
        self.GAP = unit(14)
        self.panes = 2
        self.scores = []
        self.setMouseTracking(True)
        self.setMinimumHeight(175)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setCursor(Qt.OpenHandCursor)
        self.pixmap = QPixmap()
        self.layers = []
        self.enabled = [True, True, True, False]
        self.drag = None
        self.reset()

    def reset(self):
        self.hover = None
        self.zoom = 1.0
        self.zoomed.emit(self.zoom)
        self.delta = QPointF()
        self.update()

    def _layout(self):
        pane_width = (self.width() - self.GAP * (self.panes - 1)) / self.panes
        fit = min(pane_width / WIDTH, self.height() / HEIGHT)
        scale = fit * self.zoom
        def clamp(value, limit):
            limit = max(0, limit)
            return min(limit, max(-limit, value))
        self.delta = QPointF(clamp(self.delta.x(), (WIDTH*scale - pane_width)/2),
                             clamp(self.delta.y(), (HEIGHT*scale - self.height())/2))
        return pane_width, scale

    def _hover_at(self, pos):
        """Pick a visible prediction under the cursor in image coordinates."""
        if not self.scores or self.pixmap.isNull():
            return None
        pane_width, scale = self._layout()
        side = int(pos.x() // (pane_width + self.GAP))
        if side < 0 or side >= len(self.layers):
            return None
        local_x = pos.x() - side * (pane_width + self.GAP)
        if local_x > pane_width:
            return None
        x = (local_x - pane_width / 2 - self.delta.x()) / scale + WIDTH / 2
        y = (pos.y() - self.height() / 2 - self.delta.y()) / scale + HEIGHT / 2
        options = []
        for k in (0, 1):
            if not self.enabled[k]:
                continue
            for j, (left, top, right, bottom) in enumerate(self.layers[side][k]):
                if left <= x <= right and top <= y <= bottom:
                    # Prefer the smaller box if several people overlap.
                    options.append(((right-left)*(bottom-top), k, j))
        if options:
            _, k, j = min(options)
            return side, k, j, pos
        return None

    def _draw_score(self, painter):
        side, k, j, pos = self.hover
        scores = self.scores[side]
        detail = "未记录置信度" if scores is None else f"置信度 {scores[k][j]:.4f}"
        text = f"{LABELS[k]}   ·   {detail}"
        s = self.unit
        font = self.font()
        font.setPixelSize(s(14))
        font.setBold(True)
        painter.setFont(font)
        fm = painter.fontMetrics()
        width, height = fm.horizontalAdvance(text) + s(24), fm.height() + s(14)
        x = min(pos.x()+s(16), self.width()-width-s(6))
        y = pos.y()-height-s(12)
        if y < s(4):
            y = pos.y()+s(14)
        badge = QRectF(x, y, width, height)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.setBrush(QColor("#111c2d"))
        painter.setPen(QPen(QColor(COLORS[k]), 1.5))
        painter.drawRoundedRect(badge, s(7), s(7))
        painter.setPen(QColor("#f4f8ff"))
        painter.drawText(badge, Qt.AlignCenter, text)

    def leaveEvent(self, event):
        self.hover = None
        self.update()
        super().leaveEvent(event)

    def resizeEvent(self, event):
        self.hover = None
        super().resizeEvent(event)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.SmoothPixmapTransform)
        pane_width, scale = self._layout()
        for i in range(self.panes):
            pane = QRectF(i*(pane_width + self.GAP), 0, pane_width, self.height())
            painter.fillRect(pane, QColor("#0a101b"))
            if self.pixmap.isNull() or not self.layers:
                continue
            painter.save()
            painter.setClipRect(pane)
            painter.translate(pane.center() + self.delta)
            painter.scale(scale, scale)
            painter.translate(-WIDTH/2, -HEIGHT/2)
            painter.drawPixmap(0, 0, self.pixmap)
            painter.setRenderHint(QPainter.Antialiasing)
            for k, boxes in enumerate(self.layers[i]):
                if not self.enabled[k]:
                    continue
                pen = QPen(QColor(COLORS[k]))
                pen.setStyle(STYLES[k])
                pen.setCosmetic(True)
                pen.setWidthF(1.6 if k == 0 else 2.0)
                painter.setPen(pen)
                for x, y, r, b in boxes:
                    painter.drawRect(QRectF(x, y, r-x, b-y))
            if self.hover and self.hover[0] == i:
                _, k, j, _ = self.hover
                x, y, r, b = self.layers[i][k][j]
                pen = QPen(QColor(COLORS[k]), self.unit(3))
                pen.setCosmetic(True)
                painter.setPen(pen)
                painter.setBrush(QColor(255, 255, 255, 48))
                painter.drawRect(QRectF(x, y, r-x, b-y))
            painter.restore()
        if self.hover:
            self._draw_score(painter)

    def wheelEvent(self, event):
        pane_width, _ = self._layout()
        side = min(self.panes - 1, max(0, int(event.pos().x() // (pane_width + self.GAP))))
        center = pane_width/2 + side * (pane_width + self.GAP)
        anchor = QPointF(event.pos()) - QPointF(center, self.height()/2)
        new_zoom = min(8., max(1., self.zoom * 1.25**(event.angleDelta().y()/120)))
        self.delta = anchor - (anchor - self.delta) * (new_zoom/self.zoom)
        self.zoom = new_zoom
        self.hover = None
        self.zoomed.emit(self.zoom)
        self.update()
        event.accept()

    def mouseDoubleClickEvent(self, event):
        self.reset()

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.drag = event.pos()
            self.setCursor(Qt.ClosedHandCursor)
            self.hover = None
            self.update()

    def mouseMoveEvent(self, event):
        if self.drag is not None:
            self.delta += QPointF(event.pos() - self.drag)
            self.drag = event.pos()
            self.update()
        else:
            hover = self._hover_at(event.pos())
            if hover != self.hover:
                self.hover = hover
                self.update()

    def mouseReleaseEvent(self, event):
        self.drag = None
        self.setCursor(Qt.OpenHandCursor)


class EvaluationDialog(QDialog):
    def __init__(self, parent):
        super().__init__(parent)
        self.setWindowTitle("行人检测评估   ·   多模型对比")
        self.setAttribute(Qt.WA_DeleteOnClose)
        self.setWindowModality(Qt.WindowModal)
        self.setObjectName("evaluation")
        self.setWindowFlag(Qt.WindowContextHelpButtonHint, False)
        self.setWindowFlag(Qt.WindowMaximizeButtonHint, True)
        area = self.screen().availableGeometry()
        factor = max(.86, min(1.50, area.width()/1750, area.height()/975))
        if area.width() >= 1280 and area.height() >= 700:
            factor = max(1., factor)
        self.unit = lambda n: max(1, round(n * factor))
        self.resize(min(self.unit(1610), area.width()-40),
                    min(self.unit(980), area.height()-60))
        path = Path(__file__).resolve().parents[1] / "resources/styles/evaluation.qss"
        style = path.read_text(encoding="utf-8")
        self.setStyleSheet(re.sub(r"(\d+)px", lambda m: f"{self.unit(int(m[1]))}px", style))
        self.configs = {n: parent.ds.dataset_config(n) for n in parent.ds.dataset_names
                        if parent.ds.dataset_config(n).get("evaluation_frames")}
        self.result = None
        self.cache = {}
        self.initial = parent.ds.current_name
        self.initial_frame = parent._get_current_frame_num()
        visible = [i for i, c in enumerate(parent.camera_grid.camera_canvases()) if not c.isHidden()]
        self.initial_camera = visible[0] if len(visible) == 1 else 1
        self._build()
        if self.configs:
            self._start()
        else:
            self.camera.setEnabled(False)
            self.notice.setText("未配置可评估的数据集。请检查 datasets.yaml。")

    def _build(self):
        s = self.unit
        root = QVBoxLayout(self)
        root.setContentsMargins(s(22), s(15), s(22), s(14))
        root.setSpacing(s(11))
        bar = QHBoxLayout()
        bar.setSpacing(s(8))
        root.addLayout(bar)
        logo = label("", "brand")
        logo.setAlignment(Qt.AlignCenter)
        logo.setFixedSize(s(39), s(39))
        logo.setPixmap(icon("detect", "#83c3ff").pixmap(s(29), s(29)))
        bar.addWidget(logo)
        bar.addWidget(label("行人检测评估", "title"))
        bar.addSpacing(s(10))
        bar.addWidget(self._divider(True))
        bar.addSpacing(s(8))
        bar.addWidget(label("数据集", "dim"))
        self.dataset = Selector()
        self.dataset.addItems(sorted(self.configs))
        self.dataset.setMinimumWidth(s(127))
        if self.initial in self.configs:
            self.dataset.setCurrentText(self.initial)
        elif "Wildtrack" in self.configs:
            self.dataset.setCurrentText("Wildtrack")
        bar.addWidget(self.dataset)
        self.dataset.currentIndexChanged.connect(self._start)
        bar.addSpacing(s(5))
        self.camera = Selector()
        self.camera.setMinimumWidth(s(74))
        bar.addWidget(label("相机", "dim"))
        bar.addWidget(self.camera)
        bar.addSpacing(s(5))
        self.comparison_title = label("对比", "dim")
        bar.addWidget(self.comparison_title)
        self.compare = Selector()
        self.compare.setAccessibleName("检测模型和输入尺寸对比")
        self.compare.setMinimumWidth(s(148))
        self.compare.setToolTip("同尺寸下比较 YOLO11s 和 YOLO26s，或查看同一模型的 640 和 1280 结果")
        self.compare.setEnabled(False)
        self.compare.currentIndexChanged.connect(self._change_pair)
        bar.addWidget(self.compare)
        self.model_choice = Selector()
        self.model_choice.setMinimumWidth(s(148))
        self.model_choice.setAccessibleName("自适应模型与尺寸")
        self.model_choice.setToolTip("用同一个模型比较两种阈值策略。默认选择前半段统一阈值 F1 最高的模型。")
        self.model_choice.currentIndexChanged.connect(self._change_pair)
        self.model_choice.hide()
        bar.addWidget(self.model_choice)
        self.adaptive = button("相机自适应", None, role="segment")
        self.adaptive.setCheckable(True)
        self.adaptive.setEnabled(False)
        self.adaptive.setMinimumHeight(s(30))
        self.adaptive.setStyleSheet(
            "QPushButton#segment:!checked {border:1px solid #466688; color:#9dceff; background:#192c44;}"
            "QPushButton#segment:checked {border:1px solid #368f86; color:#a1f8df; background:#154449;}"
            "QPushButton#segment:hover {border:1px solid #91d6ed;}")
        self.adaptive.setToolTip("开启后，用前半段标注帧选阈值，后半段对比统一阈值和各相机阈值。再次点击可回到手动比较。")
        self.adaptive.toggled.connect(self._toggle_mode)
        bar.addWidget(self.adaptive)
        bar.addStretch()
        self.export = button(" 导出 CSV", self._export, "export", "export", s(17), "#ffffff")
        self.export.setEnabled(False)
        self.export.setToolTip("导出全部可用模型、两种尺寸及六档 YOLO 阈值的全局和分相机统计")
        bar.addWidget(self.export)
        bar.addWidget(button(" 返回主界面", self.reject, "back", size=s(16)))
        root.addWidget(self._divider())

        self.controls = QWidget()
        body = QVBoxLayout(self.controls)
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(s(10))
        root.addWidget(self.controls, 1)
        self.controls.setEnabled(False)
        nav = QHBoxLayout()
        nav.setSpacing(s(6))
        body.addLayout(nav)
        nav.addWidget(label("帧号", "dim"))
        self.prev = button("", lambda: self._step(-1), "prev", "iconButton", s(16))
        self.next = button("", lambda: self._step(1), "next", "iconButton", s(16))
        self.prev.setAccessibleName("上一帧")
        self.next.setAccessibleName("下一帧")
        self.prev.setToolTip("上一帧")
        self.next.setToolTip("下一帧")
        nav.addWidget(self.prev)
        self.frame = QSpinBox()
        self.frame.setButtonSymbols(QSpinBox.NoButtons)
        self.frame.setAlignment(Qt.AlignCenter)
        self.frame.setKeyboardTracking(False)
        self.frame.setFixedWidth(s(66))
        self.frame.setToolTip("输入原始帧号，按回车跳转到最近的标注帧")
        nav.addWidget(self.frame)
        nav.addWidget(self.next)
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setTracking(False)
        self.slider.setMinimumWidth(s(55))
        self.slider.setAccessibleName("切换画面")
        nav.addSpacing(s(6))
        nav.addWidget(self.slider, 1)
        nav.addSpacing(s(12))
        nav.addWidget(self._divider(True))
        nav.addSpacing(s(12))
        self.score_title = label("YOLO 置信度", "section")
        nav.addWidget(self.score_title)
        self.manual_help = ("置信度是模型给预测框打的分。只显示分数达到门槛的框。<br>"
                     "例如门槛设为 0.50 时，0.37 的框会被过滤，0.75 的框会保留。<br>"
                     "提高门槛通常会减少多报，也可能漏掉真实目标。分数不等于正确率。<br>"
                     "Mask R-CNN 未记录置信度，始终使用已保存的检测框。")
        self.help_score = button("", self._show_hint, "info", "quiet", s(17), "#91b9ef")
        self.help_score.setAccessibleName("置信度说明")
        self.help_score.setToolTip(self.manual_help)
        nav.addWidget(self.help_score)
        self.score = Segments([f"{x:.2f}" for x in SCORES], "置信度阈值")
        for i, value in enumerate(SCORES):
            self.score.group.button(i).setToolTip(f"保留置信度 ≥ {value:.2f} 的 YOLO 预测框")
        nav.addWidget(self.score)
        max_cams = max((cfg["cameras"] for cfg in self.configs.values()), default=1)
        self.camera_scores = Segments([f"C{i+1}" for i in range(max_cams)], "选择相机")
        self.camera_scores.currentIndexChanged.connect(self.camera.setCurrentIndex)
        self.camera_scores.hide()
        nav.addWidget(self.camera_scores)
        nav.addSpacing(s(7))
        self.iou = label("IoU ≥ 0.50", "dim")
        self.iou.setToolTip("预测框与标注框的交集面积除以并集面积。至少重叠到 0.50 才有资格匹配。")
        nav.addWidget(self.iou)
        self.camera.currentIndexChanged.connect(self._camera_changed)
        self.score.currentIndexChanged.connect(self._refresh)
        self.frame.valueChanged.connect(self._frame_changed)
        self.slider.valueChanged.connect(self._slider_changed)

        self.view = Comparison(s)
        self.cards = {}
        self.card_labels = {}
        self.image_counts = []
        self.image_details = []
        images = QVBoxLayout()
        images.setSpacing(0)
        titles = QHBoxLayout()
        titles.setSpacing(self.view.GAP)
        for index, size in enumerate(SOURCES):
            card = QFrame()
            card.setObjectName("imageTitle")
            row = QHBoxLayout(card)
            row.setContentsMargins(s(13), s(9), s(14), s(9))
            row.setSpacing(s(10))
            row.addWidget(self._stripe(ACCENTS[index]))
            self.cards[size] = card
            self.card_labels[size] = label("—", "section")
            row.addWidget(self.card_labels[size])
            count = label("", "dim")
            count.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
            row.addWidget(count, 1)
            details = label("")
            row.addWidget(details)
            titles.addWidget(card, 1)
            self.image_counts.append(count)
            self.image_details.append(details)
        images.addLayout(titles)
        images.addWidget(self.view, 1)
        body.addLayout(images, 1)

        legend = QHBoxLayout()
        legend.setSpacing(s(7))
        body.addLayout(legend)
        notes = ["预测与一个标注成功配对。", "未匹配到标注，可能是多报、重复框、框偏移或标注范围外的行人。",
                 "没有被任何预测匹配到的标注。", "白色点线显示全部有效标注框。"]
        self.layer_buttons = []
        for k, text in enumerate(LABELS):
            b = button(" " + text, None, "layer"+str(k), "layer", s(16), COLORS[k])
            b.setToolTip(notes[k] + "点击可切换显示，统计不受影响。")
            b.setCheckable(True)
            b.setChecked(self.view.enabled[k])
            if not b.isChecked():
                b.setIcon(icon("layer"+str(k), "#7588a6"))
            b.toggled.connect(lambda checked, index=k: self._layer(index, checked))
            self.layer_buttons.append(b)
            legend.addWidget(b)
        legend.addStretch()
        self.gesture_hint = label("悬停看详情   ·   滚轮缩放   ·   拖动平移", "hint")
        legend.addWidget(self.gesture_hint)
        self.reset_zoom = button(" 100%", self.view.reset, "reset", "quiet", s(17), "#9bc5ff")
        self.reset_zoom.setToolTip("双击画面或点此恢复初始大小")
        self.view.zoomed.connect(lambda x: self.reset_zoom.setText(f" {x:.0%}"))
        legend.addWidget(self.reset_zoom)

        stats = QFrame()
        stats.setObjectName("stats")
        body.addWidget(stats)
        stack = QVBoxLayout(stats)
        stack.setContentsMargins(s(16), s(10), s(16), s(12))
        stack.setSpacing(s(7))
        summary = QHBoxLayout()
        summary.setSpacing(s(12))
        stack.addLayout(summary)
        summary.addWidget(label("指标对比", "section"))
        self.scope = Segments(["全数据集", "当前相机", "当前单图"], "统计范围")
        self.scope.currentIndexChanged.connect(self._summary)
        summary.addWidget(self.scope)
        self.best = label("", "section")
        self.best.setToolTip("当前表格中 F1 最高的检测源。F1 综合考虑精确率和召回率。")
        summary.addWidget(self.best)
        summary.addStretch()
        self.notice = label("", "dim")
        self.notice.setWordWrap(True)
        self.notice.setTextFormat(Qt.PlainText)
        self.notice.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.notice.setAlignment(Qt.AlignVCenter | Qt.AlignRight)
        summary.addWidget(self.notice, 3)
        stack.addWidget(self._divider())

        table = QGridLayout()
        stack.addLayout(table)
        table.setHorizontalSpacing(s(17))
        table.setVerticalSpacing(s(5))
        headers = ["检测源", "预测框", "标注框", "匹配 TP", "未匹配 FP", "漏检 FN", "精确率 P", "召回率 R", "F1 分数"]
        tips = ["上方可切换模型和输入尺寸，有独立预测时同时显示 Mask R-CNN", "TP + FP", "TP + FN", "一对一匹配成功",
                "未匹配到标注的预测", "未匹配到预测的标注", "所有预测中匹配成功的占比  TP / (TP + FP)",
                "所有标注中匹配成功的占比  TP / (TP + FN)", "精确率和召回率的调和平均值  2TP / (2TP + FP + FN)"]
        for col, (name, tooltip) in enumerate(zip(headers, tips)):
            head = label(name, "dim")
            head.setToolTip(tooltip)
            head.setAlignment((Qt.AlignRight if col else Qt.AlignLeft) | Qt.AlignVCenter)
            table.addWidget(head, 0, col)
            table.setColumnStretch(col, 2 if col >= 6 else 1)
        self.cells = {}
        self.row_headers = {}
        self.row_labels = {}
        for i, size in enumerate(SOURCES, 1):
            self.row_headers[size] = QWidget()
            row = QHBoxLayout(self.row_headers[size])
            row.setContentsMargins(0, 0, 0, 0)
            row.setSpacing(s(8))
            row.addWidget(self._stripe(ACCENTS[i-1]))
            self.row_labels[size] = label("—", "number")
            row.addWidget(self.row_labels[size])
            row.addStretch()
            table.addWidget(self.row_headers[size], i, 0)
            self.cells[size] = []
            for col in range(1, len(headers)):
                cell = Metric(ACCENTS[i-1]) if col >= 6 else label("—", "number")
                cell.setToolTip(tips[col])
                cell.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
                table.addWidget(cell, i, col)
                self.cells[size].append(cell)
        self.footer = label("", "hint")
        self.footer.setTextFormat(Qt.PlainText)
        self.footer.setWordWrap(True)
        body.addWidget(self.footer)

    def _show_hint(self):
        b = self.help_score
        QToolTip.showText(b.mapToGlobal(b.rect().bottomLeft()), b.toolTip(), b)

    def _stripe(self, color):
        stripe = QFrame()
        stripe.setFixedSize(self.unit(4), self.unit(16))
        stripe.setStyleSheet(f"background:{color}; border-radius:2px;")
        return stripe

    def _divider(self, vertical=False):
        line = QFrame()
        line.setObjectName("divider")
        if vertical:
            line.setFixedSize(1, self.unit(22))
        else:
            line.setFixedHeight(1)
        return line

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if hasattr(self, "gesture_hint"):
            compact = self.width() < self.unit(1100)
            self.iou.setVisible(not compact)
            self.gesture_hint.setText("悬停看详情" if compact else "悬停看详情   ·   滚轮缩放   ·   拖动平移")

    def _set_sources(self, sources):
        self.view.panes = len(sources)
        for source in SOURCES:
            for widget in (self.cards[source], self.row_headers[source], *self.cells[source]):
                widget.setVisible(source in sources)

    def _change_pair(self):
        if not self.result:
            return
        self._set_pair()
        self._refresh()

    def _toggle_mode(self):
        if not self.result:
            return
        if self.adaptive.isChecked():
            self.manual_frame = self.frame.value()
            target = self.manual_frame
        else:
            target = self.manual_frame
        self._configure_mode(target)

    def _configure_mode(self, target):
        auto = self.adaptive.isChecked()
        # Hide the other set first. Showing both briefly expands small windows.
        (self.compare if auto else self.model_choice).hide()
        (self.score if auto else self.camera_scores).hide()
        self.adaptive.setText("✓ 相机自适应" if auto else "相机自适应")
        (self.model_choice if auto else self.compare).show()
        self.comparison_title.setText("模型" if auto else "对比")
        self.score_title.setText("相机阈值" if auto else "YOLO 置信度")
        (self.camera_scores if auto else self.score).show()
        self.help_score.setToolTip(
            "前半段按 F1 从六档中选阈值。左侧所有相机共用一档，右侧每路独立选。<br>"
            "只展示后半段验证帧。点击相机编号查看对应画面，再点「相机自适应」退出。"
            if auto else self.manual_help)
        self.scope.group.button(0).setText("全部相机" if auto else "全数据集")
        self.scope.group.button(0).setAccessibleName("统计范围 " + self.scope.group.button(0).text())
        self.best.setToolTip("自适应 F1 减去统一阈值 F1，正数表示提升。" if auto else
                             "当前表格中 F1 最高的检测源。F1 综合考虑精确率和召回率。")
        self.export.setToolTip("导出全部模型的校准范围、分相机阈值及两种策略在验证帧上的指标"
                               if auto else "导出所有检测源的全局和分相机统计，包含 YOLO 六档阈值")
        frames = self.result.frames
        self.frames = frames[len(frames)//2:] if auto else frames
        self.frame.blockSignals(True)
        self.slider.blockSignals(True)
        self.frame.setRange(self.frames[0], self.frames[-1])
        self.frame.setSingleStep(self.result.cfg["frame_step"])
        self.frame.setValue(target)
        self.slider.setRange(0, len(self.frames)-1)
        self.slider.blockSignals(False)
        self.frame.blockSignals(False)
        self._set_pair()
        self._frame_changed()

    def _set_pair(self):
        # Reuse the existing panes and keep the same frame, zoom and threshold.
        if self.adaptive.isChecked():
            self.plan = self.plans[self.model_keys[self.model_choice.currentIndex()]]
            self.display = dict.fromkeys(SIZES, self.plan.key)
            self._set_sources(self.display)
            for i, btn in enumerate(self.camera_scores.group.buttons()):
                btn.setVisible(i < len(self.plan.thresholds))
                if i < len(self.plan.thresholds):
                    threshold = self.plan.thresholds[i]
                    btn.setText(f"C{i+1}  {threshold:.2f}")
                    btn.setAccessibleName(f"相机 C{i+1} 置信度 {threshold:.2f}")
                    btn.setToolTip(f"查看 C{i+1}，保留置信度 ≥ {threshold:.2f} 的检测框")
            return
        self.plan = None
        keys = self.pairs[self.compare.currentText()]
        if MASK in self.result.matches:
            keys += (MASK,)
        self.display = dict(zip(SOURCES, keys))
        self._set_sources(self.display)
        for slot, key in self.display.items():
            self.card_labels[slot].setText(evaluation_label(key))
            self.row_labels[slot].setText(evaluation_label(key))

    def _start(self):
        name = self.dataset.currentText()
        self.result = None
        self.controls.setEnabled(False)
        self.export.setEnabled(False)
        self.dataset.setEnabled(False)
        self.camera.setEnabled(False)
        self.compare.setEnabled(False)
        self.model_choice.setEnabled(False)
        self.adaptive.setEnabled(False)
        self.view.pixmap = QPixmap()
        self.view.layers = []
        self.view.scores = []
        self.view.reset()
        self.footer.clear()
        self.best.clear()
        self._set_sources(SOURCES if has_mask(self.configs[name]) else SIZES)
        for title in (*self.card_labels.values(), *self.row_labels.values()):
            title.setText("—")
        for item in self.image_counts + self.image_details:
            item.clear()
        for cells in self.cells.values():
            for cell in cells[:5]:
                cell.setText("—")
            for cell in cells[5:]:
                cell.set_value(None)
        self.notice.setText(f"正在核对 {name} 的标注和检测文件并计算指标…")
        if name in self.cache:
            self._ready(self.cache[name], "")
        else:
            job = _Evaluate(self.configs[name])
            job.signals.ready.connect(self._ready, Qt.QueuedConnection)
            QThreadPool.globalInstance().start(job)

    @pyqtSlot(object, str)
    def _ready(self, payload, error):
        self.dataset.setEnabled(True)
        if payload is None:
            self.notice.setText(f"无法评估，请检查数据文件。{error}")
            return
        result, self.plans = payload
        cfg = result.cfg
        previous = self.compare.currentText()
        self.pairs = comparison_pairs(result.matches)
        self.compare.clear()
        self.compare.addItems(list(self.pairs))
        if previous in self.pairs:
            self.compare.setCurrentText(previous)
        self.model_keys = list(self.plans)
        self.model_choice.clear()
        self.model_choice.addItems([evaluation_label(k) for k in self.model_keys])
        if not self.plans:
            self.adaptive.setChecked(False)
        if not result.warning:
            self.cache[cfg["name"]] = payload
        n = cfg["cameras"]
        same = self.initial == cfg["name"]
        target = self.initial_frame if same else 200
        self.camera.clear()
        self.camera.addItems([f"C{i+1}" for i in range(n)])
        self.camera.setCurrentIndex(min(n-1, self.initial_camera if same else 1))
        self.manual_frame = target
        self.result = result
        self.controls.setEnabled(True)
        self.camera.setEnabled(True)
        self.compare.setEnabled(len(self.pairs) > 1)
        self.adaptive.setEnabled(bool(self.plans))
        self.model_choice.setEnabled(len(self.plans) > 1)
        self.export.setEnabled(True)
        self.view.reset()
        self._configure_mode(target)

    def _layer(self, i, checked):
        self.view.enabled[i] = checked
        self.view.hover = None
        self.layer_buttons[i].setIcon(icon("layer"+str(i), COLORS[i] if checked else "#7588a6"))
        self.view.update()

    def _step(self, step):
        self.frame.stepBy(step)

    def _slider_changed(self, value):
        if self.result:
            self.frame.setValue(self.frames[value])

    def _camera_changed(self):
        if self.result:
            self.view.reset()
            self._load_image()

    def _frame_changed(self):
        if not self.result:
            return
        frames = self.frames
        index = min(range(len(frames)), key=lambda i: abs(frames[i] - self.frame.value()))
        if self.frame.value() != frames[index]:
            self.frame.setValue(frames[index])
            return
        self.slider.setValue(index)
        self.prev.setEnabled(index > 0)
        self.next.setEnabled(index < len(frames)-1)
        self._load_image()

    def _load_image(self):
        path = image_path(self.result.cfg, self.frame.value(), self.camera.currentIndex())
        self.view.pixmap = QPixmap(str(path))
        pix = self.view.pixmap
        if pix.width() != WIDTH or pix.height() != HEIGHT:
            self.view.pixmap = QPixmap()
            self.footer.setText(f"图片不可读或分辨率不符，无法显示叠加框。{path}")
        else:
            if self.result.warning:
                note = self.result.warning
            elif MASK in self.result.matches:
                note = "Mask R-CNN 未记录置信度，保留全部预测框。第 2000 帧无标注，已排除。"
            else:
                note = "当前数据集缺少独立的 Mask R-CNN 预测，仅比较两组 YOLO。"
            if self.initial not in self.configs:
                note += f"  {self.initial} 缺少独立标注，暂不计分。"
            self.footer.setText(note + "  红框未匹配到标注，可能包含标注范围外的行人。")
            self.footer.setToolTip(note)
        self._refresh()

    def _refresh(self):
        if not self.result:
            return
        key = self.frame.value(), self.camera.currentIndex()
        if self.plan:
            self.camera_scores.blockSignals(True)
            self.camera_scores.setCurrentIndex(key[1])
            self.camera_scores.blockSignals(False)
            cutoffs = self.plan.uniform, self.plan.thresholds[key[1]]
            for slot, name, threshold in zip(SIZES, ("统一阈值", "相机自适应"), cutoffs):
                self.card_labels[slot].setText(f"{name}   ≥ {threshold:.2f}")
                self.row_labels[slot].setText(name)
        self.view.layers = []
        self.view.scores = []
        self.view.hover = None
        for i, (slot, size) in enumerate(self.display.items()):
            image = self.result.matches[size][key]
            score = cutoffs[i] if self.plan else SCORES[self.score.currentIndex()]
            hits, extras, missing = image.visible(score)
            self.view.layers.append((hits, extras, missing, image.gt))
            total = len(hits) + len(extras)
            count = f"{total} 框"
            if size == MASK:
                self.view.scores.append(None)
                tip = "未记录置信度，固定使用已保存的预测框"
            else:
                scores = image.predictions[:, 4]
                keep = image.keep(score)
                matched = image.assigned >= 0
                self.view.scores.append((scores[keep & matched], scores[keep & ~matched]))
                tip = f"已筛去 {len(scores)-total} 个低于 {score:.2f} 的预测框"
                if self.view.panes == 2 and total < len(scores):
                    count += f"  ·  已筛去 {len(scores)-total}"
            self.image_counts[i].setText(count)
            self.cards[slot].setToolTip(tip)
            gap = "&nbsp;&nbsp;"
            self.image_details[i].setText(gap.join(
                f"<b style='color:{color}'>{key_name} {len(boxes)}</b>"
                for key_name, color, boxes in zip(("TP", "FP", "FN"), COLORS, (hits, extras, missing))
            ))
        self.view.update()
        self._summary()

    def _summary(self):
        if not self.result:
            return
        cam, scope = self.camera.currentIndex(), self.scope.currentIndex()
        score = SCORES[self.score.currentIndex()]
        frames, cameras = len(self.frames), self.result.cfg["cameras"]
        camera = self.camera.currentText()
        coverage = (
            f"{frames} 个标注帧  ·  {cameras} 路相机  ·  {frames*cameras:,} 张图",
            f"{camera}  ·  {frames} 张图",
            f"{camera}  ·  第 {self.frame.value()} 帧",
        )
        tag = "验证集" if self.plan else f"YOLO ≥ {score:.2f}"
        self.notice.setText(f"{self.dataset.currentText()}  ·  {tag}  ·  {coverage[scope]}")
        f1 = {}
        rows = []
        for i, (slot, size) in enumerate(self.display.items()):
            if scope == 2:
                if self.plan:
                    score = self.plan.thresholds[cam] if i else self.plan.uniform
                row = self.result.matches[size][self.frame.value(), cam].counts(score)
            elif self.plan:
                row = self.plan.summary(i, cam if scope else None)
            else:
                row = self.result.summary(size, score, cam if scope else None)
            rows.append(row)
            values = [f"{n:,}" for n in (row.tp+row.fp, row.tp+row.fn, row.tp, row.fp, row.fn)]
            for cell, value in zip(self.cells[slot], values):
                cell.setText(value)
            for cell, metric in zip(self.cells[slot][5:], row.metrics):
                cell.set_value(metric)
            if row.metrics[2] is not None:
                f1[slot] = row.metrics[2]
        self.best.clear()
        if self.plan:
            if len(f1) == 2:
                delta = (f1[SIZES[1]] - f1[SIZES[0]]) * 100
                self.best.setText(f"F1 变化   {delta:+.2f} 个百分点" if abs(delta) >= .005 else "F1 基本持平")
            if not self.result.warning and not self.view.pixmap.isNull():
                self._adaptive_note(cam, *rows)
            return
        if f1:
            highest = max(f1.values())
            leaders = [evaluation_label(self.display[k]) for k, v in f1.items() if v == highest]
            winner = leaders[0] if len(leaders) == 1 else f"{len(leaders)} 项并列"
            self.best.setText(f"F1 最高   {winner}   {highest:.2%}")

    def _adaptive_note(self, cam, before, after):
        split = len(self.result.frames) - len(self.frames)
        hint = "点击上方相机切换画面。"
        if self.plan.thresholds[cam] == self.plan.uniform:
            other = next((i for i, x in enumerate(self.plan.thresholds)
                          if x != self.plan.uniform), None)
            hint = (f"C{cam+1} 阈值相同，点 C{other+1} 查看区别。" if other is not None
                    else "各相机与统一阈值相同。")
        note = (f"漏检 {after.fn-before.fn:+,}   ·   未匹配预测 {after.fp-before.fp:+,}     |     "
                f"前 {split} 个标注帧选阈值，后 {len(self.frames)} 个验证"
                f"（帧号 {self.frames[0]}–{self.frames[-1]}）。{hint}")
        self.footer.setText(note)
        self.footer.setToolTip("变化量为当前统计范围内的自适应结果减去统一阈值结果。"
                               "未匹配的框也可能是标注范围外的行人。")

    def _export(self):
        filename = self.dataset.currentText() + ("_adaptive.csv" if self.plan else "_summary.csv")
        title = "导出每路相机的阈值和验证结果" if self.plan else "导出各检测源和所有相机的汇总"
        dest, _ = QFileDialog.getSaveFileName(self, title,
                                              str(Path.home()/filename), "CSV (*.csv)")
        if dest:
            try:
                if self.plan:
                    write_report(dest, self.result, self.plans)
                else:
                    self.result.write_csv(dest)
                self.notice.setText(f"已导出各检测源和分相机统计至 {dest}")
            except OSError as exc:
                QMessageBox.warning(self, "无法保存 CSV", str(exc))
