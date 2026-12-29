"""Wildtrack trajectory player. Scrubbing this view never moves the annotation frame."""
import re
from math import dist
from pathlib import Path

from PyQt5.QtCore import Qt, QRectF, QThreadPool, QTimer, pyqtSlot
from PyQt5.QtGui import QColor, QPen
from PyQt5.QtWidgets import (QDialog, QFileDialog, QFrame, QHBoxLayout, QLineEdit,
                             QMessageBox, QPushButton, QSlider, QStackedWidget, QVBoxLayout, QWidget)

from app.location_dialog import CSS, InspectMap, EvaluationJob, fill, table
from app.main_widgets import button, label, u
from app.track_layer import Tag, color_for, dot, trail_items
from app.tracking import export_tracks


EXTRA = """
QDialog#locations QFrame#card {background:#152338; border:1px solid #304561; border-radius:9px;}
QDialog#locations QLabel#value {font-size:24px; font-weight:700; color:#78e9cf;}
QDialog#locations QLabel#reidPhoto {background:#0b1524; color:#a9bbd2; border-radius:6px; font-size:12px;}
QDialog#locations QLabel#reidCaption {color:#bcd1eb; font-size:12px;}
QDialog#locations QLineEdit#trackSearch {background:#0a1321; color:#f5f9ff; border:1px solid #405a7b;
    border-radius:7px; padding:7px 10px; selection-background-color:#265fa6; selection-color:white;}
QDialog#locations QLineEdit#trackSearch:focus {border-color:#68a8ff;}
QDialog#locations QSlider::groove:horizontal {height:5px; border-radius:2px; background:#253854;}
QDialog#locations QSlider::sub-page:horizontal {background:#438af0;}
QDialog#locations QSlider::handle:horizontal {width:14px; margin:-5px 0; background:#83bcff; border-radius:7px;}
"""


class TrackDialog(QDialog):
    def __init__(self, parent, result, projector, frame):
        super().__init__(parent)
        self.setObjectName("locations")
        mode = "ReID 外观辅助" if result.reid else "普通跟踪"
        self.setWindowTitle(f"Wildtrack · 跨帧行人跟踪 · {mode}")
        self.context = f"Wildtrack   ·   {result.source}   ·   {mode}   ·   组内最大间距 {result.radius_cm} cm"
        self.setWindowModality(Qt.WindowModal)
        self.setWindowFlag(Qt.WindowMaximizeButtonHint, True)
        self.setWindowFlag(Qt.WindowContextHelpButtonHint, False)
        self.setAttribute(Qt.WA_DeleteOnClose)
        self.setStyleSheet(re.sub(r"(\d+)px", lambda m: f"{u(int(m[1]))}px", CSS+EXTRA))
        area = parent.screen().availableGeometry()
        self.resize(min(u(1240), area.width()-36), min(u(800), area.height()-64))
        self.result, self.projector = result, projector
        self.cfg = parent.ds.current_cfg
        self.items = []
        self.current = []
        self.selected = None
        self.search_id = None
        self.busy, self.stats = False, None
        self.timer = QTimer(self)
        self.timer.setInterval(500)
        self.timer.timeout.connect(self.advance)
        self.finished.connect(self.timer.stop)
        root = QVBoxLayout(self)
        root.setContentsMargins(u(18), u(14), u(18), u(14))
        root.setSpacing(u(10))
        head = QHBoxLayout()
        head.addWidget(label("跨帧跟踪", "title"))
        head.addSpacing(u(12))
        self.tabs = []
        for i, text in enumerate(("运动轨迹", "跟踪评估")):
            b = button(text, lambda idx=i: self.switch(idx))
            b.setCheckable(True)
            self.tabs.append(b)
            head.addWidget(b)
        head.addStretch()
        self.export = button("导出全部 CSV", self.save, role="export")
        head.addWidget(self.export)
        head.addWidget(button("返回主界面", self.reject))
        root.addLayout(head)
        self.info = label("")
        self.info.setWordWrap(True)
        root.addWidget(self.info)
        self.pages = QStackedWidget()
        root.addWidget(self.pages, 1)
        self.hint = label("", "muted")
        self.hint.setWordWrap(True)
        root.addWidget(self.hint)
        self._player(parent.camera_grid.top_canvas.original_pixmap, frame)
        self._metrics()
        # Enter in the search field must never also trigger a dialog action.
        for b in self.findChildren(QPushButton):
            b.setAutoDefault(False)
        self.switch(0)
        self.refresh()

    def _player(self, pix, frame):
        page = QWidget()
        self.pages.addWidget(page)
        body = QVBoxLayout(page)
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(u(10))
        search = QHBoxLayout()
        search.setSpacing(u(10))
        search.addWidget(label("轨迹搜索"))
        self.search_edit = QLineEdit()
        self.search_edit.setObjectName("trackSearch")
        self.search_edit.setAccessibleName("搜索跟踪 ID")
        self.search_edit.setPlaceholderText("输入编号，如 210 或 T210")
        self.search_edit.setClearButtonEnabled(True)
        self.search_edit.setFixedWidth(u(250))
        self.search_edit.returnPressed.connect(self.find_track)
        self.search_edit.textEdited.connect(self.search_help)
        search.addWidget(self.search_edit)
        self.search_button = button("查看完整轨迹", self.find_track, role="export")
        search.addWidget(self.search_button)
        self.search_status = label("", "muted")
        self.search_status.setTextFormat(Qt.PlainText)
        self.search_status.setWordWrap(True)
        search.addWidget(self.search_status, 1)
        self.search_help()
        body.addLayout(search)
        mid = QHBoxLayout()
        mid.setSpacing(u(14))
        body.addLayout(mid, 1)
        self.map = InspectMap(self.cfg["top_scale"])
        self.map.setMinimumWidth(u(230))
        self.map.original_pixmap = pix
        self.map._pixmap_item.setPixmap(pix)
        self.map.scene().setSceneRect(QRectF(pix.rect()))
        self.map.picked.connect(self.pick)
        mid.addWidget(self.map, 6)
        side = QVBoxLayout()
        mid.addLayout(side, 5)
        controls = QHBoxLayout()
        side.addLayout(controls)
        controls.addWidget(label("历史", "muted"))
        self.length = 20
        self.ranges = {}
        for length, text in ((10,"10 帧"), (20,"20 帧"), (50,"50 帧"), (None,"全部")):
            b = button(text, lambda n=length: self.set_length(n))
            b.setCheckable(True)
            b.setChecked(length == self.length)
            controls.addWidget(b)
            self.ranges[length] = b
        controls.addStretch()
        self.focus = button("只看选中", self.redraw)
        self.focus.setCheckable(True)
        controls.addWidget(self.focus)
        self.coords = table(["跟踪 ID", "视角数", "X (m)", "Y (m)", "观测帧数"])
        self.coords.setMinimumWidth(u(432))
        self.coords.currentCellChanged.connect(self.choose)
        side.addWidget(self.coords, 1)
        card = QFrame()
        card.setObjectName("card")
        block = QVBoxLayout(card)
        self.detail = label("")
        self.detail.setWordWrap(True)
        self.description = label("", "muted")
        self.description.setWordWrap(True)
        block.addWidget(self.detail)
        block.addWidget(self.description)
        self.appearance = None
        if self.result.reid:
            from app.reid_panel import AppearancePanel
            self.appearance = AppearancePanel(self.cfg)
            block.addWidget(self.appearance)
        actions = QHBoxLayout()
        self.start = button("轨迹起点", lambda: self.jump(0))
        self.end = button("轨迹终点", lambda: self.jump(-1))
        self.one = button("导出这条轨迹", lambda: self.save(True))
        for b in (self.start, self.end, self.one):
            actions.addWidget(b)
        block.addLayout(actions)
        side.addWidget(card)
        nav = QHBoxLayout()
        body.addLayout(nav)
        self.play = button("播放", self.toggle_play, role="export")
        nav.addWidget(self.play)
        self.prev = button("上一帧", lambda: self.step(-1))
        nav.addWidget(self.prev)
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setAccessibleName("轨迹回放进度")
        self.slider.setRange(0, len(self.result.frames)-1)
        self.slider.setValue(self.result.frames.index(frame))
        self.slider.sliderPressed.connect(self.pause)
        self.slider.valueChanged.connect(self.refresh)
        nav.addWidget(self.slider, 1)
        self.next = button("下一帧", lambda: self.step(1))
        nav.addWidget(self.next)
        self.time = label("")
        self.time.setMinimumWidth(u(152))
        self.time.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        nav.addWidget(self.time)

    def search_help(self):
        self.search_status.setStyleSheet("")
        self.search_status.setText(f"共 {len(self.result.paths)} 条轨迹，输入编号后按回车即可查看。"
                                   if self.result.paths else "当前设置下没有已确认的轨迹。")

    def find_track(self):
        # Look up the full sequence, including IDs absent from the current frame.
        match = re.fullmatch(r"[TtＴｔ]?\s*(\d{1,12})", self.search_edit.text().strip())
        key = int(match[1]) if match else None
        path = self.result.paths.get(key)
        if not path:
            self.search_status.setStyleSheet("color:#ffc687;")
            self.search_status.setText(f"当前设置下未找到 T{key:03d}，请核对编号、跟踪模式、检测源和间距。"
                                       if match else "请输入编号，例如 210 或 T210。")
            self.search_edit.setFocus()
            self.search_edit.selectAll()
            return
        self.pause()
        self.selected = key
        self.search_id = key
        self.focus.setChecked(True)
        self._apply_length(None)
        index = self.result.frames.index(path[-1].frame)
        if index == self.slider.value():
            self.refresh()  # No valueChanged signal when two tracks end together.
        else:
            self.slider.setValue(index)
        self._fit_map(path)
        self.search_edit.setText(path[0].label)
        self.search_edit.selectAll()
        self.search_status.setStyleSheet("color:#78e9cf;")
        self.search_status.setText(f"{path[0].label}  ·  第 {path[0].frame} – {path[-1].frame} 帧"
                                   f"  ·  {(path[-1].frame - path[0].frame)/10:.1f} 秒")

    def _fit_map(self, path=None):
        rect = self.map.sceneRect()
        if path:
            xs, ys = zip(*(self.projector.to_map(*p.position) for p in path))
            # Leave map context around the route, even for a stationary person.
            pad = min(rect.width(), rect.height()) * .14
            bounds = QRectF(min(xs), min(ys), max(xs)-min(xs), max(ys)-min(ys))
            rect = rect.intersected(bounds.adjusted(-pad, -pad, pad, pad))
        self.map.fitInView(rect, Qt.KeepAspectRatio)
        self.map._zoom = self.map.transform().m11()

    def _apply_length(self, length):
        self.length = length
        for n, b in self.ranges.items():
            b.setChecked(n == length)

    def set_length(self, length):
        self._apply_length(length)
        self.redraw()

    def pause(self):
        self.timer.stop()
        self.play.setText("播放")

    def toggle_play(self):
        if self.timer.isActive():
            self.pause()
            return
        if self.focus.isChecked() and self.selected is not None:
            path = self.result.paths[self.selected]
            if not path[0].frame <= self.frame < path[-1].frame:
                self.jump(0)
        elif self.slider.value() == self.slider.maximum():
            self.slider.setValue(0)
        self.timer.start()
        self.play.setText("暂停")

    def advance(self):
        if self.slider.value() >= self.slider.maximum() or (
                self.focus.isChecked() and self.selected is not None and
                self.frame >= self.result.paths[self.selected][-1].frame):
            self.pause()
        else:
            self.slider.setValue(self.slider.value()+1)

    def jump(self, index):
        if self.selected is not None:
            self.pause()
            self.slider.setValue(self.result.frames.index(self.result.paths[self.selected][index].frame))

    def step(self, offset):
        self.pause()
        self.slider.setValue(self.slider.value()+offset)

    def switch(self, index):
        self.pages.setCurrentIndex(index)
        for i, b in enumerate(self.tabs):
            b.setChecked(i == index)
        self.export.setText("导出评估 CSV" if index else "导出全部 CSV")
        self.export.setEnabled(not index or self.stats is not None)
        if not index:
            self.hint.setText("地图显示平滑后的跟踪位置，虚线表示中间缺少观测。导出可查看原始坐标。"
                              "滚轮缩放，双击复位。编号仅在当前跟踪模式、检测源和间距下有效。")
            if hasattr(self, "frame"):
                self.redraw()
            return
        self.pause()
        self.info.setText(self.context + "   ·   位置匹配距离 ≤ 50 cm")
        self.hint.setText("人工标注仅用于事后评估。标注范围外的行人也可能产生未匹配观测。相邻编号保持率只统计前后都能匹配标注的记录。")
        if self.stats is None and not self.busy:
            from app.track_eval import evaluate_tracks
            self.busy = True
            self.note.setText("正在按帧核对地面坐标和编号…")
            job = EvaluationJob(self.cfg, evaluate_tracks, self.result)
            job.signals.done.connect(self.evaluated, Qt.QueuedConnection)
            QThreadPool.globalInstance().start(job)

    def refresh(self):
        index = self.slider.value()
        self.frame = self.result.frames[index]
        self.prev.setEnabled(index > 0)
        self.next.setEnabled(index < self.slider.maximum())
        self.time.setText(f"第 {self.frame} 帧   ·   {self.frame/10:.1f} s")
        self.current = self.result.by_frame[self.frame]
        # When browsing all IDs, keep a visible selection after a large seek.
        if self.current and (self.selected is None or
                             (not self.focus.isChecked() and not any(
                                 p.track_id == self.selected for p in self.current))):
            # Start with a visible, informative moving example.
            def span(p):
                tail = self.result.trail(p, 20)
                return dist(tail[0].position, p.position)
            self.selected = max(self.current, key=span).track_id
        self.coords.blockSignals(True)
        self.coords.setRowCount(len(self.current))
        self.coords.clearSelection()
        self.coords.setCurrentCell(-1, -1)
        for i, p in enumerate(self.current):
            fill(self.coords, i, [p.label, len(p.group.members), *[f"{v/100:.2f}" for v in p.position],
                                  len(self.result.trail(p))], color_for(p.track_id))
            if self.selected == p.track_id:
                self.coords.selectRow(i)
        self.coords.blockSignals(False)
        self.redraw()

    def choose(self, row, *_):
        if 0 <= row < len(self.current):
            self.selected = self.current[row].track_id
            self.redraw()

    def pick(self, row):
        self.coords.selectRow(row)

    def redraw(self):
        if self.search_id is not None and (self.selected != self.search_id or not self.focus.isChecked()):
            if self.search_edit.text() == f"T{self.search_id:03d}":
                self.search_edit.clear()
                self.search_help()
            self.search_id = None
            self._fit_map()
        self.info.setText(self.context + f"     /     第 {self.frame} 帧   ·   全部视角   ·   当前 {len(self.current)} 条轨迹")
        scene = self.map.scene()
        for item in self.items:
            scene.removeItem(item)
        self.items.clear()
        def xy(sample):
            return self.projector.to_map(*sample.position)
        chosen = None
        for i, p in enumerate(self.current):
            selected = p.track_id == self.selected
            if not selected and self.focus.isChecked():
                continue
            color = color_for(p.track_id)
            if selected:
                chosen = p
            else:
                color.setAlpha(170)
            samples = self.result.trail(p, self.length)
            self.items.extend(trail_items(scene, samples, xy, self.result.step, color,
                                         3.6 if selected else 1.8, 6 if selected else 2))
            head = dot(scene, xy(p), p, 6 if selected else 4, color)
            head.setData(0, i)
            self.items.append(head)
            if selected:
                head.setZValue(9)
                badge = Tag(p, xy(p))
                badge.setData(0, i)
                badge.setZValue(10)
                scene.addItem(badge)
                self.items.append(badge)
                if len(samples)>1:
                    start = dot(scene, xy(samples[0]), samples[0], 4, QColor("#0e1624"))
                    start.setPen(QPen(color, 2))
                    start.setZValue(7)
                    self.items.append(start)
        for b in (self.start, self.end, self.one, self.focus):
            b.setEnabled(self.selected is not None)
        if self.appearance is not None:
            self.appearance.show_frame(self.frame, self.selected, self.result.paths.get(self.selected, ()),
                                       chosen, self.slider.isSliderDown())
        if self.selected is None:
            self.detail.setText("当前帧暂无已确认轨迹")
            self.description.setText("可通过下方进度条切换画面。")
            return
        path = self.result.paths[self.selected]
        self.detail.setText(f"{path[0].label}    ·    第 {path[0].frame} – {path[-1].frame} 帧    ·    共 {len(path)} 次观测")
        if chosen:
            self.description.setText(f"当前 {chosen.group.cameras}    ·    空心圈为显示段起点，实心点为当前位置")
        else:
            if path[0].frame < self.frame < path[-1].frame:
                tail = [p for p in path if p.frame < self.frame and
                        (self.length is None or self.frame-p.frame < self.result.step*self.length)]
                self.items.extend(trail_items(scene, tail, xy, self.result.step,
                                              color_for(self.selected), 2.5))
                self.description.setText("该编号在当前帧缺少观测，仅显示之前的路线。")
            else:
                self.description.setText("选中编号在当前帧没有观测，可跳到该轨迹的起点或选择其他编号。")

    def _metrics(self):
        page = QWidget()
        self.pages.addWidget(page)
        stack = QVBoxLayout(page)
        stack.setContentsMargins(0, u(12), 0, u(12))
        cards = QHBoxLayout()
        self.values = []
        for title in ("标注位置覆盖率", "相邻编号保持率", "相邻帧换号次数", "匹配位置中位误差",
                      "断轨次数", "断轨后换号次数"):
            card = QFrame()
            card.setObjectName("card")
            layout = QVBoxLayout(card)
            layout.addWidget(label(title, "muted"))
            val = label("—", "value")
            self.values.append(val)
            layout.addWidget(val)
            cards.addWidget(card)
        stack.addLayout(cards)
        stack.addSpacing(u(14))
        self.breakdown = table(["统计范围", "总数", "命中或保持", "未命中或切换"])
        self.breakdown.verticalHeader().setDefaultSectionSize(u(36))
        self.breakdown.setFixedHeight(u(190))
        stack.addWidget(self.breakdown)
        self.note = label("", "muted")
        self.note.setWordWrap(True)
        stack.addWidget(self.note)
        stack.addStretch(1)

    @pyqtSlot(object, str)
    def evaluated(self, stats, error):
        self.busy = False
        if stats is None:
            self.note.setText(f"评估失败，{error}。点击跟踪评估重试。")
            return
        self.stats = s = stats
        self.export.setEnabled(True)
        def pct(v):
            return "—" if v is None else f"{v:.2%}"
        values = [pct(s.coverage), pct(s.continuity), f"{s.switches:,}",
                    "—" if s.median_cm is None else f"{s.median_cm:.2f} cm",
                    f"{s.fragments:,}", f"{s.relink_switches:,}"]
        for widget, text in zip(self.values, values):
            widget.setText(text)
        self.breakdown.setRowCount(4)
        for i, (name, total, hit) in enumerate([("标注人次", s.gt, s.matched),
                                                ("轨迹位置观测", s.predicted, s.matched),
                                                ("两帧均匹配的相邻记录", s.paired, s.consistent),
                                                ("断轨后重新匹配", s.fragments, s.fragments-s.relink_switches)]):
            fill(self.breakdown, i, [name, f"{total:,}", f"{hit:,}", f"{total-hit:,}"])
        self.note.setText(f"按平滑后的地面位置核对 {s.frames} 个标注帧。{s.adjacent:,} 对同人相邻标注中，{s.paired:,} 对在前后两帧都匹配到轨迹。"
                          f"保留了 {s.jumps} 对标注位移超过 2 米的记录。\n"
                          "同一行人有连续标注时，匹配中断一帧或多帧后再次匹配，计一次断轨。"
                          "其中前后编号不同的，计入断轨后换号。")

    def save(self, single=False):
        from app.track_report import write_stats
        self.pause()
        result = self.result
        eval_mode = self.pages.currentIndex() == 1
        suffix = "metrics" if eval_mode else (f"T{self.selected:03d}" if single else "tracks")
        mode = "_ReID" if result.reid else ""
        name = f"Wildtrack_{result.source}_{result.radius_cm}cm{mode}_{suffix}.csv"
        path, _ = QFileDialog.getSaveFileName(self, "导出 CSV", str(Path.home()/name), "CSV (*.csv)")
        if not path:
            return
        try:
            if eval_mode:
                write_stats(path, [(result.source, result.radius_cm, self.stats)])
            else:
                export_tracks(path, result, self.selected if single else None)
            self.hint.setText(f"已保存到 {path}")
        except OSError as exc:
            QMessageBox.warning(self, "不能保存文件", str(exc))
