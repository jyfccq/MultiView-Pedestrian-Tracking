"""Review motion and ReID associations without assuming either is ground truth."""
import re
from pathlib import Path

import cv2
from PyQt5.QtCore import QThread, QTimer, Qt, pyqtSignal
from PyQt5.QtWidgets import (QComboBox, QDialog, QFileDialog, QFrame, QHBoxLayout,
                             QLineEdit, QPushButton, QSizePolicy, QSlider, QVBoxLayout)

from .location_dialog import CSS, fill, table
from .main_widgets import button, label, u
from .review import compare, export_review, number, transition
from .review_playback import Segment
from .review_retrack import retrack
from .video_dialog import Preview

STYLE = """
QDialog#locations QLineEdit,QDialog#locations QComboBox {
    background:#111e30; border:1px solid #3c5470; border-radius:6px; padding:6px 10px; color:#e3edff;}
QDialog#locations QLineEdit:focus {border:1px solid #5e9ffa;}
QDialog#locations QComboBox QAbstractItemView {
    background:#15263d; selection-background-color:#295386; color:#eaf2ff;}
QDialog#locations QFrame#pane {background:#152439; border:1px solid #30445f; border-radius:9px;}
QDialog#locations QSlider::groove:horizontal {height:5px; background:#2e3d55; border-radius:2px;}
QDialog#locations QSlider::sub-page:horizontal {background:#4894fc;}
QDialog#locations QSlider::handle:horizontal {background:#8ebfff;width:14px;margin:-5px 0;border-radius:7px;}
"""

ORANGE, MINT = "#ffca82", "#70e0c7"


class ReviewJob(QThread):
    progress = pyqtSignal(int)

    def __init__(self, viewer):
        super().__init__()
        self.folder, self.source = viewer.folder, viewer.source
        self.meta, self.paths = viewer.meta,viewer.paths
        self.result = None
        self.error = None
        self.percent = -1

    def check(self):
        if self.isInterruptionRequested():
            raise InterruptedError()

    def update_progress(self, n, total):
        value = int(n*100/total)
        if value != self.percent:
            self.percent = value
            self.progress.emit(value)

    def run(self):
        try:
            other = retrack(self.folder,self.source,self.meta,self.update_progress,self.check)
            args = (other,self.paths) if self.meta["reid"] else (self.paths,other)
            self.result = compare(*args,self.meta["fps"],self.check)
        except InterruptedError:
            self.error = "已取消对比"
        except FileNotFoundError as exc:
            self.error = "结果缺少文件，请确认检测、轨迹和原片完整。 " + Path(exc.filename or "detections.csv").name
        except Exception as exc:
            self.error = str(exc) or type(exc).__name__


class ReviewDialog(QDialog):
    def __init__(self, viewer):
        super().__init__(viewer)
        self.viewer, self.fps = viewer, viewer.fps
        self.length = viewer.meta["video_frames"] if viewer.samples else viewer.meta["frames"]
        self.report = self.segment = self.job = None
        self.frame = self.index = None
        self.closing = False
        self.timer = QTimer(self)
        self.timer.setTimerType(Qt.PreciseTimer)
        self.timer.timeout.connect(self.advance)
        self.setObjectName("locations")
        self.setWindowTitle("ReID 跟踪对比")
        self.setWindowFlag(Qt.WindowMaximizeButtonHint, True)
        self.setWindowFlag(Qt.WindowContextHelpButtonHint, False)
        self.setStyleSheet(re.sub(r"(\d+)px",lambda m:f"{u(int(m[1]))}px",CSS+STYLE))
        area = self.screen().availableGeometry()
        self.resize(min(u(1300),area.width()-36),min(u(814),area.height()-62))
        self._build()
        if viewer.review_report is None:
            self.job = ReviewJob(viewer)
            self.job.progress.connect(self._progress)
            self.job.finished.connect(self._complete)
            self.job.start()
        else:
            self._show_report(viewer.review_report)

    def _build(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(u(18),u(13),u(18),u(12))
        root.setSpacing(u(9))
        head = QHBoxLayout()
        head.addWidget(label("ReID 跟踪对比","title"))
        head.addSpacing(u(10))
        self.phase = label("准备对照同一批检测框…","muted")
        self.phase.setSizePolicy(QSizePolicy.Ignored,QSizePolicy.Preferred)
        head.addWidget(self.phase,1)
        self.export_btn = button("导出复核表",self.export,role="export")
        self.export_btn.setEnabled(False)
        head.addWidget(self.export_btn)
        self.back_btn = button("返回单人轨迹",self.reject)
        head.addWidget(self.back_btn)
        root.addLayout(head)
        self.previews, self.ids, self.notes = [],[],[]
        images = QHBoxLayout()
        images.setSpacing(u(12))
        for name,tone in [("ReID 关闭",ORANGE),("ReID 开启",MINT)]:
            card = QFrame()
            card.setObjectName("pane")
            panel = QVBoxLayout(card)
            panel.setContentsMargins(u(5),u(7),u(5),u(5))
            title = QHBoxLayout()
            title.setContentsMargins(u(9),0,u(9),u(1))
            item = label(name)
            item.setStyleSheet(f"font-weight:700;color:{tone};")
            title.addWidget(item)
            note = label("","muted")
            title.addSpacing(u(6))
            title.addWidget(note,1)
            current = label("")
            current.setStyleSheet(f"font-weight:700;color:{tone};")
            title.addWidget(current)
            panel.addLayout(title)
            preview = Preview()
            preview.hint = "正在对齐检测框"
            panel.addWidget(preview,1)
            self.previews.append(preview)
            self.ids.append(current)
            self.notes.append(note)
            images.addWidget(card,1)
        root.addLayout(images,6)
        controls = QHBoxLayout()
        self.play_btn = button("播放片段",self.play,role="export")
        self.prev = button("上一帧",lambda:self.seek(self.frame-1))
        self.next = button("下一帧",lambda:self.seek(self.frame+1))
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setAccessibleName("片段帧号")
        self.slider.sliderPressed.connect(self.pause)
        self.slider.valueChanged.connect(self.seek)
        self.time = label("")
        self.time.setMinimumWidth(u(146))
        self.time.setAlignment(Qt.AlignCenter)
        self.slow = button("0.5 倍速",self._speed)
        self.zoom = button("局部放大",self._zoom)
        for item in [self.slow,self.zoom]:
            item.setCheckable(True)
            item.setChecked(True)
        self.controls = [self.play_btn,self.prev,self.slider,self.next,self.time,self.slow,self.zoom]
        for item in self.controls:
            controls.addWidget(item,1 if item==self.slider else 0)
            item.setEnabled(False)
        root.addLayout(controls)
        bottom = QHBoxLayout()
        bottom.setSpacing(u(14))
        left = QVBoxLayout()
        tools = QHBoxLayout()
        self.kind = QComboBox()
        self.kind.addItems(["全部片段","编号分歧","共同缺口","待复核"])
        self.kind.currentIndexChanged.connect(self._filter)
        self.filter_edit = QLineEdit()
        self.filter_edit.setPlaceholderText("搜编号，如 36")
        self.filter_edit.setToolTip("输入关闭或开启 ReID 任一侧的编号。两侧的编号独立分配。")
        self.filter_edit.setClearButtonEnabled(True)
        self.filter_edit.setMaximumWidth(u(195))
        self.filter_edit.setMinimumWidth(u(159))
        self.filter_edit.textChanged.connect(self._filter)
        self.filter_edit.returnPressed.connect(self._filter)
        self.count = label("","muted")
        tools.addWidget(self.kind)
        tools.addWidget(self.filter_edit)
        tools.addWidget(self.count,1,Qt.AlignRight|Qt.AlignVCenter)
        left.addLayout(tools)
        self.table = table(["复核原因","帧区间","关闭时编号","开启时编号","人工复核"])
        self.table.setMinimumHeight(u(108))
        self.table.currentCellChanged.connect(self._choose)
        left.addWidget(self.table,1)
        bottom.addLayout(left,7)
        panel = QFrame()
        panel.setObjectName("pane")
        right = QVBoxLayout(panel)
        right.setContentsMargins(u(13),u(10),u(13),u(10))
        right.setSpacing(u(7))
        self.title = label("片段详情")
        self.title.setStyleSheet("font-weight:700;color:#e3efff;")
        right.addWidget(self.title)
        self.pair = QComboBox()
        self.pair.currentIndexChanged.connect(self._pair_changed)
        self.pair.hide()
        right.addWidget(self.pair)
        self.detail = label("自动对齐两侧的相同检测框。结果只供复核。","muted")
        self.detail.setWordWrap(True)
        right.addWidget(self.detail,1)
        jump = QHBoxLayout()
        self.before = button("变化前",lambda:self.seek(self.segment.change.first))
        self.after = button("变化后",lambda:self.seek(self.segment.change.last))
        jump.addWidget(self.before,1)
        jump.addWidget(self.after,1)
        right.addLayout(jump)
        mark = QHBoxLayout()
        mark.addWidget(label("我的判断"))
        self.review_choice = QComboBox()
        self.review_choice.addItems(["待复核","开启更好","关闭更好","两边相当","难以判断"])
        self.review_choice.currentIndexChanged.connect(self._decide)
        mark.addWidget(self.review_choice,1)
        right.addLayout(mark)
        bottom.addWidget(panel,4)
        root.addLayout(bottom,4)
        self.hint = label("对比沿用已保存的检测框，无需重新运行 YOLO。","muted")
        self.hint.setWordWrap(True)
        root.addWidget(self.hint)
        for b in self.findChildren(QPushButton):
            b.setAutoDefault(False)
        for item in (self.kind,self.filter_edit,self.review_choice,self.before,self.after):
            item.setEnabled(False)
        self._speed()

    def _progress(self, value):
        if not self.closing:
            mode = "运动跟踪" if self.viewer.reid else "ReID 外观关联"
            self.phase.setText(f"正在重算{mode}    {value}%" if value<100 else "正在定位分歧片段…")

    def _complete(self):
        if self.closing:
            super().reject()
        elif self.job.error:
            self.phase.setText("对比未完成")
            self._empty("暂时无法比较")
            self.detail.setText(self.job.error[-240:])
        elif self.job.result is not None:
            self.viewer.review_report = self.job.result
            self._show_report(self.job.result)

    def _show_report(self, report):
        self.report = report
        n = len(report.events)
        gaps = n-report.splits
        source = "摄像头录像" if self.viewer.samples else "导入视频"
        self.phase.setText(f"{source}   ·   共同检测框 {report.common:,}   ·   编号分歧 {report.splits} 段   ·   共同缺口 {gaps} 段")
        self.phase.setToolTip(self.phase.text())
        for widget, paths in zip(self.notes,[report.off,report.on]):
            widget.setText(f"{len(paths):,} 条轨迹")
        self._hint()
        self.table.setRowCount(n)
        for i,event in enumerate(report.events):
            c = event.primary
            fill(self.table,i,[event.kind,f"{event.first} – {event.last}",
                               transition(c.off),transition(c.on),report.decisions.get(i,"待复核")],
                 "#aac6ed" if event.kind=="共同缺口" else ORANGE)
        if not n:
            self._empty("未找到可复核片段" if report.common else "两侧没有可对齐的检测框")
            return
        for item in (self.export_btn,self.filter_edit,self.kind):
            item.setEnabled(True)
        self._filter()

    def _hint(self):
        msg = "分歧仅供复核，不能直接算作跟踪错误。人工判断在本次单人轨迹窗口中保留，请导出保存。"
        if self.viewer.samples:
            msg += "  摄像头录像压缩和坐标取整可能影响重算结果。"
        self.hint.setText(msg)

    def _filter(self, *_):
        if not self.report:
            return
        text = self.filter_edit.text().strip()
        match = re.fullmatch(r"[TtＴｔ]?\s*(\d{1,12})",text)
        key = int(match[1]) if match else None
        kind = self.kind.currentIndex()
        visible = []
        for i,e in enumerate(self.report.events):
            ok = (not text or e.includes(key)) and (
                kind==0 or (kind==1 and e.kind!="共同缺口") or
                (kind==2 and e.kind=="共同缺口") or (kind==3 and i not in self.report.decisions))
            self.table.setRowHidden(i,not ok)
            if ok:
                visible.append(i)
        self.count.setText(f"{len(visible)} / {len(self.report.events)} 段")
        if not visible:
            self._empty("没有符合筛选条件的片段")
            return
        i = self.index if self.index in visible else visible[0]
        self.table.setCurrentCell(i,0)
        if i != self.index:
            self._choose(i)
        self.table.scrollToItem(self.table.item(i,0))

    def _empty(self, note):
        self.pause()
        self.segment = self.index = self.frame = None
        self.table.clearSelection()
        self.pair.hide()
        self.title.setText(note)
        self.detail.setText("没有分歧不代表识别完全正确。相同的错误或两边同时漏检的情况仍需人工核对。")
        self.time.clear()
        for item in self.controls + [self.before,self.after,self.review_choice]:
            item.setEnabled(False)
        for item,caption in zip(self.previews,self.ids):
            caption.clear()
            item.pix = type(item.pix)()
            item.hint = note
            item.update()

    def _choose(self, row, *_):
        if not self.report or row < 0 or self.table.isRowHidden(row):
            return
        self.index = row
        event = self.report.events[row]
        self.review_choice.blockSignals(True)
        self.review_choice.setCurrentText(self.report.decisions.get(row,"待复核"))
        self.review_choice.blockSignals(False)
        self.pair.blockSignals(True)
        self.pair.clear()
        for c in event.changes:
            self.pair.addItem(f"第 {c.first} – {c.last} 帧    ·    {transition(c.off)}    /    {transition(c.on)}")
        chosen = event.changes.index(event.primary)
        self.pair.setCurrentIndex(chosen)
        self.pair.blockSignals(False)
        self.pair.setVisible(len(event.changes)>1)
        self._pair_changed(chosen)

    def _pair_changed(self, position):
        if position < 0 or self.index is None:
            return
        self.pause()
        event = self.report.events[self.index]
        c = event.changes[position]
        self.segment = Segment(self.report,c,self.fps,self.length,self.viewer.shape,self.viewer.samples)
        self.title.setText(f"{event.kind}    ·    第 {c.first} – {c.last} 帧")
        if event.kind=="共同缺口":
            detail = f"两侧都有 {c.support} 次检测未匹配，随后都沿用原编号。虚线连接缺口两端。"
        else:
            same = "关闭" if c.off[0]==c.off[1] else "开启"
            other = "开启" if same=="关闭" else "关闭"
            values = c.on if other=="开启" else c.off
            detail = (f"{same}时沿用原编号，{other}时从 {number(values[0])} 换为 {number(values[1])}。"
                      "请核对前后是否为同一行人。")
        self.detail.setText(detail)
        self.detail.setToolTip(detail)
        self.before.setText(f"前帧  {c.first}")
        self.after.setText(f"后帧  {c.last}")
        for item in self.controls + [self.review_choice,self.before,self.after]:
            item.setEnabled(True)
        self.slider.blockSignals(True)
        self.slider.setRange(self.segment.start,self.segment.end)
        self.slider.blockSignals(False)
        self.seek(min(self.segment.end,c.last+round(.4*self.fps)))
        self.restart = True

    def _decide(self, choice):
        if self.index is None:
            return
        value = self.review_choice.currentText()
        if choice:
            self.report.decisions[self.index] = value
        else:
            self.report.decisions.pop(self.index,None)
        self.table.item(self.index,4).setText(value)
        self.hint.setText(f"已判定 {len(self.report.decisions)} / {len(self.report.events)} 段。请导出复核表保存判断，原始轨迹保持不变。")
        if self.kind.currentIndex()==3:
            self._filter()

    def _speed(self):
        half = self.slow.isChecked()
        self.slow.setText("0.5 倍速" if half else "1 倍速")
        self.timer.setInterval(max(1,round((2000 if half else 1000)/self.fps)))

    def _zoom(self):
        self.zoom.setText("局部放大" if self.zoom.isChecked() else "全画面")
        if self.segment:
            self._display(self.frame)

    def seek(self, frame):
        if not self.segment:
            return
        self.pause()
        self.restart = False
        self._display(max(self.segment.start,min(frame,self.segment.end)))

    def _display(self, frame):
        self.frame = frame
        self.slider.blockSignals(True)
        self.slider.setValue(frame)
        self.slider.blockSignals(False)
        self.prev.setEnabled(frame>self.segment.start)
        self.next.setEnabled(frame<self.segment.end)
        self.time.setText(f"第 {frame} 帧  ·  {frame/self.fps:.2f} s")
        try:
            image = self.viewer._read(frame)
            for i,(view,p) in enumerate(self.segment.frames(image,frame,self.zoom.isChecked())):
                self.previews[i].show_frame(view)
                self.ids[i].setText(p.label if p is not None else "未匹配")
        except (ValueError,OSError,cv2.error) as exc:
            self.pause()
            self.hint.setText(str(exc))
            for preview,text in zip(self.previews,self.ids):
                preview.pix = type(preview.pix)()
                preview.hint = "此帧无法解码"
                preview.update()
                text.clear()

    def play(self):
        if self.timer.isActive():
            self.pause()
            return
        if self.restart or self.frame==self.segment.end:
            self.seek(self.segment.start)
        self.timer.start()
        self.play_btn.setText("暂停播放")

    def pause(self):
        self.timer.stop()
        self.play_btn.setText("播放片段")

    def advance(self):
        self._display(min(self.frame+1,self.segment.end))
        if self.frame==self.segment.end:
            self.pause()

    def export(self):
        self.pause()
        name,_ = QFileDialog.getSaveFileName(self,"保存全部复核片段",str(self.viewer.folder/"ReID_review.csv"),
                                             "CSV 表格 (*.csv)")
        if not name:
            return
        dst = Path(name)
        reserved = {"tracks.csv","track_index.csv","frames.csv","detections.csv","summary.json",
                    "annotated.mp4","tracked.mp4","capture.mp4","motion_only.csv"}
        if (dst.resolve() == self.viewer.source.resolve() or
                (dst.resolve().parent==self.viewer.folder.resolve() and dst.resolve().name.lower() in reserved)):
            self.hint.setText("请使用新的文件名，保留原始视频和跟踪数据。")
            return
        try:
            export_review(dst,self.report,self.fps)
            self.hint.setText(f"已导出全部 {len(self.report.events)} 段及人工判断。多次分歧按变化点分行记录。  {dst.name}")
        except OSError as exc:
            self.hint.setText(f"无法保存复核表，{exc}")

    def reject(self):
        self.pause()
        if self.job and self.job.isRunning():
            self.closing = True
            self.job.requestInterruption()
            self.phase.setText("正在取消对比…")
            self.back_btn.setEnabled(False)
            return
        super().reject()
