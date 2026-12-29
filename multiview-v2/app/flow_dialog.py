"""Area occupancy, crossings and density for local videos and saved camera sessions."""
import json
from pathlib import Path
import re
import cv2
from PyQt5.QtCore import Qt, QThread, QTimer, pyqtSignal
from PyQt5.QtWidgets import (QComboBox, QDialog, QFileDialog, QFrame, QGridLayout,
    QHBoxLayout, QLineEdit, QPushButton, QSizePolicy, QSlider, QVBoxLayout, QWidget)
from .flow import DEFAULT_ZONE,validate_zone
from .flow_results import FlowData, FlowReport, export_flow, check_source
from .flow_visual import paint_frame, IN, OUT, ZONE
from .flow_widgets import Canvas,Trend
from .location_dialog import CSS, fill, table
from .main_widgets import button, label, u

STYLE = """
QDialog#locations QFrame#metric {border:1px solid #2b425f; border-radius:9px; background:#15243a;}
QDialog#locations QLineEdit, QDialog#locations QComboBox {background:#111e30; border:1px solid #405773;
 border-radius:6px; padding:5px 7px; color:#e3edff;}
QDialog#locations QComboBox QAbstractItemView {background:#132338; color:white; selection-background-color:#2e5383;}
QDialog#locations QPushButton {padding:6px 10px;}
QDialog#locations QPushButton:checked {background:#185056; color:#8affeb; border-color:#278783;}
QDialog#locations QSlider::groove:horizontal {height:5px; background:#334863; border-radius:2px;}
QDialog#locations QSlider::sub-page:horizontal {background:#4494f6;}
QDialog#locations QSlider::handle:horizontal {background:#9ac7ff;width:14px;margin:-5px 0;border-radius:7px;}
"""


class Job(QThread):
    progress = pyqtSignal(int)

    def __init__(self, func):
        super().__init__()
        self.func = func
        self.result = self.error = None

    def check(self):
        if self.isInterruptionRequested():
            raise InterruptedError()

    def run(self):
        try:
            self.result = self.func(self.check,self.progress.emit)
        except InterruptedError:
            self.error = "已取消操作"
        except Exception as exc:
            self.error = str(exc) or type(exc).__name__


class FlowDialog(QDialog):
    def __init__(self, parent, source, folder):
        super().__init__(parent)
        self.source, self.folder = Path(source),Path(folder)
        self.cap = self.report = self.job = self.image = None
        self.mode, self.frame, self.next_frame = "tracks",0,0
        self.editing = self.closing = self.restart = False
        self.last_export = None
        self.timer = QTimer(self)
        self.timer.setTimerType(Qt.PreciseTimer)
        self.timer.timeout.connect(self.advance)
        self.setObjectName("locations")
        self.setWindowTitle("人流统计  ·  "+self.source.name)
        self.setWindowFlag(Qt.WindowMaximizeButtonHint,True)
        self.setWindowFlag(Qt.WindowContextHelpButtonHint,False)
        self.setStyleSheet(re.sub(r"(\d+)px",lambda m:f"{u(int(m[1]))}px",CSS+STYLE))
        area = self.screen().availableGeometry()
        self.resize(min(u(1270),area.width()-36),min(u(840),area.height()-58))
        self._build()
        self.finished.connect(self._release)
        self.calculate(DEFAULT_ZONE)

    def _build(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(u(16),u(12),u(16),u(12))
        root.setSpacing(u(9))
        top = QHBoxLayout()
        top.addWidget(label("人流统计","title"))
        top.addSpacing(u(8))
        self.subtitle = label("正在读取本地结果…","muted")
        self.subtitle.setTextFormat(Qt.PlainText)
        self.subtitle.setSizePolicy(QSizePolicy.Ignored,QSizePolicy.Preferred)
        top.addWidget(self.subtitle,1)
        self.include_video = button("统计视频 · 关")
        self.include_video.setCheckable(True)
        self.include_video.toggled.connect(
            lambda enabled:self.include_video.setText("统计视频 · 开" if enabled else "统计视频 · 关"))
        self.include_video.setToolTip("同时导出带区域、人数和累计进出次数的无声 MP4")
        self.export_btn = button("导出统计",self.export,role="export")
        self.back = button("返回",self.reject)
        for widget in [self.include_video,self.export_btn,self.back]:
            top.addWidget(widget)
        root.addLayout(top)
        middle = QHBoxLayout()
        middle.setSpacing(u(13))
        left = QVBoxLayout()
        left.setSpacing(u(8))
        self.tools = QWidget()
        tools = QHBoxLayout(self.tools)
        tools.setContentsMargins(0,0,0,0)
        self.modes = {}
        for mode,title in [("tracks","进出跟踪"),("current","当前帧密度"),("all","全片热力图")]:
            b = button(title,lambda m=mode:self.set_mode(m))
            b.setCheckable(True)
            b.setChecked(mode=="tracks")
            self.modes[mode] = b
            tools.addWidget(b)
        tools.addStretch()
        self.zone_btn = button("划定区域",self.begin)
        self.load_btn = button("载入",self.load)
        self.load_btn.setToolTip("从已导出的 flow_summary.json 复用区域")
        self.reset_btn = button("恢复默认",lambda:self.calculate(DEFAULT_ZONE))
        for b in [self.zone_btn,self.load_btn,self.reset_btn]:
            tools.addWidget(b)
        left.addWidget(self.tools)
        self.drawbar = QWidget()
        draw = QHBoxLayout(self.drawbar)
        draw.setContentsMargins(0,0,0,0)
        self.drawnote = label("","muted")
        self.drawnote.setSizePolicy(QSizePolicy.Ignored,QSizePolicy.Preferred)
        draw.addWidget(self.drawnote,1)
        self.undo_btn = button("撤销",lambda:self.canvas.undo())
        self.apply_btn = button("完成区域",self.apply,role="export")
        self.cancel_btn = button("取消",self.cancel)
        for b in [self.undo_btn,self.apply_btn,self.cancel_btn]:
            draw.addWidget(b)
        self.drawbar.hide()
        left.addWidget(self.drawbar)
        self.canvas = Canvas()
        self.canvas.changed.connect(self.draw_changed)
        self.canvas.submit.connect(self.apply)
        left.addWidget(self.canvas,1)
        self.note = label("","muted")
        self.note.setSizePolicy(QSizePolicy.Ignored,QSizePolicy.Preferred)
        left.addWidget(self.note)
        self.trend = Trend()
        self.trend.seek.connect(self.seek)
        left.addWidget(self.trend)
        self.nav = QWidget()
        nav = QHBoxLayout(self.nav)
        nav.setContentsMargins(0,0,0,0)
        self.play_btn = button("播放",self.play,role="export")
        self.prev = button("上一帧",lambda:self.seek(self.frame-1))
        self.next = button("下一帧",lambda:self.seek(self.frame+1))
        self.position = label("")
        self.position.setAlignment(Qt.AlignCenter)
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setAccessibleName("统计录像帧号")
        self.slider.sliderPressed.connect(self.pause)
        self.slider.valueChanged.connect(self.seek)
        for item in [self.play_btn,self.prev,self.slider,self.next,self.position]:
            nav.addWidget(item,1 if item==self.slider else 0)
        left.addWidget(self.nav)
        middle.addLayout(left,7)
        right = QVBoxLayout()
        right.setSpacing(u(8))
        self.stats = QGridLayout()
        self.stats.setSpacing(u(7))
        self.numbers = []
        self.captions = []
        for i,(name,color) in enumerate([("区域内人数",ZONE),("全片峰值","#f4f8ff"),
                                          ("全片进入",IN),("全片离开",OUT)]):
            card = QFrame()
            card.setObjectName("metric")
            layout = QVBoxLayout(card)
            layout.setSpacing(u(1))
            layout.setContentsMargins(u(13),u(9),u(12),u(9))
            heading = label(name,"muted")
            layout.addWidget(heading)
            row = QHBoxLayout()
            value = label("–")
            value.setStyleSheet(f"color:{color};font-size:{u(26)}px;font-weight:700;")
            row.addWidget(value)
            row.addWidget(label("人" if i<2 else "次","muted"))
            row.addStretch()
            layout.addLayout(row)
            self.numbers.append(value)
            self.captions.append(heading)
            self.stats.addWidget(card,i//2,i%2)
        right.addLayout(self.stats)
        self.peak_btn = button("跳到首次峰值",self.peak)
        self.peak_btn.setToolTip("查看区域人数第一次达到最高值时的画面")
        right.addWidget(self.peak_btn)
        self.now = label("","muted")
        self.now.setAlignment(Qt.AlignCenter)
        right.addWidget(self.now)
        eventbar = QHBoxLayout()
        self.event_title = label("进出记录")
        self.event_title.setStyleSheet("font-weight:600;")
        eventbar.addWidget(self.event_title)
        self.filter = QComboBox()
        self.filter.addItems(["全部","进入","离开"])
        self.filter.currentIndexChanged.connect(self.filter_rows)
        eventbar.addWidget(self.filter)
        self.query = QLineEdit()
        self.query.setPlaceholderText("搜编号，如 36")
        self.query.setClearButtonEnabled(True)
        self.query.setMinimumWidth(u(112))
        self.query.setMaxLength(16)
        self.query.textChanged.connect(self.filter_rows)
        self.query.returnPressed.connect(self.first_result)
        eventbar.addWidget(self.query,1)
        right.addLayout(eventbar)
        self.table = table(["方向","编号","时间（秒）","帧号"])
        self.table.setMinimumHeight(u(130))
        self.table.cellClicked.connect(self.select_event)
        self.table.cellActivated.connect(self.select_event)
        right.addWidget(self.table,1)
        self.explain = label("点击记录可跳转到越界帧。只计同一编号从边界一侧穿到另一侧的事件。","muted")
        self.explain.setWordWrap(True)
        right.addWidget(self.explain)
        middle.addLayout(right,3)
        root.addLayout(middle,1)
        self.status = label("","muted")
        self.status.setTextFormat(Qt.PlainText)
        self.status.setSizePolicy(QSizePolicy.Ignored,QSizePolicy.Preferred)
        root.addWidget(self.status)
        for b in self.findChildren(QPushButton):
            b.setAutoDefault(False)
        self.controls = (self.include_video,self.export_btn,self.tools,self.trend,self.nav,
                         self.peak_btn,self.table,self.query,self.filter)

    def message(self,text,error=False):
        self.status.setText(text)
        self.status.setToolTip(text)
        self.status.setStyleSheet("color:#ffbd82;" if error else "color:#9cb7d4;")

    def calculate(self,zone):
        self.pause()
        folder = self.folder
        data = self.report.data if self.report else None
        def work(check,progress):
            loaded = data or FlowData(folder,check)
            return FlowReport(loaded,zone,check)
        self._start(work,"计算区域人数和进出事件…")

    def _start(self,work,description):
        self.job = Job(work)
        self.message(description)
        for w in self.controls:
            w.setEnabled(False)
        self.back.setText("取消计算" if self.report is None else "取消任务")
        self.job.progress.connect(self._progress)
        self.job.finished.connect(self._done)
        self.job.start()

    def _progress(self,value):
        if not self.closing:
            self.message(f"正在生成统计录像    {value}%")

    def _done(self):
        job,self.job = self.job,None
        self.back.setText("返回")
        if self.closing:
            super().reject()
            return
        if job.error:
            self.message(job.error,True)
            if self.report is None:
                self.subtitle.setText("读取失败，请检查原视频与对应的结果目录")
                self.canvas.hide()
        elif isinstance(job.result,FlowReport):
            try:
                self.show_report(job.result)
            except (ValueError,cv2.error,OSError) as exc:
                self.message(str(exc),True)
        else:
            self.last_export = job.result
            self.message(f"导出完成    {job.result}")
        for w in self.controls:
            w.setEnabled(self.report is not None)
        if self.report:
            self.prev.setEnabled(self.frame>0)
            self.next.setEnabled(self.frame<self.report.data.length-1)
        job.deleteLater()

    def show_report(self,report):
        data = report.data
        if self.cap is None:
            if not self.source.is_file() or str(self.source).startswith(("//","\\\\")):
                raise ValueError("请先选择本地录像。")
            self.cap = cv2.VideoCapture(str(self.source))
            check_source(self.cap,data)
        self.report = report
        self.trend.report = report
        self.slider.blockSignals(True)
        self.slider.setRange(0,data.length-1)
        self.slider.blockSignals(False)
        name = "摄像头录像" if data.camera else self.source.name
        zone = "默认区域" if report.zone==DEFAULT_ZONE else f"自定义区域 · {len(report.zone)} 边形"
        self.subtitle.setText(f"{name}    ·    {zone}    ·    {data.length/data.fps:.1f} 秒")
        self.subtitle.setToolTip(self.subtitle.text())
        end = report.rows[-1]
        for widget,n in zip(self.numbers[1:],(report.peak.count,end.entries,end.exits)):
            widget.setText(str(n))
        self.peak_btn.setText(f"查看首次峰值    ·    {report.peak.time_s:.2f} 秒    ↗")
        self.table.setRowCount(len(report.events))
        self.table.clearSelection()
        for i,e in enumerate(report.events):
            fill(self.table,i,("进入" if e.direction=="in" else "离开",f"T{e.track_id:03d}",
                               f"{e.time_s:.2f}",str(e.frame)),IN if e.direction=="in" else OUT)
            for col in range(4):
                self.table.item(i,col).setToolTip(f"第 {e.frame} 帧越界，第 {e.confirmed_frame} 帧确认")
        self.query.clear()
        self.filter.setCurrentIndex(0)
        self.filter_rows()
        self.message("同一人往返可多次计数。视频开始时已在区域内，或在画面中消失，都不计进出。")
        self.seek(report.peak.frame)
        self.restart = True

    def filter_rows(self,*_):
        if not self.report:
            return
        text = self.query.text().strip()
        match = re.fullmatch(r"[TtＴｔ]?\s*(\d{1,12})",text)
        key = int(match[1]) if match else None
        option = self.filter.currentIndex()
        count = 0
        for i,e in enumerate(self.report.events):
            ok = (not text or key==e.track_id) and (not option or option==(1 if e.direction=="in" else 2))
            self.table.setRowHidden(i,not ok)
            count += int(ok)
        self.event_title.setText(f"进出 {count} 次")
        self.explain.setText("点击记录跳到越界帧。越界后连续两次在另一侧被观测到，才确认进出。" if count else
                             "没有符合条件的进出记录。可更换区域或清除筛选。")

    def first_result(self):
        for i in range(self.table.rowCount()):
            if not self.table.isRowHidden(i):
                self.table.selectRow(i)
                self.table.scrollToItem(self.table.item(i,0))
                self.select_event(i)
                return

    def select_event(self,i,*_):
        if self.job or self.editing:
            return
        event = self.report.events[i]
        self.set_mode("tracks")
        self.seek(event.frame)
        action = "进入" if event.direction=="in" else "离开"
        self.message(f"T{event.track_id:03d}   ·   {event.time_s:.2f} 秒{action}区域    ·    第 {event.frame} 帧越界，第 {event.confirmed_frame} 帧确认并计入累计值。")

    def peak(self):
        if self.mode=="all":
            self.set_mode("tracks")
        self.seek(self.report.peak.frame)
        self.message(f"首次峰值    {self.report.peak.count} 人   ·   第 {self.report.peak.frame} 帧")

    def set_mode(self,mode):
        self.mode = mode
        for key,b in self.modes.items():
            b.setChecked(key==mode)
        self.message("区域按脚点位置计数。全片热力图和当前帧密度均覆盖整个画面。")
        self._draw()

    def _draw(self):
        if self.image is None:
            return
        mode = "plain" if self.editing else self.mode
        self.canvas.image = paint_frame(self.image,self.report,self.frame,mode)
        self.canvas.update()
        labels = {"tracks":"绿色框为区域内行人，橙色提示离开。白点为区域外脚点。",
                  "current":"单帧密度   ·   每个跟踪脚点贡献 1，重叠处密度更高。颜色按本帧相对值显示。",
                  "all":"全片热力   ·   颜色越暖，脚点出现越频繁。滑动时间轴只切换底图。",
                  "plain":"左键依次点选多边形顶点，右键撤销。点击首点或「完成区域」闭合。"}
        self.note.setText(labels[mode])
        self.note.setToolTip(labels[mode])

    def _display(self,frame):
        data = self.report.data
        try:
            if self.frame!=frame or self.image is None:
                if frame!=self.next_frame and not self.cap.set(cv2.CAP_PROP_POS_FRAMES,frame):
                    raise ValueError("无法定位指定帧。")
                self.image = data.decode(self.cap)
                self.next_frame = frame+1
            self.frame = frame
            self._draw()
        except (cv2.error,ValueError,OSError) as exc:
            self.pause()
            self.next_frame = -1
            self.message(str(exc),True)
            return
        row = self.report.rows[data.index(frame)]
        self.numbers[0].setText(str(row.count))
        self.captions[0].setText(f"区内  /  全景 {row.total} 人")
        self.now.setText(f"截至当前    进 {row.entries} 次    ·    出 {row.exits} 次")
        self.position.setText(f"第 {frame} 帧    ·    {frame/data.fps:.2f} 秒")
        self.slider.blockSignals(True)
        self.slider.setValue(frame)
        self.slider.blockSignals(False)
        self.trend.frame = frame
        self.trend.update()
        self.prev.setEnabled(frame>0)
        self.next.setEnabled(frame<data.length-1)

    def seek(self,frame):
        if self.report and not self.editing:
            self.pause()
            self.restart = False
            self._display(max(0,min(frame,self.report.data.length-1)))

    def play(self):
        if self.timer.isActive():
            self.pause()
        else:
            if self.restart or self.frame==self.report.data.length-1:
                self.seek(0)
            self.timer.start(max(1,round(1000/self.report.data.fps)))
            self.play_btn.setText("暂停")

    def advance(self):
        last = self.report.data.length-1
        self._display(min(last,self.frame+1))
        if self.frame>=last:
            self.pause()

    def pause(self):
        self.timer.stop()
        self.play_btn.setText("播放")

    def _edit(self,on):
        self.editing = on
        self.drawbar.setVisible(on)
        self.tools.setVisible(not on)
        self.canvas.edit(on)
        for w in self.controls:
            w.setEnabled(not on)
        self._draw()
        if not on:
            self.prev.setEnabled(self.frame>0)
            self.next.setEnabled(self.frame<self.report.data.length-1)

    def begin(self):
        self.pause()
        self._edit(True)
        self.draw_changed()

    def draw_changed(self):
        count = len(self.canvas.vertices)
        self.drawnote.setText(f"绘制区域    ·    {count} 个顶点")
        self.undo_btn.setEnabled(count>0)
        self.apply_btn.setEnabled(count>=3)
        self.message("至少选择 3 个顶点，最多 32 个。按边界顺序点击，避免边线交叉。")

    def cancel(self):
        self._edit(False)
        self.message("已保留原统计区域。")

    def apply(self):
        try:
            zone = validate_zone(self.canvas.vertices)
        except ValueError as exc:
            self.message(str(exc),True)
            return
        self._edit(False)
        self.calculate(zone)

    def load(self):
        self.pause()
        name,_ = QFileDialog.getOpenFileName(self,"载入统计区域",str(self.folder),"区域配置 (*.json)")
        if not name:
            return
        try:
            values = json.loads(Path(name).read_text(encoding="utf-8-sig"))
            zone = validate_zone(values["zone"])
        except (KeyError,TypeError,ValueError,OSError) as exc:
            self.message(f"请载入导出的 flow_summary.json。{exc}",True)
            return
        self.calculate(zone)

    def export(self):
        self.pause()
        parent = QFileDialog.getExistingDirectory(self,"选择目录，统计结果将写入新文件夹",str(self.folder))
        if not parent:
            return
        report,source,video = self.report,self.source,self.include_video.isChecked()
        self._start(lambda check,progress:export_flow(report,source,parent,video,check,progress),"正在导出人数表、进出事件和热力图…")

    def reject(self):
        self.pause()
        if self.job is not None:
            self.closing = self.report is None or self.sender() is not self.back
            self.job.requestInterruption()
            self.message("正在取消任务…")
            return
        if self.editing:
            self.cancel()
            return
        super().reject()

    def _release(self,*_):
        self.pause()
        if self.cap is not None:
            self.cap.release()
            self.cap = None
