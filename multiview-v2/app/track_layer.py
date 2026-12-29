"""Offscreen sequence preparation and transient trajectory overlays."""
from copy import deepcopy
from threading import Event

from PyQt5.QtCore import Qt, QObject, QRectF, QRunnable, QThreadPool, pyqtSignal, pyqtSlot
from PyQt5.QtGui import QBrush, QColor, QPainter, QPainterPath, QPen
from PyQt5.QtWidgets import QApplication, QGraphicsItem, QMessageBox

from app.main_widgets import button, u
from app.tracking import MAX_MISSED, REID_MAX_MISSED, build_tracks


def color_for(track_id):
    return QColor.fromHsv((track_id*137+162) % 360, 154, 255)


def paint_ids(canvas):
    """Place IDs at display scale. Hide crowded tags until the user zooms in."""
    painter = QPainter(canvas.viewport())
    painter.setRenderHint(QPainter.Antialiasing)
    font = painter.font()
    small = canvas.viewport().width() < u(520)
    font.setPixelSize(u(10 if small else 12))
    font.setBold(True)
    painter.setFont(font)
    limit = QRectF(canvas.viewport().rect()).adjusted(1, 1, -1, -1)
    occupied = [QRectF(0, 0, u(113), u(37))]
    placed = 0
    for priority, point, xy in sorted(canvas.track_labels, key=lambda row: -row[0]):
        anchor = canvas.mapFromScene(*xy)
        if not limit.contains(anchor):
            continue
        width = painter.fontMetrics().horizontalAdvance(point.label)+u(9)
        height = u(16 if small else 19)
        x = max(1, min(anchor.x()-width/2, limit.right()-width))
        for y in (anchor.y()-height-u(6), anchor.y()+u(6)):
            rect = QRectF(x, y, width, height)
            if not limit.contains(rect) or any(rect.intersects(r) for r in occupied):
                continue
            color = color_for(point.track_id)
            painter.setPen(QPen(color, 1))
            painter.setBrush(QColor(8, 16, 29, 225))
            painter.drawRoundedRect(rect, u(4), u(4))
            painter.drawText(rect, Qt.AlignCenter, point.label)
            occupied.append(rect.adjusted(-3, -2, 3, 2))
            placed += 1
            break
        if small and placed >= 5:
            break
    painter.end()


class Tag(QGraphicsItem):
    """A screen-size ID label. Its origin lies on the corresponding footpoint."""
    def __init__(self, point, xy):
        super().__init__()
        self.text = point.label
        self.color = color_for(point.track_id)
        self.size = u(12)
        self.setPos(*xy)
        self.setFlag(QGraphicsItem.ItemIgnoresTransformations)
        self.setAcceptedMouseButtons(Qt.NoButton)
        self.setToolTip(point.description())
        self.setZValue(8)

    def boundingRect(self):
        w = self.size*(.68*len(self.text)+.85)
        return QRectF(-w/2, -2.1*self.size, w, self.size*1.55)

    def paint(self, painter, option, widget=None):
        painter.setRenderHint(QPainter.Antialiasing)
        font = painter.font()
        font.setPixelSize(self.size)
        font.setBold(True)
        painter.setFont(font)
        painter.setPen(QPen(self.color, 1))
        painter.setBrush(QColor(8, 16, 29, 222))
        rect = self.boundingRect().adjusted(.5, .5, -.5, -.5)
        painter.drawRoundedRect(rect, 3, 3)
        painter.drawText(rect, Qt.AlignCenter, self.text)


def trail_items(scene, samples, project, step, color, width, z=2):
    """Dashes bridge a short gap only. No placeholder is added as an observation."""
    paths = [QPainterPath(), QPainterPath()]
    previous = None
    for sample in samples:
        xy = project(sample)
        if xy is None:
            continue
        if previous is not None:
            before, start = previous
            delta = sample.frame-before
            limit = REID_MAX_MISSED if sample.similarity is not None else MAX_MISSED
            if delta <= step*(limit+1):
                path = paths[int(delta > step)]
                path.moveTo(*start)
                path.lineTo(*xy)
        previous = sample.frame, xy
    items = []
    for dashed, path in enumerate(paths):
        if path.isEmpty():
            continue
        pen = QPen(color)
        pen.setWidthF(width)
        pen.setCosmetic(True)
        pen.setCapStyle(Qt.RoundCap)
        if dashed:
            pen.setDashPattern([2., 2.])
        item = scene.addPath(path, pen)
        item.setZValue(z)
        item.setAcceptedMouseButtons(Qt.NoButton)
        items.append(item)
    return items


def dot(scene, xy, point, radius=3, color=None):
    r = u(radius)
    item = scene.addEllipse(-r, -r, 2*r, 2*r, QPen(QColor("#0a1527"), 1),
                            QBrush(color or color_for(point.track_id)))
    item.setFlag(QGraphicsItem.ItemIgnoresTransformations)
    item.setPos(*xy)
    item.setZValue(5)
    item.setToolTip(point.description())
    item.setAcceptedMouseButtons(Qt.NoButton)
    return item


class _Signals(QObject):
    ready = pyqtSignal(int, object, str)
    progress = pyqtSignal(int, str)


class _Prepare(QRunnable):
    def __init__(self, generation, args, cancel, reid_config=None):
        super().__init__()
        self.generation = generation
        self.args = args
        self.cancel = cancel
        self.reid_config = reid_config
        self.signals = _Signals()

    def report(self, message):
        if not self.cancel.is_set():
            self.signals.progress.emit(self.generation, message)

    def run(self):
        result, error = None, ""
        try:
            if self.reid_config is None:
                result = build_tracks(*self.args, cancelled=self.cancel)
            else:
                result = build_tracks(*self.args, cancelled=self.cancel,
                                      reid_config=self.reid_config, progress=self.report)
        except Exception as exc:
            error = str(exc) or type(exc).__name__
        if not self.cancel.is_set():
            self.signals.ready.emit(self.generation, result, error)


class TrackLayer(QObject):
    def __init__(self, layer):
        super().__init__(layer.window)
        self.layer = layer
        self.window = layer.window
        self.toggle = button("跨帧跟踪", self.toggle_tracking, None,
                             "自动跨相机分组并连接连续帧的地面位置，再点一次恢复单帧分组", "autoProject")
        self.toggle.setCheckable(True)
        self.reid = button("ReID 外观", self.toggle_reid, None,
                           "行人重识别：跟踪时比较行人外观。再次点击取消并回到普通跟踪，编号会重算。", "autoProject")
        self.reid.setCheckable(True)
        self.generation = 0
        self.cancel = None
        self.result = None
        self.data = None
        self.key = None
        self.visible = []
        QApplication.instance().aboutToQuit.connect(self.reset)

    def reset(self):
        if self.cancel is not None:
            self.cancel.set()
        self.generation += 1
        self.cancel = self.key = self.data = self.result = None
        self.visible = []
        self.layer.details.setEnabled(True)

    def toggle_tracking(self):
        if self.toggle.isChecked():
            self.layer.match.setChecked(True)
        else:
            self.stop()
        self.layer.recompute()

    def toggle_reid(self):
        if self.reid.isChecked():
            self.toggle.setChecked(True)
            self.layer.match.setChecked(True)
        self.layer.recompute()

    def stop(self):
        self.reid.setChecked(False)
        self.toggle.setChecked(False)
        self.reset()

    def prepare(self, key):
        self.reset()
        w = self.window
        self.key = key
        self.data = w.mask_loader._data
        self.cancel = Event()
        # Snapshot each list. Switching sources can clear the loader while the job runs.
        cfg = w.ds.current_cfg
        mapping = tuple(w.ds.get_detection_canvas(i) for i in range(cfg["cameras"]))
        frames = [w.ds.get_frame_num(i) for i in range(w.ds.total_frames)]
        observations = {f: tuple(w.mask_loader.get_detections(f)) for f in frames}
        source, radius, use_reid = key
        args = (self.layer.projector, observations, mapping, cfg["frame_step"], source, radius)
        reid_config = None
        if use_reid:
            reid_config = deepcopy({k: v for k, v in cfg.items()
                                    if k not in ("annotation_dir", "evaluation_frames")})
        job = _Prepare(self.generation, args, self.cancel, reid_config)
        job.signals.ready.connect(self.ready, Qt.QueuedConnection)
        job.signals.progress.connect(self.progress, Qt.QueuedConnection)
        QThreadPool.globalInstance().start(job)

    @pyqtSlot(int, str)
    def progress(self, generation, message):
        if generation == self.generation and self.cancel is not None:
            self.window.statusBar().showMessage(message + "   ·   再点 ReID 可取消")

    @pyqtSlot(int, object, str)
    def ready(self, generation, result, error):
        if generation != self.generation:
            return
        self.cancel = None
        if result is None:
            reid = self.reid.isChecked()
            self.stop()
            self.layer.recompute()
            title = "ReID 跟踪失败" if reid else "跟踪计算失败"
            self.window.statusBar().showMessage(f"{title}，{error}")
            if reid:
                QMessageBox.warning(self.window, title, f"{error}\n\n点击“跨帧跟踪”可继续使用普通跟踪。")
            return
        self.result = result
        if self.toggle.isChecked() and self.layer.frame is not None:
            self.layer.recompute()

    def summary(self):
        if self.result is None:
            if self.reid.isChecked():
                return "ReID 计算中…"
            return "正在按时间顺序计算轨迹…"
        mode = "ReID" if self.result.reid else "普通跟踪"
        return f"{mode}   ·   当前视图 {len(self.visible)} 条轨迹   ·   最近 20 个采样时刻"

    def draw(self, frame, cameras):
        layer = self.layer
        w = self.window
        key = (w._detection_source_label, layer.radius.currentData(), self.reid.isChecked())
        if self.data is not w.mask_loader._data or self.key != key:
            self.prepare(key)
        result = self.result
        layer.details.setEnabled(result is not None)
        layer.details.setText("轨迹详情" if result is not None else "计算中…")
        if result is None:
            return
        samples = result.by_frame.get(frame, ())
        self.visible = [p for p in samples if any(m.camera in cameras for m in p.group.members)]
        grid = w.camera_grid
        scene = grid.top_canvas.scene()
        focus = len(cameras) == 1
        def to_map(p):
            return layer.projector.to_map(*p.position)
        for p in self.visible:
            color = color_for(p.track_id)
            history = result.trail(p, 20)
            layer.items.extend(trail_items(scene, history, to_map, result.step, color, 1.6))
            layer.items.append(dot(scene, to_map(p), p))
            for member in p.group.members:
                if member.camera not in cameras:
                    continue
                camera = grid.canvas(member.camera+1).scene()
                def to_image(sample, cam=member.camera):
                    return next((m.pixel for m in sample.group.members if m.camera == cam), None)
                layer.items.extend(trail_items(camera, history, to_image, result.step, color,
                                               2.4 if focus else 1.5))
                layer.items.append(dot(camera, member.pixel, p, 4 if focus else 3))
                start = history[0].position
                motion = (start[0]-p.position[0])**2 + (start[1]-p.position[1])**2
                grid.canvas(member.camera+1).track_labels.append((motion, p, member.pixel))

    def open_details(self):
        if self.result is None:
            return
        from app.track_dialog import TrackDialog
        self.layer.dialog = TrackDialog(self.window, self.result, self.layer.projector, self.layer.frame)
        self.layer.dialog.open()
