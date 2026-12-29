"""Qt drawing and per-frame camera previews for ground occupancy experiments."""
import numpy as np
from PyQt5.QtCore import Qt, QPointF, QRectF, pyqtSignal
from PyQt5.QtGui import QColor, QImage, QPainter, QPainterPath, QPen, QLinearGradient, QPolygonF
from PyQt5.QtWidgets import QWidget, QPushButton, QSizePolicy

from app.main_widgets import u


# One fixed colour scale across frames. Both datasets display the long axis horizontally.
PALETTE = ("#0a1424", "#173e77", "#137fba", "#29cdcb", "#baf585", "#ffbd52", "#ff655a")
RGB = np.array([QColor(s).getRgb()[:3] for s in PALETTE]).T
LUT = np.array([np.interp(np.linspace(0, 1, 256), np.linspace(0, 1, len(c)), c)
                for c in RGB], dtype=np.uint8).T


def text_box(painter, x, y, text):
    painter.drawText(QRectF(x-u(21), y-u(10), u(42), u(20)), Qt.AlignCenter, text)


def _track_color(key):
    return QColor.fromHsv((key*137+162) % 360, 137, 255)


def _place_tag(anchor, w, h, limit, taken):
    """Prefer nearby labels; expand the search in crowded areas. Never hide another ID."""
    x, y, pad = anchor.x(), anchor.y(), u(8)
    for i in range(6):
        dx = w/2 + pad + i*(w+u(3))/2
        dy = h/2 + pad + i*(h+u(3))
        for a, b in ((0, -dy), (0, dy), (dx, 0), (-dx, 0),
                     (-dx, -dy), (dx, -dy), (-dx, dy), (dx, dy)):
            left = max(limit.left(), min(x+a-w/2, limit.right()-w))
            top = max(limit.top(), min(y+b-h/2, limit.bottom()-h))
            rect = QRectF(left, top, w, h)
            if not any(r.intersects(rect) for r in taken):
                return rect
    # At small window sizes, find the closest free slot between packed clusters.
    slots = []
    for top in range(int(limit.top())+1, int(limit.bottom()-h), int(h)+u(3)):
        for left in range(int(limit.left())+1, int(limit.right()-w), int(w)+u(3)):
            rect = QRectF(left, top, w, h)
            if not any(r.intersects(rect) for r in taken):
                slots.append(rect)
    return min(slots, key=lambda r: (r.center()-anchor).manhattanLength(), default=None)


class GroundCanvas(QWidget):
    """Probability grid, detection layers and optional time-aware ground tracks."""
    picked = pyqtSignal(object)
    trackPicked = pyqtSignal(int)

    def __init__(self, dataset="Wildtrack"):
        super().__init__()
        # Grids are indexed [y, x] in both datasets. Only Wildtrack is transposed
        # for display. Origins and extents here are measured in metres.
        self.transpose = dataset == "Wildtrack"
        self.x0, self.y0 = (-3, -9) if self.transpose else (0, 0)
        self.span_w, self.span_h = (36, 12) if self.transpose else (25, 16)
        self.setMinimumSize(u(540), u(193))
        self.setMouseTracking(True)
        self.setCursor(Qt.CrossCursor)
        self.heat = QImage()
        self.selected = self.hover = None
        self.pred = self.truth = self.baseline = ()
        self.track_rects = {}
        self._pointer = None
        self._tracks = None

    def set_tracks(self, result, frame, selected, trails):
        self._tracks, self._frame = result, frame
        self._focus_id, self._trails = selected, trails
        self.track_rects.clear()
        self.update()

    def _tag_at(self, pos):
        pt = QPointF(pos)
        return next((k for k, rect in self.track_rects.items() if rect.contains(pt)), None)

    def _draw_tracks(self, p, point, b):
        self.track_rects.clear()
        result = self._tracks
        if result is None:
            return
        p.save()
        p.setClipRect(b)
        solo = self._focus_id is not None
        current = [s for s in result.by_frame.get(self._frame, ())
                   if not solo or s.track_id == self._focus_id]
        items = []
        if self._trails:
            paths = ([result.paths.get(self._focus_id, ())] if solo else
                     [result.trail(s, 10) for s in current])
            for path in paths:
                if not path:
                    continue
                if solo:
                    lines = (QPainterPath(), QPainterPath())
                for prev, sample in zip(path, path[1:]):
                    if sample.gap or sample.frame-prev.frame != result.step:
                        continue
                    a, z = point(*prev.position), point(*sample.position)
                    if solo:
                        line = lines[int(sample.frame > self._frame)]
                        line.moveTo(a)
                        line.lineTo(z)
                    else:
                        color = _track_color(sample.track_id)
                        age = (self._frame-sample.frame)//result.step
                        color.setAlpha(max(50, 238-22*age))
                        p.setPen(QPen(color, u(2), Qt.SolidLine, Qt.RoundCap))
                        p.drawLine(a, z)
                if solo:
                    p.setBrush(Qt.NoBrush)
                    p.setPen(QPen(QColor(4, 16, 33, 195), u(6), Qt.SolidLine, Qt.RoundCap))
                    for line in lines:
                        p.drawPath(line)
                    for line, color in zip(lines, ("#44f2ce", "#6995f6")):
                        p.setPen(QPen(QColor(color), u(3), Qt.SolidLine, Qt.RoundCap))
                        p.drawPath(line)
                    items.extend([(point(*path[0].position), "起", QColor("#65efb4"), None),
                                  (point(*path[-1].position), "终", QColor("#ff95bd"), None)])
        for sample in current:
            color = QColor("#ffdc6b") if solo else _track_color(sample.track_id)
            items.append((point(*sample.position), sample.label, color, sample.track_id))
        self._draw_tags(p, items, b, solo)
        p.restore()

    def _draw_tags(self, p, items, b, solo):
        font = p.font()
        font.setPixelSize(u(12 if solo else 11))
        font.setBold(True)
        p.setFont(font)
        # Reserve every centre before placing labels to avoid covering nearby people.
        margin = u(7)
        occupied = [QRectF(a.x()-margin, a.y()-margin, 2*margin, 2*margin)
                    for a, *_ in items]
        tags = []
        for a, text, color, key in items:
            width = p.fontMetrics().horizontalAdvance(text)+u(9)
            height = max(p.fontMetrics().height()+u(2), u(17))
            rect = _place_tag(a, width, height, b.adjusted(2, 2, -2, -2), occupied)
            if rect is None:
                continue
            occupied.append(rect.adjusted(-2, -2, 2, 2))
            if key is not None:
                self.track_rects[key] = rect
            tags.append((rect, text, color, key))
            p.setPen(QPen(color, u(1)))
            p.drawLine(a, rect.center())
        for a, _, color, key in items:
            r = u(5 if solo else 3)
            p.setPen(QPen(QColor("#081425"), u(1)))
            p.setBrush(color)
            p.drawEllipse(a, r, r)
            if solo and key is not None:
                p.setBrush(Qt.NoBrush)
                p.setPen(QPen(color, u(2)))
                p.drawEllipse(a, u(9), u(9))
        dark = QColor("#0d192c")
        for rect, text, color, key in tags:
            active = key is not None and self._pointer is not None and rect.contains(self._pointer)
            p.setPen(QPen(color, u(1)))
            p.setBrush(color if active else dark)
            p.drawRoundedRect(rect, u(4), u(4))
            p.setPen(dark if active else color)
            p.drawText(rect, Qt.AlignCenter, text)

    def set_probability(self, probability):
        self.probability = probability
        grid = probability.T if self.transpose else probability
        rgb = np.ascontiguousarray(LUT[np.rint(255 * grid).astype(np.uint8)])
        self.heat = QImage(rgb.data, rgb.shape[1], rgb.shape[0], rgb.strides[0], QImage.Format_RGB888).copy()
        self.update()

    def bounds(self):
        scale = min((self.width() - u(74))/self.span_w, (self.height() - u(43))/self.span_h)
        width, height = self.span_w*scale, self.span_h*scale
        return QRectF((self.width()-width)/2, (self.height()-height)/2-u(5), width, height)

    def cell(self, pos):
        b = self.bounds()
        if not b.contains(QPointF(pos)):
            return None
        h = int((pos.x()-b.left()) / b.width() * self.span_w*10)
        v = int((pos.y()-b.top()) / b.height() * self.span_h*10)
        if h >= self.span_w*10 or v >= self.span_h*10:
            return None
        return (h, v) if self.transpose else (v, h)

    def world(self, cell):
        row, col = cell
        return self.x0*100 + 5 + 10*col, self.y0*100 + 5 + 10*row

    def mouseMoveEvent(self, event):
        self._pointer = QPointF(event.pos())
        tag = self._tag_at(event.pos())
        self.setCursor(Qt.PointingHandCursor if tag is not None else Qt.CrossCursor)
        self.hover = self.cell(event.pos())
        self.update()

    def leaveEvent(self, event):
        self.hover = self._pointer = None
        self.setCursor(Qt.CrossCursor)
        self.update()

    def mousePressEvent(self, event):
        key = self._tag_at(event.pos())
        if key is not None and event.button() == Qt.LeftButton:
            self.trackPicked.emit(key)
            return
        selected = self.cell(event.pos()) if event.button() == Qt.LeftButton else None
        self.selected = None if selected == self.selected else selected
        self.picked.emit(self.world(self.selected) if self.selected else None)
        self.update()

    def paintEvent(self, event):
        if self.heat.isNull():
            return
        p = QPainter(self)
        p.setRenderHints(QPainter.Antialiasing | QPainter.SmoothPixmapTransform)
        font = p.font()
        font.setPixelSize(u(12))
        p.setFont(font)
        b = self.bounds()
        m = b.width()/self.span_w
        x_label, y_label = ("Y", "X") if self.transpose else ("X", "Y")
        horizontal, vertical = (self.y0, self.x0) if self.transpose else (self.x0, self.y0)
        tick_x, tick_y = (3, 3) if self.transpose else (5, 4)
        p.drawImage(b, self.heat)
        for i in range(self.span_w+1):
            x = b.left() + m*i
            p.setPen(QColor(123, 166, 211, 52 if i % tick_x == 0 else 18))
            p.drawLine(QPointF(x, b.top()), QPointF(x, b.bottom()))
            if i % tick_x == 0:
                p.setPen(QColor("#9bb0c9"))
                text_box(p, x, b.bottom()+u(13), str(i+horizontal))
        for i in range(self.span_h+1):
            y = b.top() + m*i
            p.setPen(QColor(123, 166, 211, 52 if i % tick_y == 0 else 18))
            p.drawLine(QPointF(b.left(), y), QPointF(b.right(), y))
            if i % tick_y == 0:
                p.setPen(QColor("#9bb0c9"))
                text_box(p, b.left()-u(16), y, str(i+vertical))
        text_box(p, b.right()+u(19), b.bottom()-u(4), f"{x_label} (m)")
        text_box(p, b.left()+u(2), b.top()-u(11), f"{y_label} (m)")

        def point(x, y):
            h, v = (y, x) if self.transpose else (x, y)
            return QPointF(b.left()+(h/100-horizontal)*m, b.top()+(v/100-vertical)*m)

        r = max(u(5), m*.23)
        p.setPen(QPen(QColor("#ffb2eb"), u(2)))
        for x, y in self.baseline:
            a = point(x, y)
            p.drawPolygon(QPolygonF([a+QPointF(dx*r, dy*r) for dx, dy in
                                     ((-1, 0), (0, -1), (1, 0), (0, 1))]))
        p.setPen(QPen(QColor("#57f2c5"), u(2)))
        for x, y in self.truth:
            p.drawEllipse(point(x, y), r, r)
        p.setPen(QPen(QColor("#101827"), u(1)))
        p.setBrush(QColor("#ffffff"))
        for x, y, _ in self.pred:
            p.drawEllipse(point(x, y), u(3), u(3))

        self._draw_tracks(p, point, b)
        if self.selected:
            p.setBrush(Qt.NoBrush)
            p.setPen(QPen(QColor("#ffdb62"), u(2)))
            p.drawEllipse(point(*self.world(self.selected)), u(11), u(11))
        if self.hover and self._tag_at(self._pointer) is None:
            x, y = self.world(self.hover)
            a = point(x, y)
            msg = f"X {x/100:.2f} m   Y {y/100:.2f} m    {self.probability[self.hover]:.1%}"
            w = p.fontMetrics().horizontalAdvance(msg) + u(20)
            tip = QRectF(min(a.x()+u(13), b.right()-w), max(b.top(), a.y()-u(36)), w, u(27))
            p.setPen(QColor("#506888"))
            p.setBrush(QColor("#192e49"))
            p.drawRoundedRect(tip, u(5), u(5))
            p.setPen(Qt.white)
            p.drawText(tip, Qt.AlignCenter, msg)


class Scale(QWidget):
    def __init__(self):
        super().__init__()
        self.setFixedSize(u(165), u(20))

    def paintEvent(self, event):
        p = QPainter(self)
        left, right = u(26), self.width()-u(42)
        grad = QLinearGradient(left, 0, right, 0)
        for i, color in enumerate(PALETTE):
            grad.setColorAt(i/(len(PALETTE)-1), QColor(color))
        p.fillRect(left, u(6), right-left, u(8), grad)
        p.setPen(QColor("#b9cbe2"))
        p.drawText(self.rect(), Qt.AlignLeft | Qt.AlignVCenter, "0%")
        p.drawText(self.rect(), Qt.AlignRight | Qt.AlignVCenter, "100%")


class CameraView(QPushButton):
    def __init__(self, camera):
        super().__init__()
        self.camera, self.pixel, self.image = camera, None, None
        self.setCursor(Qt.PointingHandCursor)
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Expanding)
        self.setAutoDefault(False)
        self.setAccessibleName(f"相机 C{camera+1}")

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHints(QPainter.Antialiasing | QPainter.SmoothPixmapTransform)
        w = min(self.width()-2, (self.height()-2)*16/9)
        b = QRectF((self.width()-w)/2, (self.height()-w*9/16)/2, w, w*9/16)
        if self.image is not None and not self.image.isNull():
            p.drawImage(b, self.image)
        else:
            p.fillRect(b, QColor("#0b1625"))
            p.setPen(QColor("#9bb0c9"))
            p.drawText(b, Qt.AlignCenter, "载入中" if self.image is None else "缺少原图")
        tag = b.adjusted(u(4), u(4), 0, 0)
        tag.setSize(QRectF(0, 0, u(28), u(19)).size())
        p.fillRect(tag, QColor(9, 17, 31, 210))
        p.setPen(Qt.white)
        p.drawText(tag, Qt.AlignCenter, f"C{self.camera+1}")
        if self.pixel is not None and self.pixel[0] >= 0:
            x, y = self.pixel
            center = b.topLeft() + QPointF(x*w/1920, y*w/1920)
            r = max(u(5), w*.012)
            for color, width in (("#081422", 4), ("#ffdb62", 2)):
                p.setPen(QPen(QColor(color), u(width)))
                p.drawEllipse(center, r, r)
        p.setPen(QColor("#68c7ff" if self.underMouse() or self.hasFocus() else "#405471"))
        p.drawRect(b)
