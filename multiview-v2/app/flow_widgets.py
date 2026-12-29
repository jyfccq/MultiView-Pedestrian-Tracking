"""Image-aligned zone editing and clickable occupancy timeline."""
from PyQt5.QtCore import Qt, QRectF, QPointF, pyqtSignal
from PyQt5.QtGui import QColor, QImage, QPainter, QPen, QPolygonF, QPainterPath, QLinearGradient
from PyQt5.QtWidgets import QWidget,QSizePolicy
from .main_widgets import u
from .flow_visual import ZONE, IN, _font


class Canvas(QWidget):
    changed = pyqtSignal()
    submit = pyqtSignal()

    def __init__(self):
        super().__init__()
        self.setSizePolicy(QSizePolicy.Expanding,QSizePolicy.Expanding)
        self.setMinimumSize(u(320),u(190))
        self.image = QImage()
        self.vertices = None
        self.cursor_pos = None
        self.setMouseTracking(True)

    def bounds(self):
        if self.image.isNull():
            return QRectF()
        size = self.image.size().scaled(self.size(), Qt.KeepAspectRatio)
        return QRectF((self.width()-size.width())/2,(self.height()-size.height())/2,
                      size.width(),size.height())

    def edit(self,on):
        self.vertices = [] if on else None
        self.cursor_pos = None
        self.setCursor(Qt.CrossCursor if on else Qt.ArrowCursor)
        self.update()

    def point(self,xy):
        r = self.bounds()
        return QPointF(r.left()+xy[0]*(r.width()-1),r.top()+xy[1]*(r.height()-1))

    def undo(self):
        if self.vertices:
            self.vertices.pop()
            self.update()
            self.changed.emit()

    def mousePressEvent(self,event):
        r = self.bounds()
        if self.vertices is None or r.isEmpty():
            return
        if event.button()==Qt.RightButton:
            self.undo()
        elif event.button()==Qt.LeftButton and r.contains(QPointF(event.pos())):
            if len(self.vertices)>=3 and (self.point(self.vertices[0])-QPointF(event.pos())).manhattanLength()<u(10):
                self.submit.emit()
                return
            if len(self.vertices)<32:
                x = min(1.,(event.x()-r.x())/(r.width()-1))
                y = min(1.,(event.y()-r.y())/(r.height()-1))
                self.vertices.append((x,y))
                self.changed.emit()
                self.update()

    def mouseMoveEvent(self,event):
        if self.vertices is not None:
            self.cursor_pos = QPointF(event.pos())
            self.update()

    def leaveEvent(self,event):
        self.cursor_pos = None
        self.update()

    def paintEvent(self,event):
        p = QPainter(self)
        p.fillRect(self.rect(),QColor("#080f19"))
        r = self.bounds()
        if r.isEmpty():
            p.setPen(QColor("#a7c0db"))
            p.drawText(self.rect(),Qt.AlignCenter,"正在读取轨迹…")
            return
        p.setRenderHints(QPainter.Antialiasing|QPainter.SmoothPixmapTransform)
        p.drawImage(r,self.image)
        if self.vertices:
            p.setClipRect(r)
            poly = QPolygonF([self.point(v) for v in self.vertices])
            p.setPen(QPen(QColor(ZONE),u(2)))
            p.setBrush(QColor("#2855e2ff"))
            if len(poly)>2:
                p.drawPolygon(poly)
            else:
                p.drawPolyline(poly)
            if self.cursor_pos and r.contains(self.cursor_pos):
                p.setPen(QPen(QColor("white"),u(2),Qt.DashLine))
                p.drawLine(poly[-1],self.cursor_pos)
            for i,v in enumerate(poly):
                p.setPen(QPen(QColor("#081422"),u(2)))
                p.setBrush(QColor(IN if i==0 else ZONE))
                p.drawEllipse(v,u(6),u(6))


class Trend(QWidget):
    seek = pyqtSignal(int)

    def __init__(self):
        super().__init__()
        self.report = None
        self.frame = 0
        self.setFixedHeight(u(81))
        self.setCursor(Qt.PointingHandCursor)
        self.setToolTip("单击人数曲线跳转到对应时刻")

    def mousePressEvent(self,event):
        if self.report and event.button()==Qt.LeftButton:
            x = max(0,min(1,(event.x()-u(39))/max(1,self.width()-u(56))))
            self.seek.emit(round(x*(self.report.data.length-1)))

    def paintEvent(self,event):
        if not self.report:
            return
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w,h = self.width(),self.height()
        p.setBrush(QColor("#121f32"))
        p.setPen(Qt.NoPen)
        p.drawRoundedRect(QRectF(0,0,w,h),u(8),u(8))
        left,top,bottom = u(39),u(27),h-u(10)
        width = w-u(56)
        n = self.report.data.length
        peak = max(1,self.report.peak.count)
        def xof(frame):
            return left+width*frame/max(1,n-1)
        def yof(count):
            return bottom-(bottom-top)*count/peak
        p.setPen(QColor("#bcd1ea"))
        p.setFont(_font(u(12)))
        p.drawText(u(12),u(17),"区域人数变化")
        p.setPen(QColor("#9bb1cd"))
        desc = f"每次检测平均 {self.report.mean:.2f} 人    ·    点击曲线跳转"
        p.drawText(QRectF(0,0,w-u(14),u(23)),Qt.AlignRight|Qt.AlignVCenter,desc)
        for y,value in [(bottom,0),(top,peak)]:
            p.setPen(QColor("#41536a"))
            p.drawLine(QPointF(left,y),QPointF(w-u(17),y))
            p.setPen(QColor("#9fb7d7"))
            p.drawText(QRectF(0,y-8,left-8,16),Qt.AlignRight|Qt.AlignVCenter,str(value))
        if getattr(self,"_key",None)!=(self.report,w,h):
            # Maximum per display column retains short-lived peaks on long recordings.
            bins = {}
            for row in self.report.rows:
                x = round(xof(row.frame))
                bins[x] = max(bins.get(x,0),row.count)
            path = QPainterPath()
            path.moveTo(left,bottom)
            last = 0
            for x,count in bins.items():
                path.lineTo(x,yof(last))
                path.lineTo(x,yof(count))
                last = count
            path.lineTo(left+width,yof(last))
            self._key,self._path = (self.report,w,h),path
        line = QPainterPath(self._path)
        line.lineTo(left+width,bottom)
        line.closeSubpath()
        grad = QLinearGradient(0,top,0,bottom)
        grad.setColorAt(0,QColor("#885bdeef"))
        grad.setColorAt(1,QColor("#0d5bdeef"))
        p.fillPath(line,grad)
        p.setPen(QPen(QColor(ZONE),1.5))
        p.setBrush(Qt.NoBrush)
        p.drawPath(self._path)
        x = xof(self.frame)
        y = yof(self.report.rows[self.report.data.index(self.frame)].count)
        p.setPen(QPen(QColor("white"),1.6))
        p.drawLine(QPointF(x,top-3),QPointF(x,bottom+4))
        p.setBrush(QColor("#257ee0"))
        p.drawEllipse(QPointF(x,y),4,4)
