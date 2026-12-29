"""Render the same zone, observations and relative heat for replay and export."""
import cv2
import numpy as np
from PyQt5.QtCore import QPointF, QRectF, Qt
from PyQt5.QtGui import QColor, QFont, QFontMetricsF, QImage, QLinearGradient, QPainter, QPen, QPolygonF

IN, OUT = "#43edbc", "#ffb465"
ZONE = "#5ae5ff"
HEAT = ["#263e98","#087ce0","#00d7df","#63efa8","#fff879","#ff962f","#ff392d"]
_stops = np.linspace(0,255,len(HEAT))
_rgb = np.array([QColor(c).getRgb()[:3] for c in HEAT])
_LUT = np.array([np.interp(np.arange(256),_stops,c) for c in _rgb.T[::-1]],np.uint8).T.copy()


def bgr(image):
    rgb = image.convertToFormat(QImage.Format_RGB32)
    buf = rgb.constBits()
    buf.setsize(rgb.byteCount())
    return cv2.cvtColor(np.frombuffer(buf,np.uint8).reshape(rgb.height(),rgb.width(),4),cv2.COLOR_BGRA2BGR)


def _heat(image, intensity):
    high = float(intensity.max())
    if high<=0:
        return image
    # Scale each view independently. A power curve keeps low-traffic paths visible.
    strength = np.power(intensity/high,.59)
    color = _LUT[np.minimum(255,np.rint(strength*255).astype(np.uint8))]
    alpha = np.minimum(.86,strength*2.25)[:,:,None]
    return (image*(1-alpha)*.76+color*alpha).astype(np.uint8)


def _pen(color, width):
    return QPen(QColor(color),width,Qt.SolidLine,Qt.RoundCap,Qt.RoundJoin)


def _font(size):
    f = QFont("Microsoft YaHei UI")
    f.setPixelSize(max(1,round(size)))
    f.setWeight(QFont.DemiBold)
    return f


def _panel(p, x,y,w,h, text, tone="#ffffff", size=14, bg="#e5101a2b"):
    font = _font(size)
    if text:
        metrics = QFontMetricsF(font)
        ratio = min((w-h*.45)/max(1,metrics.horizontalAdvance(text)),.88*h/metrics.height())
        if ratio<1:
            font = _font(int(font.pixelSize()*ratio))
    p.setFont(font)
    p.setPen(Qt.NoPen)
    p.setBrush(QColor(bg))
    rect = QRectF(x,y,w,h)
    p.drawRoundedRect(rect, .21*h,.21*h)
    p.setPen(QColor(tone))
    p.drawText(rect,Qt.AlignCenter,text)


def _legend(p,w,h,s):
    dx,dy = w-205*s,h-44*s
    _panel(p,dx,dy,193*s,32*s,"",size=12*s)
    grad = QLinearGradient(dx+36*s,dy,dx+157*s,dy)
    for i,color in enumerate(HEAT):
        grad.setColorAt(i/(len(HEAT)-1),QColor(color))
    p.setPen(Qt.NoPen)
    p.setBrush(grad)
    p.drawRoundedRect(QRectF(dx+36*s,dy+12*s,121*s,8*s),4*s,4*s)
    p.setPen(QColor("#edf5ff"))
    for x,label in [(5,"低"),(158,"高")]:
        p.drawText(QRectF(dx+x*s,dy,30*s,32*s),Qt.AlignCenter,label)


def paint_frame(image, report, frame, mode="tracks", hud=False):
    h,w = image.shape[:2]
    s = min(w/768,h/470)
    row = report.rows[report.data.index(frame)]
    if mode=="all":
        image = _heat(image, report.heat)
    elif mode=="current":
        image = _heat(image,report.current_heat(row))
    result = QImage(image.data,w,h,image.strides[0],QImage.Format_BGR888).convertToFormat(QImage.Format_RGB32)
    if mode=="plain":
        return result
    p = QPainter(result)
    try:
        p.setRenderHint(QPainter.Antialiasing)
        polygon = QPolygonF([QPointF(x,y) for x,y in report.vertices])
        p.setPen(_pen("#a001182e",4*s))
        p.setBrush(QColor("#115ae5ff") if mode=="tracks" else Qt.NoBrush)
        p.drawPolygon(polygon)
        p.setPen(_pen(ZONE,1.75*s))
        p.setBrush(Qt.NoBrush)
        p.drawPolygon(polygon)
        p.setBrush(QColor(ZONE))
        for pt in polygon:
            p.drawEllipse(pt,2.7*s,2.7*s)
        if mode=="tracks":
            events = report.recent_events(frame)
            markers = {e.track_id:e.direction for e in events}
            used = []
            for obj in report.data.points.get(row.frame,()):
                inside = obj.track_id in row.ids
                pos = QPointF(*obj.foot)
                color = IN if inside else "#dfedff"
                if obj.track_id in markers:
                    color = IN if markers[obj.track_id]=="in" else OUT
                if inside or obj.track_id in markers:
                    a,b,r,d = obj.box
                    p.setBrush(Qt.NoBrush)
                    p.setPen(_pen("#950c1521",4*s))
                    p.drawRoundedRect(QRectF(a,b,r-a,d-b),2*s,2*s)
                    p.setPen(_pen(color,2*s))
                    p.drawRoundedRect(QRectF(a,b,r-a,d-b),2*s,2*s)
                    tw = max(47,9*len(obj.label)+10)*s
                    th = 20*s
                    for ty in (b-th-1,b+1,d+5*s,d-th-1):
                        tx = max(0,min(w-tw,(a+r-tw)/2))
                        ty = max(0,min(h-th,ty))
                        rect = QRectF(tx,ty,tw,th)
                        if not any(rect.intersects(t) for t in used):
                            used.append(rect)
                            _panel(p,tx,ty,tw,th,obj.label,"#0c1b2c",13*s,color)
                            break
                p.setPen(_pen("#d2071529",1.7*s))
                p.setBrush(QColor(color))
                radius = (4.2 if inside else 3.5)*s
                p.drawEllipse(pos,radius,radius)
            for event in events:
                color = IN if event.direction=="in" else OUT
                msg = ("进入" if event.direction=="in" else "离开")+f"  T{event.track_id:03d}"
                x = event.x-106*s if event.x<w/2 else event.x+11*s
                tx,ty = max(0,min(w-94*s,x)), max(0,min(h-26*s,event.y-12*s))
                _panel(p,tx,ty,94*s,25*s,msg,color,13*s)
                p.setBrush(QColor("#ac061224"))
                p.setPen(_pen(color,2.5*s))
                p.drawEllipse(QPointF(event.x,event.y),7*s,7*s)
        else:
            _legend(p,w,h,s)
        if hud:
            if mode=="tracks":
                header = f"区域内  {row.count} 人     进入  {row.entries} 次     离开  {row.exits} 次     峰值  {row.peak} 人"
                _panel(p,12*s,12*s,465*s,36*s,header,"#f7fbff",16*s)
                _panel(p,w-136*s,12*s,124*s,36*s,f"{frame/report.data.fps:.2f} 秒",ZONE,16*s)
            elif mode=="all":
                _panel(p,12*s,12*s,310*s,36*s,"全片热力图     ·     各位置脚点出现频率",size=15*s)
            else:
                _panel(p,12*s,12*s,385*s,36*s,f"当前帧密度     ·     画面 {row.total} 人     ·     区域 {row.count} 人",size=15*s)
        return result
    finally:
        p.end()
