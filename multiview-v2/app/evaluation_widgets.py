"""Local presentation controls for the detection comparison dialog."""
from PyQt5.QtCore import Qt, pyqtSignal, QRectF, QPointF, QSize
from PyQt5.QtGui import QPainter, QPen, QPixmap, QIcon, QColor, QPolygonF
from PyQt5.QtWidgets import (QFrame, QHBoxLayout, QPushButton, QLabel,
                             QComboBox, QButtonGroup, QSizePolicy)

ACCENTS = ("#71B4FF", "#BAA3FF", "#50D8C3")
COLORS = ("#47E6B3", "#FF647B", "#FFCB47", "#E4EDF8")
STYLES = (Qt.SolidLine, Qt.SolidLine, Qt.DashLine, Qt.DotLine)


def icon(name, color="#DCE6F5"):
    """Small stroke icons, drawn at 3x to keep diagonal lines smooth."""
    pix = QPixmap(72, 72)
    pix.fill(Qt.transparent)
    p = QPainter(pix)
    p.setRenderHint(QPainter.Antialiasing)
    p.scale(3, 3)
    pen = QPen(QColor(color), 1.9, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin)
    p.setPen(pen)

    def line(*coords):
        p.drawPolyline(QPolygonF([QPointF(x, y) for x, y in coords]))

    if name == "detect":
        for x, y in ((3, 3), (3, 21), (21, 3), (21, 21)):
            line((x+(5 if x == 3 else -5), y), (x, y), (x, y+(5 if y == 3 else -5)))
        p.drawEllipse(QPointF(12, 9), 2.6, 2.6)
        p.drawArc(QRectF(7, 14, 10, 8), 0, 180*16)
    elif name == "export":
        line((12, 3), (12, 15))
        line((7.5, 10.5), (12, 15), (16.5, 10.5))
        line((4, 15), (4, 20), (20, 20), (20, 15))
    elif name == "back":
        line((10, 5), (3, 12), (10, 19))
        line((3, 12), (21, 12))
    elif name == "next":
        line((9, 5), (16, 12), (9, 19))
    elif name == "prev":
        line((15, 5), (8, 12), (15, 19))
    elif name == "info":
        p.drawEllipse(QPointF(12, 12), 9, 9)
        line((12, 11), (12, 16))
        p.drawPoint(QPointF(12, 7.5))
    elif name == "reset":
        p.drawArc(QRectF(4, 4, 16, 16), 145*16, -285*16)
        line((4, 3), (4, 9), (10, 9))
    elif name.startswith("layer"):
        k = int(name[-1])
        pen.setStyle(STYLES[k])
        pen.setWidthF(2.1)
        p.setPen(pen)
        p.drawRoundedRect(QRectF(3, 3, 18, 18), 4, 4)
        if k == 0:
            line((7.5, 12), (11, 15), (16.5, 9))
        if k == 1:
            line((9, 9), (15, 15))
            line((9, 15), (15, 9))
    p.end()
    return QIcon(pix)


def label(text, role=""):
    item = QLabel(text)
    if role:
        item.setObjectName(role)
    return item


def button(text, slot, glyph=None, role="", size=17, color="#DCE6F5"):
    b = QPushButton(text)
    b.setAutoDefault(False)
    if glyph:
        b.setIcon(icon(glyph, color))
        b.setIconSize(QSize(size, size))
    if role:
        b.setObjectName(role)
    if slot:
        b.clicked.connect(slot)
    return b


class Selector(QComboBox):
    def paintEvent(self, event):
        super().paintEvent(event)
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setPen(QPen(QColor("#B7C6DC"), 1.65, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
        x, y = self.width()-self.height()*.43, self.height()*.5
        a = self.height()*.12
        p.drawPolyline(QPolygonF([QPointF(x-a, y-a*.4), QPointF(x, y+a*.55),
                                  QPointF(x+a, y-a*.4)]))


class Segments(QFrame):
    """A keyboard-accessible exclusive button group with a single selection."""
    currentIndexChanged = pyqtSignal(int)

    def __init__(self, choices, name):
        super().__init__()
        self.setObjectName("segments")
        self.setAccessibleName(name)
        self.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        row = QHBoxLayout(self)
        row.setContentsMargins(3, 3, 3, 3)
        row.setSpacing(2)
        self.group = QButtonGroup(self)
        for i, choice in enumerate(choices):
            b = button(choice, None, role="segment")
            b.setCheckable(True)
            b.setAccessibleName(f"{name} {choice}")
            row.addWidget(b)
            self.group.addButton(b, i)
        self.group.button(0).setChecked(True)
        self.group.buttonToggled[int, bool].connect(self._changed)

    def _changed(self, index, checked):
        if checked:
            self.currentIndexChanged.emit(index)

    def currentIndex(self):
        return self.group.checkedId()

    def currentText(self):
        return self.group.checkedButton().text()

    def setCurrentIndex(self, index):
        self.group.button(index).setChecked(True)

    def setCurrentText(self, text):
        for b in self.group.buttons():
            if b.text() == text:
                b.setChecked(True)
                return


class Metric(QLabel):
    """An exact percentage paired with an inline bar, always scaled to 100%."""
    def __init__(self, accent):
        super().__init__("—")
        self.setObjectName("metric")
        self.accent = QColor(accent)
        self.value = None
        self.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)

    def set_value(self, value):
        self.value = value
        self.setText("—" if value is None else f"{value:.2%}")
        self.update()

    def paintEvent(self, event):
        super().paintEvent(event)
        if self.value is None:
            return
        font = self.fontMetrics()
        length = self.width() - font.horizontalAdvance("100.00%") - 8
        if length < 20:
            return
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setPen(Qt.NoPen)
        thickness = max(4, round(font.height() * .25))
        y = (self.height()-thickness)/2
        for portion, color in [(1, QColor("#334159")), (self.value, self.accent)]:
            p.setBrush(color)
            p.drawRoundedRect(QRectF(0, y, length*portion, thickness), thickness/2, thickness/2)
