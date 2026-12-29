"""Small, shared controls for the multiview workspace."""
from functools import lru_cache
from pathlib import Path
import re

from PyQt5.QtCore import Qt, QSize
from PyQt5.QtGui import QPixmap, QIcon, QPainter
from PyQt5.QtSvg import QSvgRenderer
from PyQt5.QtWidgets import QApplication, QLabel, QFrame, QPushButton, QToolButton, QAction


@lru_cache(None)
def scale():
    area = QApplication.primaryScreen().availableGeometry()
    return max(1., min(1.5, area.width()/1660, area.height()/940))


def u(value):
    return max(1, round(value*scale()))


def stylesheet():
    css = (Path(__file__).resolve().parents[1]/"resources/styles/workspace.qss").read_text("utf-8")
    return re.sub(r"(\d+)px", lambda m: f"{u(int(m[1]))}px", css)


GLYPHS = {
    "brand": "M3 9V5Q3 3 5 3H9 M15 3H19Q21 3 21 5V9 M3 15V19Q3 21 5 21H9 M15 21H19Q21 21 21 19V15 M9 9a3 3 0 1 1 6 0a3 3 0 1 1-6 0 M7 18q1-4 5-4t5 4",
    "film": "M5 3H19Q21 3 21 5V19Q21 21 19 21H5Q3 21 3 19V5Q3 3 5 3Z M10 8L16 12L10 16Z",
    "camera": "M5 5H14Q16 5 16 7V17Q16 19 14 19H5Q3 19 3 17V7Q3 5 5 5Z M16 10L22 7V17L16 14",
    "chart": "M4 3V20H21 M8 15V11 M13 15V5 M18 15V8",
    "shot": "M4 7H7L9 4H15L17 7H20Q22 7 22 9V18Q22 20 20 20H4Q2 20 2 18V9Q2 7 4 7Z M8 13a4 4 0 1 1 8 0a4 4 0 1 1-8 0",
    "fit": "M3 9V4H8 M16 4H21V9 M21 15V20H16 M8 20H3V15 M8 9H16V15H8Z",
    "grid": "M4 4H10V10H4Z M14 4H20V10H14Z M4 14H10V20H4Z M14 14H20V20H14Z",
    "map": "M2 9L12 3L22 9L12 15Z M2 14L12 20L22 14",
    "pen": "M4 16L15 5Q17 3 19 5Q21 7 19 9L8 20L3 21Z M13 7L17 11",
    "target": "M4 12a8 8 0 1 0 16 0a8 8 0 1 0-16 0 M12 2V7 M12 17V22 M2 12H7 M17 12H22 M11 12h2",
    "list": "M8 6H21 M8 12H21 M8 18H21 M3 6H4 M3 12H4 M3 18H4",
    "save": "M4 3H16L21 8V21H3V3Z M8 3V9H16V3 M8 21V14H16V21",
    "folder": "M3 18V5H10L12 8H20V11 M3 19L6 11H22L19 19Z",
    "undo": "M9 5L3 11L9 17 M4 11H14Q20 11 20 18",
    "redo": "M15 5L21 11L15 17 M20 11H10Q4 11 4 18",
    "minus": "M5 12H19", "plus": "M5 12H19 M12 5V19",
    "back": "M6 5V19 M19 5L10 12L19 19Z", "forward": "M18 5V19 M5 5L14 12L5 19Z",
    "play": "M7 4L20 12L7 20Z", "pause": "M6 5H9V19H6Z M15 5H18V19H15Z",
    "prev": "M15 5L8 12L15 19", "next": "M9 5L16 12L9 19",
    "center": "M5 4H19V20H5Z M12 2V22", "epi": "M3 6L21 10 M3 18L21 14 M17 12H21",
    "least": "M3 19L21 5 M6 12H7 M14 15H15 M11 6H12",
    "auto": "M3 19L12 8L21 19 M5 8H19 M12 2V5 M12 12V16",
    "manual": "M3 19L12 7L21 19 M4 7H20 M12 4V10",
    "foot": "M6 9a6 6 0 1 1 12 0Q18 13 12 19Q6 13 6 9Z M12 9h.1 M5 21H19",
    "box": "M3 3H7V7H3Z M17 17H21V21H17Z M7 5H19V17 M5 7V19H17",
    "line": "M3 17H7V21H3Z M17 3H21V7H17Z M7 17L17 7",
    "eye": "M2 12Q12 -3 22 12Q12 27 2 12Z M9 12a3 3 0 1 0 6 0a3 3 0 1 0-6 0",
}


@lru_cache(None)
def glyph(name, color="#c6d8f1"):
    fill = color if name in ("play", "pause") else "none"
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
           f'<path d="{GLYPHS[name]}" stroke="{color}" fill="{fill}" stroke-width="1.8" '
           'stroke-linecap="round" stroke-linejoin="round"/></svg>')
    pix = QPixmap(72, 72)
    pix.fill(Qt.transparent)
    painter = QPainter(pix)
    QSvgRenderer(svg.encode()).render(painter)
    painter.end()
    return QIcon(pix)


def label(text, role=""):
    item = QLabel(text)
    item.setObjectName(role)
    return item


def separator():
    item = QFrame()
    item.setObjectName("divider")
    item.setFixedSize(1, u(21))
    return item


def button(text, method=None, symbol=None, tip="", role="", color="#c6d8f1"):
    item = QPushButton(text)
    item.setObjectName(role)
    item.setCursor(Qt.PointingHandCursor)
    if symbol:
        item.setIcon(glyph(symbol, color))
        item.setIconSize(QSize(u(17), u(17)))
    if tip:
        item.setToolTip(tip)
        item.setAccessibleName(tip)
    if method is not None:
        item.clicked.connect(lambda checked=False: method())
    return item


def action_button(window, layout, text, method, symbol, color, tip, shortcut=None):
    action = QAction(glyph(symbol, color), text, window)
    action.setToolTip(tip)
    action.triggered.connect(method)
    if shortcut:
        action.setShortcut(shortcut)
    btn = QToolButton()
    btn.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
    btn.setDefaultAction(action)
    btn.setIconSize(QSize(u(18), u(18)))
    btn.setCursor(Qt.PointingHandCursor)
    btn.setObjectName(symbol)
    layout.addWidget(btn)
    return action
