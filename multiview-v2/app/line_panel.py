"""Compact, mutually exclusive annotation and free-draw tools."""
from PyQt5.QtWidgets import QWidget, QGridLayout, QButtonGroup
from PyQt5.QtCore import pyqtSignal
from app.main_widgets import button, u


class LinePanel(QWidget):
    mode_changed = pyqtSignal(int)

    def __init__(self, parent=None):
        super().__init__(parent)
        modes = [
            ("中线", "center", "中线 · Mid Line"),
            ("极线", "epi", "极线 · Epipolar Line"),
            ("最小二乘", "least", "最小二乘 · Least Square"),
            ("手动脚点", "foot", "手动脚点 · Foot Point"),
            ("自动消失线", "auto", "自动消失线 · Vanish Line"),
            ("手动消失线", "manual", "手动消失线 · Vanish Line"),
            ("绘制框", "box", "拖动鼠标绘制矩形框"),
            ("绘制线", "line", "依次点击起点与终点绘制线段"),
        ]
        grid = QGridLayout(self)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setSpacing(u(6))
        self._btn_group = QButtonGroup(self)
        for pos, (name, symbol, tip) in enumerate(modes):
            mode = (0, 1, 2, 5, 3, 4, 6, 7)[pos]
            item = button(" " + name, None, symbol, tip, "mode", "#a9c9f1")
            item.setCheckable(True)
            self._btn_group.addButton(item, mode)
            grid.addWidget(item, pos//2, pos%2)
        grid.setColumnStretch(0, 1)
        grid.setColumnStretch(1, 1)
        self._btn_group.button(0).setChecked(True)
        self._btn_group.buttonClicked[int].connect(self.mode_changed)
