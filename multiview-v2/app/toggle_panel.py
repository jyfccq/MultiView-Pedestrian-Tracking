"""Horizontal quick selection for single-view or all-camera layouts."""
from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtWidgets import QWidget, QHBoxLayout
from app.main_widgets import button, u


class TogglePanel(QWidget):
    view_toggled = pyqtSignal(int)
    screenshot_requested = pyqtSignal()

    def __init__(self, camera_count=6, parent=None):
        super().__init__(parent)
        self.setObjectName("viewStrip")
        self._buttons = []
        self.row = QHBoxLayout(self)
        self.row.setContentsMargins(0, 0, 0, 0)
        self.row.setSpacing(u(3))
        self._all_btn = button("全部", self._on_all, "grid", "显示所有相机", "view")
        self._all_btn.setCheckable(True)
        self._all_btn.setProperty("allViews", True)
        self.row.addWidget(self._all_btn)
        self.update_count(camera_count)

    def update_count(self, new_count):
        for b in self._buttons:
            self.row.removeWidget(b)
            b.hide()
            b.deleteLater()
        self._buttons.clear()
        self.camera_count = new_count
        for i in range(new_count):
            b = button(f"C{i+1}", tip=f"单独查看相机 {i+1}（快捷键 {i+1}）", role="view")
            b.setCheckable(True)
            b.setMinimumWidth(u(34))
            b.clicked.connect(lambda checked, idx=i: self.select(idx))
            self.row.addWidget(b)
            self._buttons.append(b)
        self.mark(-1)

    def mark(self, idx):
        self._all_btn.setChecked(idx < 0)
        for i, b in enumerate(self._buttons):
            b.setChecked(idx < 0 or i == idx)
            b.setProperty("focusedCamera", i == idx)
            b.style().unpolish(b)
            b.style().polish(b)

    def select(self, idx):
        if -1 <= idx < self.camera_count:
            self.view_toggled.emit(idx)

    def _on_all(self):
        self.select(-1)
