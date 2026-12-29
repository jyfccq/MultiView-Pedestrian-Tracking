"""Playback, sequence position and original frame navigation."""
from PyQt5.QtWidgets import QWidget, QHBoxLayout, QSlider, QLineEdit
from PyQt5.QtGui import QIntValidator
from PyQt5.QtCore import Qt, pyqtSignal
from app.main_widgets import button, label, separator, u, glyph


class PlaybackBar(QWidget):
    prev_frame = pyqtSignal()
    next_frame = pyqtSignal()
    play_clicked = pyqtSignal()
    slider_changed = pyqtSignal(int)     # released
    slider_dragged = pyqtSignal(int)     # dragging
    jump_requested = pyqtSignal(int)
    prev_person = pyqtSignal()
    next_person = pyqtSignal()
    speed_changed = pyqtSignal(int)

    def __init__(self, total_frames: int = 0, parent=None):
        super().__init__(parent)
        self._total = total_frames
        self._speed_state = 0
        self._speed_labels = ["1x", "1.5x", "2x"]
        self._setup_ui()

    def _setup_ui(self):
        self.setObjectName("timeline")
        self.setAttribute(Qt.WA_StyledBackground)
        row = QHBoxLayout(self)
        row.setContentsMargins(u(13), u(10), u(13), u(10))
        row.setSpacing(u(8))
        row.addWidget(button("", self.prev_frame.emit, "back", "上一帧 (A)", "iconBtn"))
        self.play_btn = button("", self.play_clicked.emit, "play", "播放", "play", "#ffffff")
        self.play_btn.setFixedWidth(u(42))
        row.addWidget(self.play_btn)
        row.addWidget(button("", self.next_frame.emit, "forward", "下一帧 (D)", "iconBtn"))
        self.speed_btn = button(self._speed_labels[0], self._cycle_speed, tip="切换播放速度", role="speed")
        self.speed_btn.setFixedWidth(u(58))
        row.addWidget(self.speed_btn)
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setRange(1, max(self._total, 1))
        self.slider.setAccessibleName("播放进度")
        self.slider.sliderMoved.connect(self.slider_dragged.emit)
        self.slider.sliderReleased.connect(lambda: self.slider_changed.emit(self.slider.value()))
        row.addSpacing(u(7))
        row.addWidget(self.slider, 1)
        row.addSpacing(u(5))
        self.count_label = label("1 / 1", "position")
        self.count_label.setAlignment(Qt.AlignCenter)
        self.count_label.setMinimumWidth(u(92))
        self.count_label.setToolTip("当前画面在序列中的位置 / 总帧数")
        row.addWidget(self.count_label)
        row.addWidget(separator())
        row.addSpacing(u(4))
        row.addWidget(label("帧号", "muted"))
        self.jump_input = QLineEdit()
        self.jump_input.setFixedWidth(u(68))
        self.jump_input.setAlignment(Qt.AlignCenter)
        self.jump_input.setValidator(QIntValidator(0, 99999999, self.jump_input))
        self.jump_input.setToolTip("输入原始帧号，按回车跳转")
        self.jump_input.returnPressed.connect(self._on_jump)
        row.addWidget(self.jump_input)
        row.addWidget(button("跳转", self._on_jump))
        row.addWidget(separator())
        row.addWidget(button("上一检测帧", self.prev_person.emit, "prev", "跳到前一帧有检测框的画面", "minor"))
        row.addWidget(button("下一检测帧", self.next_person.emit, "next", "跳到后一帧有检测框的画面", "minor"))

    def set_frame_info(self, frame_num):
        self.jump_input.setPlaceholderText(str(frame_num))
        if not self.jump_input.hasFocus():
            self.jump_input.clear()

    def _on_jump(self):
        if self.jump_input.text():
            frame = int(self.jump_input.text())
            self.jump_input.clear()
            self.jump_input.clearFocus()
            self.jump_requested.emit(frame)

    def _cycle_speed(self):
        self._speed_state = (self._speed_state + 1) % 3
        self.speed_btn.setText(self._speed_labels[self._speed_state])
        self.speed_changed.emit(self._speed_state)

    def set_total(self, total: int):
        self._total = max(total, 1)
        self.slider.setMaximum(self._total)

    def set_current(self, idx: int):
        self.slider.blockSignals(True)
        self.slider.setValue(idx)
        self.slider.blockSignals(False)
        self.count_label.setText(f"{idx:,} / {self._total:,}")

    def set_playing(self, playing: bool):
        self.play_btn.setIcon(glyph("pause" if playing else "play", "#ffffff"))
        self.play_btn.setToolTip("暂停" if playing else "播放")
