"""On-demand, in-memory previews of observations in the ReID trajectory player."""
from math import ceil, floor, isfinite
from pathlib import Path

from PyQt5.QtCore import QRect, Qt, QTimer
from PyQt5.QtGui import QImageReader, QPixmap
from PyQt5.QtWidgets import QHBoxLayout, QVBoxLayout, QWidget

from app.main_widgets import label, u


def _views(sample):
    """Rank visible, upright boxes for illustration only, never for scoring."""
    views = {}
    if sample is None:
        return views
    for member in sample.group.members:
        box = member.pixel_box
        if box is None or not all(map(isfinite, box)):
            continue
        x1, y1, x2, y2 = box
        w, h = x2-x1, y2-y1
        if w < 2 or h < 2:
            continue
        score = .7 if member.score is None else member.score
        quality = min(h, 320) * (.5 + .5*score) * min(1., 4*w/h, .65*h/w)
        if x1 <= 1 or y1 <= 1 or x2 >= 1919 or y2 >= 1079:
            quality *= .5
        views[member.camera] = (quality, tuple(box))
    return views


def _pair(previous, current):
    old, new = _views(previous), _views(current)
    common = old.keys() & new.keys()
    if common:
        camera = max(sorted(common), key=lambda c: min(old[c][0], new[c][0]))
        return (camera, old[camera][1]), (camera, new[camera][1])

    def best(views):
        if views:
            camera = max(views, key=lambda c: views[c][0])
            return camera, views[camera][1]
    return best(old), best(new)


class AppearancePanel(QWidget):
    """Show two representative crops and the score used before updating history."""
    def __init__(self, cfg):
        super().__init__()
        self.folder = Path(cfg["image_dir"])
        self.digits = cfg.get("frame_digits", 8)
        self.ext = cfg.get("image_ext", ".png")
        self.key = None
        self.thumbs = {}
        self.pending = QTimer(self)
        self.pending.setSingleShot(True)
        self.pending.timeout.connect(self._render)
        row = QHBoxLayout(self)
        row.setContentsMargins(0, u(3), 0, u(3))
        row.setSpacing(u(10))
        self.photos, self.captions = [], []
        for title in ("上次观测", "当前观测"):
            col = QVBoxLayout()
            col.setSpacing(u(3))
            image = label("", "reidPhoto")
            image.setFixedSize(u(100), u(85))
            image.setAlignment(Qt.AlignCenter)
            image.setAccessibleName(title)
            caption = label("", "reidCaption")
            caption.setAlignment(Qt.AlignCenter)
            col.addWidget(image)
            col.addWidget(caption)
            self.photos.append(image)
            self.captions.append(caption)
            row.addLayout(col)
        info = QVBoxLayout()
        info.setSpacing(u(2))
        info.addWidget(label("当前与历史外观相似度"))
        score = QHBoxLayout()
        score.setSpacing(u(8))
        self.score = label("—", "value")
        score.addWidget(self.score)
        score.addWidget(label("余弦值 · 非概率", "muted"))
        score.addStretch()
        info.addLayout(score)
        self.note = label("", "muted")
        self.note.setWordWrap(True)
        info.addWidget(self.note)
        row.addLayout(info, 1)

    def show_frame(self, frame, selected, path, current, dragging=False):
        key = (selected, frame)
        if key == self.key:
            return
        self.key = key
        self.pending.stop()
        previous = next((p for p in reversed(path) if p.frame < frame), None)
        similarity = current.similarity if current is not None else None
        self.score.setText(f"{similarity:.3f}" if similarity is not None else "—")
        if current is None:
            message = "当前帧没有该编号的观测。"
        elif previous is None:
            message = "首次观测，暂无历史外观可比较。"
        elif similarity is None:
            message = "缺少有效外观特征，无法计算相似度。"
        else:
            message = "小图展示一个视角，评分综合本次各视角和历史外观。"
        self.note.setText(message)
        self.requests = []
        for i, (sample, view) in enumerate(zip((previous, current), _pair(previous, current))):
            title = ("上次", "当前")[i]
            if sample is None:
                self.photos[i].setText("无历史" if i == 0 else "无观测")
                self.captions[i].setText(title if i == 0 else f"{title} {frame} 帧")
                continue
            if view is None:
                self.photos[i].setText("无可用框")
                self.captions[i].setText(f"{title} {sample.frame} 帧")
                continue
            camera, box = view
            self.captions[i].setText(f"{title} {sample.frame} 帧 C{camera+1}")
            self.photos[i].setText("读取中…")
            self.requests.append((self.photos[i], (sample.frame, camera, box)))
        if dragging:
            self.pending.start(70)
        else:
            self._render()

    def _render(self):
        # Playback usually reuses the current frame as the next previous frame.
        # Retain only this visible pair, never the source frames or a gallery.
        visible = {}
        for widget, key in self.requests:
            pix = self.thumbs.get(key)
            if pix is None:
                frame, camera, box = key
                name = str(frame).zfill(self.digits) + self.ext
                reader = QImageReader(str(self.folder / f"C{camera+1}" / name))
                x1, y1, x2, y2 = box
                rect = QRect(floor(x1), floor(y1), ceil(x2)-floor(x1), ceil(y2)-floor(y1))
                size = reader.size()
                rect = rect.intersected(QRect(0, 0, size.width(), size.height()))
                if rect.isEmpty():
                    widget.setText("无可用图像")
                    continue
                reader.setClipRect(rect)
                image = reader.read()
                if image.isNull():
                    widget.setText("图像读取失败")
                    continue
                pix = QPixmap.fromImage(image.scaled(widget.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))
            visible[key] = pix
            widget.setPixmap(pix)
        self.thumbs = visible
