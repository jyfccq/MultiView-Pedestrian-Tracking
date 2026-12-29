"""Search and replay a single pedestrian in an imported local video."""
from bisect import bisect_left, bisect_right
import csv
import json
from math import ceil, floor, isfinite
from pathlib import Path
import re

import cv2
from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtWidgets import (QDialog, QFileDialog, QFrame, QHBoxLayout, QLineEdit,
                             QPushButton, QSizePolicy, QSlider, QVBoxLayout)

from app.location_dialog import CSS, fill, table
from app.main_widgets import button, label, u
from app.single_tracking import export_tracks, load_tracks, render_track
from app.track_dialog import EXTRA


class SingleTrackDialog(QDialog):
    def __init__(self, parent, source, folder):
        super().__init__(parent)
        self.source, self.folder = Path(source), Path(folder)
        meta = json.loads((self.folder / "summary.json").read_text(encoding="utf-8-sig"))
        self.meta = meta
        self.review_report = None
        self.fps = float(meta["fps"])
        self.reid = bool(meta.get("reid"))
        self.shape = int(meta["height"]), int(meta["width"])
        self.samples = None
        length = int(meta["frames"])
        if meta.get("source_type") == "camera":
            length = int(meta["video_frames"])
            with (self.folder/"frames.csv").open(encoding="utf-8-sig", newline="") as stream:
                self.samples = [int(row["video_frame"]) for row in csv.DictReader(stream)]
            if (len(self.samples) != int(meta["frames"]) or not self.samples or self.samples[0] != 0
                    or self.samples[-1] != length-1
                    or any(a>=b for a,b in zip(self.samples,self.samples[1:]))):
                raise ValueError("摄像头录像时间表不完整，请检查 frames.csv。")
        self.paths = load_tracks(self.folder)
        if not self.paths:
            raise ValueError("本次结果中没有可回放的行人轨迹。")
        if not isfinite(self.fps) or self.fps <= 0 or min(self.shape) <= 0:
            raise ValueError("结果中缺少有效的视频尺寸或帧率。")
        if self.samples and any(p.detection_frame is None or p.detection_frame >= len(self.samples)
                                or self.samples[p.detection_frame] != p.frame
                                for path in self.paths.values() for p in path):
            raise ValueError("轨迹与摄像头录像的时间表不匹配。")
        if any(not path or path[0].frame < 0 or path[-1].frame >= length
               for path in self.paths.values()):
            raise ValueError("轨迹帧号超出检测范围，请选择完整的跟踪结果目录。")
        self.keys = sorted(self.paths, key=lambda k: (-len(self.paths[k]), k))
        self.rows = {key: i for i, key in enumerate(self.keys)}
        self.selected = self.frame = None
        self.thumbs = {}
        self.next_frame = 0
        self.timer = QTimer(self)
        self.timer.setTimerType(Qt.PreciseTimer)
        self.timer.setInterval(max(1, round(1000/self.fps)))
        self.timer.timeout.connect(self.advance)
        self.setObjectName("locations")
        self.setWindowTitle(f"单人轨迹  ·  {self.source.name}")
        self.setWindowModality(Qt.WindowModal)
        self.setWindowFlag(Qt.WindowMaximizeButtonHint, True)
        self.setWindowFlag(Qt.WindowContextHelpButtonHint, False)
        self.setStyleSheet(re.sub(r"(\d+)px", lambda m: f"{u(int(m[1]))}px", CSS + EXTRA))
        area = self.screen().availableGeometry()
        self.resize(min(u(1240), area.width()-36), min(u(790), area.height()-58))
        self._build()

        # Keep one decoder for the lifetime of the dialog. The overlay must
        # use the original frames, never the already-annotated export.
        if str(self.source).startswith(("\\\\", "//")) or not self.source.is_file():
            raise ValueError("请先选择与跟踪结果对应的本地原视频。")
        self.cap = cv2.VideoCapture(str(self.source))
        self.finished.connect(self._release)
        try:
            if not self.cap.isOpened():
                raise ValueError("无法打开原视频。请检查视频文件及编码格式。")
            reported = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
            fps = self.cap.get(cv2.CAP_PROP_FPS)
            if (reported > 0 and reported <= max(p[-1].frame for p in self.paths.values())
                    or (fps > 0 and abs(fps-self.fps) > .1)):
                raise ValueError("视频帧数或帧率与轨迹不符，请重新选择原片。")
            self._select(self.keys[0])
        except Exception:
            self._release()
            raise

    def _build(self):
        from app.video_dialog import Preview

        root = QVBoxLayout(self)
        root.setContentsMargins(u(18), u(14), u(18), u(14))
        root.setSpacing(u(11))
        head = QHBoxLayout()
        head.addWidget(label("单人轨迹", "title"))
        name = label("摄像头录像" if self.samples else self.source.name, "muted")
        name.setTextFormat(Qt.PlainText)
        name.setToolTip(self.source.name)
        name.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        head.addSpacing(u(8))
        head.addWidget(name, 1)
        self.flow_btn = button("人流统计", self.open_flow, role="export")
        self.flow_btn.setToolTip("划定区域、统计进出次数、查看整段人流热力图。")
        head.addWidget(self.flow_btn)
        self.review_btn = button("ReID 对比", self.open_review, role="export")
        self.review_btn.setToolTip("复用这次检测框，对比开关 ReID 后的编号和轨迹，查看疑似断轨片段。")
        head.addWidget(self.review_btn)
        self.one = button("导出这条轨迹", self.save, role="export")
        head.addWidget(self.one)
        head.addWidget(button("返回视频检测", self.reject))
        root.addLayout(head)

        search = QHBoxLayout()
        search.setSpacing(u(10))
        search.addWidget(label("编号搜索"))
        self.search_edit = QLineEdit()
        self.search_edit.setObjectName("trackSearch")
        self.search_edit.setAccessibleName("搜索跟踪编号")
        self.search_edit.setFixedWidth(u(224))
        self.search_edit.setClearButtonEnabled(True)
        self.search_edit.setPlaceholderText("输入编号，如 12 或 T012")
        self.search_edit.returnPressed.connect(self.find_track)
        self.search_edit.textEdited.connect(lambda: self._status("按回车查看这条轨迹的全部观测。"))
        search.addWidget(self.search_edit)
        self.search_button = button("查看完整轨迹", self.find_track, role="export")
        search.addWidget(self.search_button)
        self.search_status = label("", "muted")
        self.search_status.setTextFormat(Qt.PlainText)
        self.search_status.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        search.addWidget(self.search_status, 1)
        root.addLayout(search)

        center = QHBoxLayout()
        center.setSpacing(u(14))
        root.addLayout(center, 1)
        left = QVBoxLayout()
        center.addLayout(left, 7)
        self.preview = Preview()
        left.addWidget(self.preview, 1)
        self.info = label("", "muted")
        self.info.setWordWrap(True)
        left.addWidget(self.info)
        side = QVBoxLayout()
        side.setSpacing(u(8))
        center.addLayout(side, 4)
        mode = "ReID 外观辅助" if self.reid else "普通跟踪"
        side.addWidget(label(f"{mode}   ·   {len(self.keys)} 条轨迹，按观测数排列"))
        self.table = table(["编号", "起始帧", "结束帧", "观测数"])
        self.table.setMinimumWidth(u(345))
        self.table.setRowCount(len(self.keys))
        for i, key in enumerate(self.keys):
            path = self.paths[key]
            fill(self.table, i, [path[0].label, path[0].frame, path[-1].frame, len(path)])
        self.table.currentCellChanged.connect(self._choose)
        side.addWidget(self.table, 1)
        card = QFrame()
        card.setObjectName("card")
        panel = QVBoxLayout(card)
        panel.setContentsMargins(u(12), u(10), u(12), u(10))
        self.detail = label("")
        panel.addWidget(self.detail)
        self.photos, self.captions = [], []
        self.score = label("—", "value")
        if self.reid:
            row = QHBoxLayout()
            for title in ("上次", "当前"):
                col = QVBoxLayout()
                photo = label("", "reidPhoto")
                photo.setAlignment(Qt.AlignCenter)
                photo.setFixedSize(u(76), u(88))
                caption = label(title, "reidCaption")
                caption.setAlignment(Qt.AlignCenter)
                col.addWidget(photo)
                col.addWidget(caption)
                row.addLayout(col)
                self.photos.append(photo)
                self.captions.append(caption)
            text = QVBoxLayout()
            text.addWidget(label("当前与历史外观", "muted"))
            text.addWidget(self.score)
            text.addWidget(label("余弦相似度 · 非概率", "muted"))
            row.addLayout(text, 1)
            panel.addLayout(row)
        controls = QHBoxLayout()
        self.start = button("轨迹起点", lambda: self.seek(self.frames[0]))
        self.end = button("完整轨迹", lambda: self.seek(self.frames[-1]))
        controls.addWidget(self.start)
        controls.addWidget(self.end)
        panel.addLayout(controls)
        side.addWidget(card)

        nav = QHBoxLayout()
        self.play = button("播放", self.toggle_play, role="export")
        self.prev = button("上一帧", lambda: self.seek(self.frame-1))
        self.next = button("下一帧", lambda: self.seek(self.frame+1))
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setAccessibleName("所选行人的回放进度")
        self.slider.setTracking(False)
        self.slider.sliderPressed.connect(self.pause)
        self.slider.sliderMoved.connect(self._timestamp)
        self.slider.sliderReleased.connect(lambda: self._timestamp(self.frame))
        self.slider.valueChanged.connect(self.seek)
        self.time = label("")
        self.time.setMinimumWidth(u(165))
        self.time.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        for item in (self.play, self.prev, self.slider, self.next, self.time):
            nav.addWidget(item, 1 if item is self.slider else 0)
        root.addLayout(nav)
        for b in self.findChildren(QPushButton):
            b.setAutoDefault(False)
        self.search_edit.setFocus()

    def _status(self, message, color="#a9bbd2"):
        self.search_status.setText(message)
        self.search_status.setToolTip(message)
        self.search_status.setStyleSheet(f"color:{color};")

    def find_track(self):
        match = re.fullmatch(r"[TtＴｔ]?\s*(\d{1,12})", self.search_edit.text().strip())
        key = int(match[1]) if match else None
        if key not in self.paths:
            self._status(f"本次视频中未找到 T{key:03d}，可查看右侧列表。" if match
                         else "请输入行人编号，例如 12 或 T012。", "#ffc687")
            self.search_edit.setFocus()
            self.search_edit.selectAll()
            return
        self._select(key)
        self.search_edit.setText(self.paths[key][0].label)
        self.search_edit.selectAll()

    def _choose(self, row, *_):
        if 0 <= row < len(self.keys):
            self.search_edit.clear()
            self._select(self.keys[row])

    def _select(self, key):
        self.pause()
        self.selected = key
        self.path = self.paths[key]
        self.frames = [p.frame for p in self.path]
        first, last = self.frames[0], self.frames[-1]
        self.thumbs.clear()
        self.table.blockSignals(True)
        self.table.selectRow(self.rows[key])
        self.table.scrollToItem(self.table.item(self.rows[key], 0))
        self.table.blockSignals(False)
        self.slider.blockSignals(True)
        self.slider.setRange(first, last)
        self.slider.blockSignals(False)
        self.play.setEnabled(last > first)
        self._status(f"{self.path[0].label}   ·   第 {first} – {last} 帧   ·   "
                     f"{(last-first)/self.fps:.1f} 秒   ·   {len(self.path)} 次观测", "#78e9cf")
        self.seek(last)

    def _read(self, frame):
        # During playback read sequentially. Random seeks go straight to the
        # requested frame rather than replaying the clip from the beginning.
        if frame != self.next_frame and not self.cap.set(cv2.CAP_PROP_POS_FRAMES, frame):
            raise ValueError(f"无法跳转到第 {frame} 帧。")
        ok, image = self.cap.read()
        if ok and self.samples and image.shape[:2] == tuple(n+n%2 for n in self.shape):
            image = image[:self.shape[0], :self.shape[1]]
        if not ok or image.shape[:2] != self.shape:
            self.next_frame = -1
            raise ValueError("原片无法解码或尺寸与检测结果不符。")
        self.next_frame = frame+1
        return image

    def _photo(self, point, image):
        x, y, r, b = point.box
        crop = image[max(0, floor(y)):min(self.shape[0], ceil(b)),
                     max(0, floor(x)):min(self.shape[1], ceil(r))]
        if not crop.size:
            return QPixmap()
        # Copy the small crop only. A sliced numpy view may have non-contiguous rows.
        crop = crop.copy()
        h, w = crop.shape[:2]
        qimage = QImage(crop.data, w, h, crop.strides[0], QImage.Format_BGR888)
        return QPixmap.fromImage(qimage.scaled(self.photos[0].size(), Qt.KeepAspectRatio,
                                              Qt.SmoothTransformation))

    def _show(self, frame):
        # A 25 fps recording holds each sampled image until the next inference.
        # Keep its overlays on held slots without adding observations to the CSV.
        slot = self.samples[bisect_right(self.samples, frame)-1] if self.samples else frame
        index = bisect_left(self.frames, slot)
        prev = self.path[index-1] if index else None
        curr = self.path[index] if self.frames[index] == slot else None
        thumbs = {}
        if self.reid and prev:
            pix = self.thumbs.get(prev.frame)
            thumbs[prev.frame] = pix if pix is not None else self._photo(prev, self._read(prev.frame))
        image = self._read(frame)
        if self.reid:
            if curr:
                thumbs[slot] = self._photo(curr, image)
            self.thumbs = thumbs
            for i, (title, point) in enumerate((("上次", prev), ("当前", curr))):
                if point:
                    self.photos[i].setPixmap(thumbs[point.frame])
                    self.captions[i].setText(f"{title} {point.frame}")
                else:
                    self.photos[i].setText("无历史" if i == 0 else "无观测")
                    self.captions[i].setText(title)
            score = curr.similarity if curr else None
            self.score.setText("—" if score is None else f"{score:.3f}")
        render_track(image, self.path, slot)
        self.preview.show_frame(image)
        return curr

    def _timestamp(self, frame):
        self.time.setText(f"第 {frame} 帧   ·   {frame/self.fps:.2f} s")

    def _sync_controls(self, frame):
        self.frame = frame
        self.slider.blockSignals(True)
        self.slider.setValue(frame)
        self.slider.blockSignals(False)
        self.prev.setEnabled(frame > self.frames[0])
        self.next.setEnabled(frame < self.frames[-1])
        self._timestamp(frame)

    def _describe(self, curr):
        if curr:
            self.detail.setText(f"{curr.label}    ·    行人检测置信度 {curr.confidence:.2f}")
            if self.samples and curr.frame != self.frame:
                self.info.setText(f"沿用录像第 {curr.frame} 帧的画面与位置，这一帧未重复检测。")
            else:
                self.info.setText("空心圈为起点，实心点为当前位置，虚线表示中间缺少观测。")
        else:
            self.detail.setText(f"{self.path[0].label}    ·    当前帧暂无观测")
            self.info.setText("该编号在本帧缺少观测，仅显示此前的轨迹。")

    def seek(self, frame):
        self.pause()
        self._display(max(self.frames[0], min(frame, self.frames[-1])))

    def _display(self, frame):
        try:
            curr = self._show(frame)
        except (cv2.error, ValueError, OSError) as exc:
            self.pause()
            if self.frame is None:
                raise
            self._sync_controls(frame)
            self._status(str(exc), "#ffc687")
            self.preview.pix = QPixmap()
            self.preview.hint = "无法显示此帧，请检查原片"
            self.preview.update()
            self.detail.setText(f"{self.path[0].label}    ·    当前帧无法读取")
            self.info.setText("可尝试跳转到其他帧。")
            self.score.setText("—")
            for widget in self.photos + self.captions:
                widget.clear()
            return
        self._sync_controls(frame)
        self._describe(curr)

    def toggle_play(self):
        if self.timer.isActive():
            self.pause()
            return
        if self.frame >= self.frames[-1]:
            self.seek(self.frames[0])
        if self.frame < self.frames[-1]:
            self.timer.start()
            self.play.setText("暂停")

    def advance(self):
        if self.frame < self.frames[-1]:
            self._display(self.frame + 1)
        if self.frame >= self.frames[-1]:
            self.pause()

    def pause(self):
        self.timer.stop()
        self.play.setText("播放")

    def open_flow(self):
        self.pause()
        from app.flow_dialog import FlowDialog
        dialog = FlowDialog(self, self.source, self.folder)
        dialog.exec_()
        dialog.deleteLater()

    def open_review(self):
        self.pause()
        from app.review_dialog import ReviewDialog
        dialog = ReviewDialog(self)
        dialog.exec_()
        dialog.deleteLater()

    def save(self):
        self.pause()
        name = self.folder / f"{self.source.stem}_{self.path[0].label}.csv"
        target, _ = QFileDialog.getSaveFileName(self, "导出这条轨迹", str(name), "CSV (*.csv)")
        if not target:
            return
        try:
            export_tracks(Path(target), {self.selected: self.path}, self.fps)
        except (OSError, ValueError) as exc:
            self._status(f"导出失败，{exc}", "#ffc687")
        else:
            self._status(f"已保存 {self.path[0].label} 的全部观测到 {Path(target).name}", "#78e9cf")

    def _release(self, *_):
        self.timer.stop()
        self.cap.release()
        self.thumbs.clear()
