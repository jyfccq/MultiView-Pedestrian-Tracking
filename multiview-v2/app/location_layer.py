"""Transient per-view footpoints. Never appended to the manual annotation list."""
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QColor, QPen, QBrush
from PyQt5.QtWidgets import QGraphicsItem, QHBoxLayout, QMessageBox, QWidget

from app.auto_location import GroundProjector, locate_frame
from app.evaluation_widgets import Selector
from app.fusion import DEFAULT_RADIUS_CM, RADII_CM, fuse_points
from app.main_widgets import button, u
from app.track_layer import TrackLayer

COLORS = ("#50e3ce", "#65adff", "#ffca61", "#ff8194", "#bb9aff", "#9fe66d", "#f89ce0")


def marker(scene, xy, point, radius=3, color=None):
    """Constant screen radius, including on the small overview map."""
    r = u(radius)
    item = scene.addEllipse(-r, -r, 2*r, 2*r, QPen(QColor("#101727"), 1),
                            QBrush(QColor(color or COLORS[point.camera])))
    item.setFlag(QGraphicsItem.ItemIgnoresTransformations)
    item.setPos(*xy)
    item.setZValue(4)
    item.setToolTip(point.description())
    item.setAcceptedMouseButtons(Qt.NoButton)
    return item


def group_color(group):
    if not group.multi:
        return "#8896ad"
    # The group number and the colour are local to this frame.
    return COLORS[(int(group.label[1:]) - 1) % len(COLORS)]


class LocationLayer:
    def __init__(self, window, header):
        self.window = window
        self.projector = None
        self.rows = []
        self.items = []
        self.frame = None
        self.details = button("定位详情", self.open_details, None, "放大地图、查看坐标、评估误差或导出", "locate")
        self.details.hide()
        header.addWidget(self.details)
        self.toggle = button(" 自动定位", self.toggle_projection, "target",
                             "投影检测框底边中点，随换帧与相机切换更新", "autoProject", "#93ceff")
        self.toggle.setCheckable(True)
        header.addWidget(self.toggle)

        self.groups = []
        self.invalid = []
        self.controls = QWidget()
        self.bar = QHBoxLayout(self.controls)
        self.bar.setContentsMargins(0, 0, 0, 0)
        self.match = button("多视角匹配", self.recompute, None,
                            "根据同一帧七路脚点的距离自动分组。再次点击恢复单路投影。", "autoProject")
        self.match.setCheckable(True)
        self.tracking = TrackLayer(self)
        self.bar.addWidget(self.match)
        self.bar.addWidget(self.tracking.toggle)
        self.bar.addWidget(self.tracking.reid)
        self.radius = Selector()
        for cm in RADII_CM:
            self.radius.addItem(f"{cm} cm", cm)
        self.radius.setCurrentIndex(self.radius.findData(DEFAULT_RADIUS_CM))
        self.radius.setMinimumWidth(u(96))
        self.radius.setAccessibleName("同一组内允许的最大地面距离")
        self.radius.setEnabled(False)
        self.match.toggled.connect(self.radius.setEnabled)
        self.radius.setToolTip("组内任意两点的距离上限。放宽后能合并更多点，也可能把邻近行人分到一起。")
        self.radius.currentIndexChanged.connect(self.recompute)
        self.bar.addWidget(self.radius)
        self.set_compact(False)
        self.controls.hide()

    def set_compact(self, compact):
        # Keep the map header and automatic localization button within the 310 px sidebar.
        self.bar.setDirection(QHBoxLayout.TopToBottom if compact else QHBoxLayout.LeftToRight)
        self.bar.setSpacing(u(2 if compact else 4))
        self.tracking.reid.setText("ReID 外观" if compact else "ReID")
        self.controls.setStyleSheet(
            f"QPushButton#autoProject, QComboBox {{ min-height:{u(19)}px; padding:{u(2)}px {u(5)}px; }}"
            if compact else f"QPushButton#autoProject {{padding:{u(3)}px {u(3)}px;}}")
        self.controls.setMaximumWidth(u(105) if compact else 16777215)

    def recompute(self):
        if self.frame is None:
            return
        if not self.match.isChecked() and self.tracking.toggle.isChecked():
            self.tracking.stop()
        self.details.setEnabled(True)
        self.refresh(self.frame)
        self.window._update_counts()
        if self.tracking.reid.isChecked():
            msg = ("正在准备 ReID 外观特征…   ·   再点 ReID 可取消" if self.tracking.result is None
                   else "ReID 跟踪已开启   ·   结合位置和外观匹配，切换模式会重算编号")
        elif self.tracking.toggle.isChecked():
            msg = "跟踪已开启   ·   颜色对应轨迹编号   ·   虚线表示中途缺少观测"
        elif self.match.isChecked():
            msg = "七路同帧匹配   ·   彩色为多路组，灰色为单路点   ·   组号仅在本帧有效"
        else:
            msg = "单路投影   ·   颜色区分相机"
        self.window.statusBar().showMessage(msg)

    def summary(self):
        if self.tracking.toggle.isChecked():
            return self.tracking.summary()
        if self.match.isChecked():
            n = sum(g.multi for g in self.groups)
            return (f"当前视图   多路 {n} 组   ·   单路 {len(self.groups)-n} 点"
                    f"   ·   无法投影 {len(self.invalid)} 框")
        n = sum(p.top is not None for p in self.rows)
        return f"当前视图 {n}/{len(self.rows)} 点在图内，未去重"

    def clear(self):
        for canvas in self.window.camera_grid.camera_canvases():
            if canvas.track_labels:
                canvas.track_labels.clear()
                canvas.viewport().update()
        for item in self.items:
            item.scene().removeItem(item)
        self.items.clear()
        self.rows.clear()
        self.groups.clear()
        self.invalid.clear()
        self.frame = None

    def stop(self):
        self.clear()
        self.toggle.setChecked(False)
        self.match.setChecked(False)
        self.tracking.stop()
        self.controls.hide()
        self.details.hide()
        self.window.map_name.show()

    def reset_dataset(self, name):
        self.stop()
        self.projector = None
        supported = name == "Wildtrack"
        self.toggle.setEnabled(supported)
        self.toggle.setToolTip("按当前检测源自动投影脚点，再次点击关闭" if supported else
                               "请在左上角切换到 Wildtrack 后开启自动定位")

    def fail(self, message):
        self.stop()
        self.window._update_counts()
        if self.window._is_playing:
            self.window._on_play_pause()
        self.window.statusBar().showMessage(message)
        QMessageBox.warning(self.window, "无法自动定位", message)

    def toggle_projection(self):
        w = self.window
        if not self.toggle.isChecked():
            self.stop()
            w._update_counts()
            w.statusBar().showMessage("已关闭自动定位")
            return
        try:
            if self.projector is None:
                self.projector = GroundProjector.from_config(w.ds.current_cfg)
        except (ValueError, KeyError, OSError) as exc:
            self.fail(str(exc))
            return
        if not w._show_detections or not w.mask_loader._loaded:
            w._load_detection_source(preserve_frame=True)
        else:
            self.refresh(w._get_current_frame_num())
            w._update_counts()
        if self.toggle.isChecked():
            w.statusBar().showMessage("自动定位已开启   ·   颜色区分相机，选择单路可单独查看   ·   点击详情查看坐标")

    def refresh(self, frame):
        if not self.toggle.isChecked():
            return
        self.clear()
        w = self.window
        grid = w.camera_grid
        top = grid.top_canvas
        pix = top.original_pixmap
        if pix is None or pix.isNull() or (pix.width(), pix.height()) != (1000, 1000):
            self.fail("需要 Wildtrack 的 1000 × 1000 俯视底图 tops.jpg")
            return
        visible = {c.camera_id-1 for c in grid.camera_canvases() if not c.isHidden()}
        self.frame = frame
        self.controls.show()
        w.map_name.hide()
        self.details.show()
        if self.tracking.toggle.isChecked():
            self.tracking.draw(frame, visible)
            return
        try:
            points = locate_frame(self.projector, w.mask_loader.get_detections(frame),
                                  w.ds.get_detection_canvas, (pix.width(), pix.height()))
        except ValueError as exc:
            self.fail(str(exc))
            return
        self.rows = [p for p in points if p.camera in visible]
        if self.match.isChecked():
            # Focusing a camera filters the results, never the association input.
            all_groups = fuse_points(points, self.radius.currentData())
            self.groups = [g for g in all_groups if any(p.camera in visible for p in g.members)]
            self.invalid = [p for p in self.rows if p.world is None]
            for g in reversed(self.groups):
                color = group_color(g)
                for p in g.members:
                    if p.camera not in visible:
                        continue
                    scene = grid.canvas(p.camera+1).scene()
                    item = marker(scene, p.pixel, p, 4 if g.multi else 2, color)
                    item.setToolTip(g.description() + "\n" + p.description())
                    self.items.append(item)
                xy = self.projector.to_map(*g.world)
                if 0 <= xy[0] < pix.width() and 0 <= xy[1] < pix.height():
                    self.items.append(marker(top.scene(), xy, g, 4 if g.multi else 2, color))
            self.details.setText("匹配详情")
            return
        for p in self.rows:
            camera = grid.canvas(p.camera+1)
            self.items.append(marker(camera.scene(), p.pixel, p))
            if p.top is not None:
                self.items.append(marker(top.scene(), p.top, p))
        n = sum(p.top is not None for p in self.rows)
        self.details.setText(f"详情 · {n} 点")

    def open_details(self):
        from app.location_dialog import LocationDialog
        w = self.window
        if w._is_playing:
            w._on_play_pause()
        if self.frame is None:
            return
        if self.tracking.toggle.isChecked():
            self.tracking.open_details()
            return
        if self.match.isChecked():
            from app.fusion_dialog import FusionDialog
            self.dialog = FusionDialog(w, self)
        else:
            self.dialog = LocationDialog(w, self.frame, list(self.rows))
        self.dialog.open()
