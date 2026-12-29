"""Canvas view: QGraphicsView-based zoomable image canvas."""

from PyQt5.QtWidgets import QGraphicsView, QGraphicsScene, QGraphicsPixmapItem, QGraphicsRectItem
from PyQt5.QtCore import Qt, pyqtSignal, QRectF, QPointF, QLineF
from PyQt5.QtGui import QPixmap, QImage, QPainter, QPen, QColor, QBrush, QKeySequence, QWheelEvent, QMouseEvent
import cv2
import numpy as np
from app.utils import bgr_to_qimage
from app.main_widgets import u


class HoverRect(QGraphicsRectItem):
    """Rect item with hover support via view's mouse tracking."""

    def __init__(self, x, y, w, h, normal_pen, hover_pen, hover_brush):
        super().__init__(x, y, w, h)
        self._normal_pen = QPen(normal_pen)
        self._hover_pen = QPen(hover_pen)
        self._hover_brush = QBrush(hover_brush)
        self.setPen(self._normal_pen)
        self.setAcceptHoverEvents(True)

    def hoverEnterEvent(self, event):
        self.setPen(self._hover_pen)
        self.setBrush(self._hover_brush)
        super().hoverEnterEvent(event)

    def hoverLeaveEvent(self, event):
        self.setPen(self._normal_pen)
        self.setBrush(QBrush())
        super().hoverLeaveEvent(event)


class CameraCanvas(QGraphicsView):
    """Zoomable, drawable canvas for one camera view or top view."""

    # Existing signal: click on a detection box
    mouse_clicked = pyqtSignal(int, float, float)  # camera_id, x, y
    zoom_changed = pyqtSignal(float)

    # New signals: interactive drawing
    box_drawn = pyqtSignal(int, float, float, float, float)   # cam_id, x1, y1, x2, y2
    line_drawn = pyqtSignal(int, float, float, float, float)  # cam_id, x1, y1, x2, y2

    def __init__(self, camera_id: int, parent=None):
        super().__init__(parent)
        self.camera_id = camera_id
        self._scene = QGraphicsScene(self)
        self.setScene(self._scene)
        self._pixmap_item = QGraphicsPixmapItem()
        self._scene.addItem(self._pixmap_item)
        self.display_counts = False
        self.track_labels = []
        self._boxes = []       # list of HoverRect (detection boxes)
        self._lines = []       # list of QGraphicsLineItem
        self._points = []      # list of QGraphicsEllipseItem
        self._user_items = []  # user-drawn items (boxes, lines) separate from detection

        # View settings
        self.setRenderHint(QPainter.Antialiasing)
        self.setRenderHint(QPainter.SmoothPixmapTransform)
        self.setDragMode(QGraphicsView.ScrollHandDrag)
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.AnchorUnderMouse)
        self.setViewportUpdateMode(QGraphicsView.FullViewportUpdate)
        self.setMouseTracking(True)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)

        # State
        self._zoom = 1.0
        self.original_pixmap: QPixmap = None
        self._draw_mode = "view"  # view | midline | foot_point | bbox | line

        # Interactive drawing state
        self._drawing = False           # currently dragging to draw
        self._draw_start: QPointF = None  # start point in scene coords
        self._rubber_item = None         # preview item during drag
        self._line_first_point: QPointF = None  # first point for line mode
        self._line_first_marker = None   # circle marker at first line point

    # ─── Image Loading ─────────────────────────────────────

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if getattr(self, "original_pixmap", None) is not None:
            self.fitInView(self._scene.sceneRect(), Qt.KeepAspectRatio)
            self._zoom = self.transform().m11()

    def paintEvent(self, event):
        super().paintEvent(event)
        if self.track_labels:
            from app.track_layer import paint_ids
            paint_ids(self)
        if self.camera_id and self.viewport().underMouse():
            return
        if not self.camera_id and (self.original_pixmap or self._points or self._lines):
            return
        # The badge is always in screen coordinates and never intercepts drawing.
        p = QPainter(self.viewport())
        p.setRenderHint(QPainter.Antialiasing)
        font = self.font()
        font.setPixelSize(u(13))
        p.setFont(font)
        if not self.camera_id:
            p.setPen(QColor("#8398b6"))
            p.drawText(self.viewport().rect(), Qt.AlignCenter, "当前数据集无俯视底图")
            return
        font.setBold(True)
        p.setFont(font)
        text = f"C{self.camera_id}"
        if self.display_counts:
            text += f"   ·   {len(self._boxes)} 框"
        width = p.fontMetrics().horizontalAdvance(text) + u(20)
        badge = QRectF(u(9), u(9), width, u(26))
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(10, 20, 35, 215))
        p.drawRoundedRect(badge, u(6), u(6))
        p.setPen(QColor("#a2f5dc" if self.display_counts else "#f3f8ff"))
        p.drawText(badge, Qt.AlignCenter, text)

    def enterEvent(self, event):
        super().enterEvent(event)
        self.viewport().update()

    def leaveEvent(self, event):
        super().leaveEvent(event)
        self.viewport().update()

    def load_image(self, img: np.ndarray):
        """Load a numpy (BGR) image into the canvas."""
        qimg = bgr_to_qimage(img)
        if qimg.isNull():
            return
        pixmap = QPixmap.fromImage(qimg)
        self.original_pixmap = pixmap
        self._pixmap_item.setPixmap(pixmap)
        self._scene.setSceneRect(QRectF(pixmap.rect()))
        self.fitInView(self._scene.sceneRect(), Qt.KeepAspectRatio)
        self._zoom = self.transform().m11()

    def load_file(self, path: str):
        """Load image from file path."""
        from app.utils import imread_safe
        img = imread_safe(path)
        if img is not None:
            self.load_image(img)

    def set_draw_mode(self, mode: str):
        """Set drawing mode: 'view', 'midline', 'foot_point', 'bbox', 'line'."""
        self._draw_mode = mode
        # Reset any in-progress drawing when mode changes
        self._cancel_drawing()

        if mode == "view":
            self.setDragMode(QGraphicsView.ScrollHandDrag)
            self.setCursor(Qt.OpenHandCursor)
        elif mode in ("bbox", "line"):
            self.setDragMode(QGraphicsView.NoDrag)
            self.setCursor(Qt.CrossCursor)
        else:
            self.setDragMode(QGraphicsView.NoDrag)
            self.setCursor(Qt.CrossCursor)

    def _cancel_drawing(self):
        """Abort any in-progress interactive drawing."""
        if self._rubber_item:
            self._scene.removeItem(self._rubber_item)
            self._rubber_item = None
        if self._line_first_marker:
            self._scene.removeItem(self._line_first_marker)
            self._line_first_marker = None
        self._drawing = False
        self._draw_start = None
        self._line_first_point = None

    # ─── Drawing Overlays (detection boxes, annotations) ───

    def draw_boxes(self, boxes: list[tuple]):
        """Draw bounding boxes: list of (y1, x1, y2, x2)."""
        self._clear_overlays()
        normal_pen = QPen(QColor("#53eaca"))
        normal_pen.setWidthF(1.45)
        normal_pen.setCosmetic(True)
        hover_pen = QPen(QColor("#ff6c80"), 2)
        hover_pen.setCosmetic(True)
        hover_brush = QBrush(QColor(255, 0, 0, 60))
        for box in boxes:
            y1, x1, y2, x2 = box
            rect = HoverRect(x1, y1, x2 - x1, y2 - y1, normal_pen, hover_pen, hover_brush)
            self._scene.addItem(rect)
            self._boxes.append(rect)

    def draw_line(self, x1: float, y1: float, x2: float, y2: float, color=QColor(255, 0, 0)):
        """Draw a line on the canvas."""
        pen = QPen(color, 2)
        line = self._scene.addLine(x1, y1, x2, y2, pen)
        self._lines.append(line)

    def draw_point(self, x: float, y: float, radius: float = 4, color=QColor(255, 0, 0)):
        """Draw a point/circle on the canvas."""
        pen = QPen(color, 2)
        brush = QBrush(color)
        ellipse = self._scene.addEllipse(x - radius, y - radius, radius * 2, radius * 2, pen, brush)
        self._points.append(ellipse)

    def draw_user_box(self, x1: float, y1: float, x2: float, y2: float, color=QColor(0, 255, 0)):
        """Draw a user-created bounding box (persistent, separate from detection boxes)."""
        pen = QPen(color, 2)
        brush = QBrush(QColor(color.red(), color.green(), color.blue(), 40))
        rect = self._scene.addRect(x1, y1, x2 - x1, y2 - y1, pen, brush)
        self._user_items.append(rect)

    def draw_user_line(self, x1: float, y1: float, x2: float, y2: float, color=QColor(255, 255, 0)):
        """Draw a user-created line (persistent)."""
        pen = QPen(color, 2)
        line = self._scene.addLine(x1, y1, x2, y2, pen)
        self._user_items.append(line)

    def clear_overlays(self):
        """Remove all boxes, lines, and points."""
        self._clear_overlays()
        self._clear_lines_points()
        self._clear_user_items()

    def clear_lines_points(self):
        """Remove lines and points, keep boxes."""
        self._clear_lines_points()

    def _clear_lines_points(self):
        for item in self._lines:
            self._scene.removeItem(item)
        self._lines.clear()
        for item in self._points:
            self._scene.removeItem(item)
        self._points.clear()

    def _clear_overlays(self):
        for item in self._boxes:
            self._scene.removeItem(item)
        self._boxes.clear()

    def _clear_user_items(self):
        for item in self._user_items:
            self._scene.removeItem(item)
        self._user_items.clear()

    # ─── Mouse Events ─────────────────────────────────────

    def wheelEvent(self, event: QWheelEvent):
        """Zoom in/out with mouse wheel."""
        factor = 1.15 if event.angleDelta().y() > 0 else 1 / 1.15
        self.scale(factor, factor)
        self._zoom = self.transform().m11()
        self.zoom_changed.emit(self._zoom)

    def mousePressEvent(self, event: QMouseEvent):
        if event.button() == Qt.RightButton:
            self._show_context_menu(event)
            return

        if event.button() == Qt.LeftButton:
            # ── BBox draw mode ──
            if self._draw_mode == "bbox":
                self._start_bbox_draw(event)
                return

            # ── Line draw mode ──
            if self._draw_mode == "line":
                self._handle_line_click(event)
                return

            # ── Detection click modes ──
            if self._draw_mode not in ("view",):
                pos = self.mapToScene(event.pos())
                item = self._scene.itemAt(pos, self.transform())
                if item and item in self._boxes:
                    self.setCursor(Qt.PointingHandCursor)
                self.mouse_clicked.emit(self.camera_id, pos.x(), pos.y())

        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent):
        """Update cursor and rubber-band preview."""
        if self._draw_mode == "bbox" and self._drawing:
            self._update_rubber_band(event)
            return

        if self._draw_mode == "line" and self._line_first_point is not None:
            self._update_line_preview(event)
            return

        if self._draw_mode not in ("view",):
            pos = self.mapToScene(event.pos())
            item = self._scene.itemAt(pos, self.transform())
            if item and item in self._boxes:
                self.setCursor(Qt.PointingHandCursor)
            else:
                self.setCursor(Qt.CrossCursor)
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent):
        if event.button() == Qt.LeftButton:
            # ── Finish bbox draw ──
            if self._draw_mode == "bbox" and self._drawing:
                self._finish_bbox_draw(event)
                return

        super().mouseReleaseEvent(event)

    # ─── BBox Drawing (drag to draw) ──────────────────────

    def _start_bbox_draw(self, event: QMouseEvent):
        """Begin dragging to draw a bounding box."""
        self._draw_start = self.mapToScene(event.pos())
        self._drawing = True

        # Create preview rectangle
        pen = QPen(QColor(0, 255, 0), 2, Qt.DashLine)
        brush = QBrush(QColor(0, 255, 0, 30))
        self._rubber_item = self._scene.addRect(
            self._draw_start.x(), self._draw_start.y(), 0, 0, pen, brush)

    def _update_rubber_band(self, event: QMouseEvent):
        """Update the rubber-band rectangle during drag."""
        if not self._rubber_item or not self._draw_start:
            return
        end = self.mapToScene(event.pos())
        x = min(self._draw_start.x(), end.x())
        y = min(self._draw_start.y(), end.y())
        w = abs(end.x() - self._draw_start.x())
        h = abs(end.y() - self._draw_start.y())
        self._rubber_item.setRect(x, y, w, h)

    def _finish_bbox_draw(self, event: QMouseEvent):
        """Complete the bbox draw and emit signal."""
        self._drawing = False
        end = self.mapToScene(event.pos())

        # Remove rubber band preview
        if self._rubber_item:
            self._scene.removeItem(self._rubber_item)
            self._rubber_item = None

        x1, y1 = self._draw_start.x(), self._draw_start.y()
        x2, y2 = end.x(), end.y()

        # Normalize: ensure (x1, y1) is top-left, (x2, y2) is bottom-right
        x1n, x2n = (x1, x2) if x1 <= x2 else (x2, x1)
        y1n, y2n = (y1, y2) if y1 <= y2 else (y2, y1)

        # Ignore tiny drags (< 5 pixels)
        if abs(x2n - x1n) < 5 and abs(y2n - y1n) < 5:
            self._draw_start = None
            return

        # Draw the finalized box on this canvas
        self.draw_user_box(x1n, y1n, x2n, y2n)

        # Emit signal
        self.box_drawn.emit(self.camera_id, x1n, y1n, x2n, y2n)
        self._draw_start = None

    # ─── Line Drawing (two-click) ─────────────────────────

    def _handle_line_click(self, event: QMouseEvent):
        """First click sets start point, second click draws the line."""
        pos = self.mapToScene(event.pos())

        if self._line_first_point is None:
            # First click: place start marker
            self._line_first_point = pos
            pen = QPen(QColor(255, 255, 0), 2)
            brush = QBrush(QColor(255, 255, 0))
            r = 4
            self._line_first_marker = self._scene.addEllipse(
                pos.x() - r, pos.y() - r, r * 2, r * 2, pen, brush)
            self._points.append(self._line_first_marker)
            # Remove any old preview line
            if self._rubber_item:
                self._scene.removeItem(self._rubber_item)
                self._rubber_item = None
        else:
            # Second click: finalize line
            x1 = self._line_first_point.x()
            y1 = self._line_first_point.y()
            x2 = pos.x()
            y2 = pos.y()

            # Remove preview line
            if self._rubber_item:
                self._scene.removeItem(self._rubber_item)
                self._rubber_item = None

            # Draw the finalized line on this canvas
            self.draw_user_line(x1, y1, x2, y2)

            # Emit signal
            self.line_drawn.emit(self.camera_id, x1, y1, x2, y2)

            # Reset for next line
            self._line_first_point = None
            self._line_first_marker = None

    def _update_line_preview(self, event: QMouseEvent):
        """Show a dashed preview line from first point to current mouse position."""
        pos = self.mapToScene(event.pos())
        if self._rubber_item:
            self._scene.removeItem(self._rubber_item)
        pen = QPen(QColor(255, 255, 0), 1.5, Qt.DashLine)
        self._rubber_item = self._scene.addLine(
            self._line_first_point.x(), self._line_first_point.y(),
            pos.x(), pos.y(), pen)

    # ─── Context Menu ─────────────────────────────────────

    def _show_context_menu(self, event):
        """Show right-click context menu."""
        from PyQt5.QtWidgets import QMenu
        menu = QMenu(self)
        main_win = self.window()
        if hasattr(main_win, '_undo_last_annotation'):
            menu.addAction("撤销", main_win._undo_last_annotation, QKeySequence("Ctrl+Z"))
        menu.addSeparator()
        menu.addAction("清除标记", self.clear_lines_points)
        menu.addAction("清除手绘内容", self._clear_user_items)
        menu.exec_(event.globalPos())
