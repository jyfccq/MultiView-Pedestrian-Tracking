"""Camera grid: layout manager for multiple camera canvases + top view."""

from PyQt5.QtWidgets import QWidget, QGridLayout, QSizePolicy
from app.main_widgets import u
from app.canvas_view import CameraCanvas
from app.config_loader import Config


# Layout definitions for different camera counts
LAYOUTS = {
    4: {"grid": [(0, 0), (0, 1), (1, 0), (1, 1)], "top": (0, 2, 2, 1)},
    5: {"grid": [(0, 0), (0, 1), (0, 2), (1, 0), (1, 2)], "top": (1, 1, 1, 1)},
    6: {"grid": [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2)], "top": (0, 3, 2, 1)},
    7: {"grid": [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2), (2, 1)], "top": (0, 3, 3, 1)},
    8: {"grid": [(0, 0), (0, 1), (0, 2), (1, 0), (1, 2), (2, 0), (2, 1), (2, 2)], "top": (1, 1, 1, 1)},
}

CAMERA_HEIGHTS = [2045, 2108, 2072, 2002, 2000, 2000, 2000, 2000]


class CameraGrid(QWidget):
    """Widget containing all camera canvases in a grid layout + top view."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.cfg = Config.instance()
        self.camera_count = self.cfg.camera_count
        self._layout_map = LAYOUTS.get(self.camera_count, LAYOUTS[6])
        self._canvases: list[CameraCanvas] = []
        self._top_canvas: CameraCanvas = None

        self._setup_ui()

    def _setup_ui(self):
        grid = QGridLayout(self)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setSpacing(u(8))
        self.grid = grid
        positions = self._layout_map["grid"]
        for i in range(self.camera_count):
            canvas = CameraCanvas(camera_id=i + 1)
            canvas.cameraHeight = CAMERA_HEIGHTS[i] if i < len(CAMERA_HEIGHTS) else 2000
            canvas.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
            canvas.setMinimumSize(u(86), u(64))
            r, c = positions[i]
            grid.addWidget(canvas, r, c)
            self._canvases.append(canvas)

        # Top view canvas (created separately, not in grid)
        self._top_canvas = CameraCanvas(camera_id=0)

        self._top_canvas.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        self._balance(-1)

    def _balance(self, idx):
        # Remove stretches of hidden rows/columns for single-camera focus.
        position = self._layout_map["grid"][idx] if idx >= 0 else (-1, -1)
        for r in range(self.grid.rowCount()):
            self.grid.setRowStretch(r, int(idx < 0 or r == position[0]))
        for c in range(self.grid.columnCount()):
            self.grid.setColumnStretch(c, int(idx < 0 or c == position[1]))

    def canvas(self, camera_id: int) -> CameraCanvas:
        """Get canvas by camera_id (1-based for cameras, 0 for top view)."""
        if camera_id == 0:
            return self._top_canvas
        idx = camera_id - 1
        if 0 <= idx < len(self._canvases):
            return self._canvases[idx]
        return None

    def all_canvases(self) -> list[CameraCanvas]:
        """Get all canvases including top view."""
        return self._canvases + [self._top_canvas]

    def camera_canvases(self) -> list[CameraCanvas]:
        return self._canvases

    @property
    def top_canvas(self) -> CameraCanvas:
        return self._top_canvas

    def toggle_camera(self, idx: int):
        """Show only camera idx (0-based), hide others."""
        if not 0 <= idx < len(self._canvases):
            return
        self._balance(idx)
        for i, c in enumerate(self._canvases):
            c.setVisible(i == idx)

    def show_all_cameras(self):
        """Show all camera canvases."""
        self._balance(-1)
        for c in self._canvases:
            c.setVisible(True)
