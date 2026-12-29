"""Mask/detection result loader from RCNN output and JSON annotations."""

import os
import json
import numpy as np
from collections import defaultdict
from app.config_loader import Config
from app.utils import imread_safe


class DetectionResult:
    """Single detection box data."""
    __slots__ = ("frame", "camera", "x", "y", "w", "h",
                 "slope", "intercept", "head_x", "head_y", "confidence", "foot_pixel", "pixel_box")

    def __init__(self, row=None, *, is_yolo=False):
        self.confidence = None
        self.foot_pixel = None
        self.pixel_box = None
        if row is not None:
            # Preserve the saved sub-pixel coordinates for ground projection.
            # Use the evaluator's exact xyxy arithmetic, even near the horizon.
            left, top, width, height = map(float, row[2:6])
            right = left + width
            self.pixel_box = (left, top, right, top + height)
            self.foot_pixel = ((left + right) / 2, top + height)
            self.frame = int(row[0])
            self.camera = int(row[1])
            self.x = int(row[2])
            self.y = int(row[3])
            self.w = int(row[4])
            self.h = int(row[5])
            self.head_x = float(row[8])
            self.head_y = float(row[9])
            if is_yolo:
                # YOLO has no fitted mask axis. Use the vertical box center x = 0*y + cx.
                self.confidence = float(row[6])
                self.slope, self.intercept = 0.0, self.head_x
            else:
                self.slope, self.intercept = float(row[6]), float(row[7])
        else:
            self.frame = 0
            self.camera = 0
            self.x = self.y = self.w = self.h = 0
            self.slope = self.intercept = 0.0
            self.head_x = self.head_y = 0.0

    @staticmethod
    def from_json_bbox(frame: int, camera: int, xmin: int, ymin: int,
                       xmax: int, ymax: int) -> "DetectionResult":
        """Create a DetectionResult from JSON annotation bbox.
        Clips to image bounds (1920×1080 for MultiviewX)."""
        det = DetectionResult()
        det.frame = frame
        det.camera = camera
        # Clip to image bounds
        det.x = max(0, int(xmin))
        det.y = max(0, int(ymin))
        det.w = min(1920, int(xmax)) - det.x
        det.h = min(1080, int(ymax)) - det.y
        if det.w <= 0 or det.h <= 0:
            det.w = det.h = 0
        det.head_x = (det.x + det.x + det.w) / 2.0
        det.head_y = det.y
        det.foot_pixel = (det.head_x, det.y + det.h)
        det.slope = 0.0
        det.intercept = det.head_x
        return det

    @property
    def rect(self):
        return (self.y, self.x, self.y + self.h, self.x + self.w)


class MaskLoader:
    """Load and manage detection results from multiple formats."""

    def __init__(self):
        self.cfg = Config.instance()
        self._data = None
        self._by_frame = defaultdict(list)
        self._loaded = False
        self._all_frames = set()

    def reset(self):
        """Clear all loaded data."""
        self._data = None
        self._by_frame.clear()
        self._loaded = False
        self._all_frames.clear()

    def load(self):
        """Backward-compatible load: tries Terrace format."""
        path = self.cfg.rcnn_results
        if os.path.exists(path):
            self.load_terrace(path)
        else:
            self._loaded = True  # mark as loaded even if no file

    def load_terrace(self, path: str, *, is_yolo=False, frame_offset=0, camera_profile=None):
        """Load a ten-column TXT file with either a mask axis or a YOLO score."""
        self.reset()
        if not path or not os.path.exists(path):
            self._loaded = True
            return
        self._data = np.loadtxt(path, ndmin=2)
        if is_yolo and camera_profile is not None:
            from app.camera_confidence import filter_detections
            self._data = filter_detections(path, self._data, camera_profile)
        for row in self._data:
            det = DetectionResult(row, is_yolo=is_yolo)
            det.frame += frame_offset
            self._by_frame[det.frame].append(det)
            self._all_frames.add(det.frame)
        self._loaded = True

    def load_multiviewx_json(self, annotation_dir: str, camera_count: int = 6):
        """Load MultiviewX annotations from JSON files."""
        self.reset()
        if not annotation_dir or not os.path.isdir(annotation_dir):
            self._loaded = True
            return

        json_files = sorted([
            f for f in os.listdir(annotation_dir)
            if f.endswith(".json")
        ])

        for jf in json_files:
            try:
                frame_num = int(os.path.splitext(jf)[0])
            except ValueError:
                continue

            jpath = os.path.join(annotation_dir, jf)
            try:
                with open(jpath, "r") as f:
                    data = json.load(f)
            except Exception:
                continue

            for person in data:
                for view in person.get("views", []):
                    vn = view.get("viewNum", 0)
                    if not 0 <= vn < camera_count:
                        continue
                    det = DetectionResult.from_json_bbox(
                        frame=frame_num,
                        camera=vn,
                        xmin=view.get("xmin", 0),
                        ymin=view.get("ymin", 0),
                        xmax=view.get("xmax", 0),
                        ymax=view.get("ymax", 0),
                    )
                    if det.w <= 0 or det.h <= 0:
                        continue  # This person is not visible in this camera.
                    self._by_frame[frame_num].append(det)
                    self._all_frames.add(frame_num)

        self._loaded = True

    def get_detections(self, frame_num: int) -> list[DetectionResult]:
        """Get all detections for a specific frame."""
        if not self._loaded:
            self.load()
        return self._by_frame.get(frame_num, [])

    def get_camera_boxes(self, frame_num: int, camera_id: int) -> list[tuple]:
        """Get bounding boxes for a specific frame and camera."""
        dets = self.get_detections(frame_num)
        return [d.rect for d in dets if d.camera == camera_id]

    def get_camera_heads(self, frame_num: int, camera_id: int) -> list[tuple]:
        """Get head points for a specific frame and camera."""
        dets = self.get_detections(frame_num)
        return [(d.head_x, d.head_y) for d in dets if d.camera == camera_id]

    def get_camera_lines(self, frame_num: int, camera_id: int) -> list[tuple]:
        """Get midline parameters (slope, intercept) for frame and camera."""
        dets = self.get_detections(frame_num)
        return [(d.slope, d.intercept) for d in dets if d.camera == camera_id]

    @property
    def all_frames(self) -> set:
        """Set of all frame numbers that have detections."""
        if not self._loaded:
            self.load()
        return self._all_frames
