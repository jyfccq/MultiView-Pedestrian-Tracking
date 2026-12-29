"""Dataset manager: multi-dataset switching and frame path management."""

import os
import zipfile
from pathlib import Path
from natsort import natsorted
from app.config_loader import load_config_file


class DatasetManager:
    """Singleton manager for dataset configurations and frame path scanning."""

    _instance = None

    def __init__(self):
        self._datasets = {}       # name → config dict
        self._current_name = None
        self._current_cfg = None
        self._frame_paths: list[list[str]] = []  # [cam_idx][frame_idx] = filepath
        self._total_frames = 0
        self._detection_source = "mask"   # "mask" = 老师 Mask R-CNN, "yolo" = YOLOv11s

    @classmethod
    def instance(cls):
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    @classmethod
    def reset(cls):
        """Reset singleton (for testing / reload)."""
        cls._instance = None

    # ─── Loading ──────────────────────────────────────────

    def load(self, yaml_path: str):
        """Load datasets.yaml."""
        data = load_config_file(yaml_path)
        self._datasets = data.get("datasets", {})

    @property
    def dataset_names(self) -> list[str]:
        return list(self._datasets.keys())

    @property
    def current_name(self) -> str:
        return self._current_name

    @property
    def current_cfg(self) -> dict:
        return self._current_cfg

    @property
    def frame_paths(self) -> list[list[str]]:
        return self._frame_paths

    @property
    def total_frames(self) -> int:
        return self._total_frames

    def set_detection_source(self, source: str):
        """Set active detection source: 'mask' (Mask R-CNN) or 'yolo' (YOLOv11s)."""
        self._detection_source = source

    def get_detection_canvas(self, det_camera_id: int) -> int:
        """Map detection camera ID (0-based) to canvas ID (1-based).

        Uses detection_remap if configured, otherwise camera_remap inverse.
        """
        # YOLO 结果按图片文件夹顺序输出摄像头号，与画布一一对应（恒等映射）
        if self._detection_source == "yolo":
            return det_camera_id + 1
        cfg = self._current_cfg
        if cfg is None:
            return det_camera_id + 1
        cam_count = cfg.get("cameras", 4)

        # Priority 1: detection_remap (direct det_cam → canvas mapping)
        dremap = cfg.get("detection_remap", None)
        if dremap and len(dremap) == cam_count and det_camera_id < cam_count:
            return dremap[det_camera_id] + 1  # 0-based → 1-based

        # Priority 2: camera_remap (image folder remap, derive detection mapping)
        cremap = cfg.get("camera_remap", None)
        if cremap and len(cremap) == cam_count and det_camera_id < cam_count:
            for canvas_idx, folder_idx in enumerate(cremap):
                if folder_idx == det_camera_id:
                    return canvas_idx + 1

        return det_camera_id + 1

    def get_canvas_detection_cam(self, canvas_id: int) -> int:
        """Inverse: map canvas ID (1-based) back to detection camera ID (0-based)."""
        if self._detection_source == "yolo":
            return canvas_id - 1
        cfg = self._current_cfg
        if cfg is None:
            return canvas_id - 1
        cam_count = cfg.get("cameras", 4)
        canvas_idx = canvas_id - 1

        # Priority 1: detection_remap inverse
        dremap = cfg.get("detection_remap", None)
        if dremap and len(dremap) == cam_count and canvas_idx < cam_count:
            # dremap[det_cam] = canvas, find det_cam where dremap[det_cam] == canvas_idx
            for det_cam, cvs in enumerate(dremap):
                if cvs == canvas_idx:
                    return det_cam
            return canvas_idx  # fallback

        # Priority 2: camera_remap
        cremap = cfg.get("camera_remap", None)
        if cremap and len(cremap) == cam_count and canvas_idx < cam_count:
            return cremap[canvas_idx]

        return canvas_idx

    def dataset_config(self, name: str) -> dict:
        return self._datasets.get(name, {})

    # ─── Switching ────────────────────────────────────────

    def switch_dataset(self, name: str) -> bool:
        """Switch to a named dataset. Returns True on success."""
        if name not in self._datasets:
            return False
        self._current_name = name
        self._current_cfg = self._datasets[name]
        self._ensure_extracted()
        self._scan_frames()
        return True

    # ─── Helpers ──────────────────────────────────────────

    def _ensure_extracted(self):
        """Auto-extract zip if dataset type is image_folder with a zip_file."""
        cfg = self._current_cfg
        if cfg.get("zip_file") and os.path.exists(cfg["zip_file"]):
            image_dir = cfg.get("image_dir", "")
            if not os.path.isdir(image_dir):
                print(f"Extracting {cfg['zip_file']} → {os.path.dirname(image_dir)} ...")
                with zipfile.ZipFile(cfg["zip_file"], "r") as zf:
                    zf.extractall(os.path.dirname(image_dir))
                print("Extraction complete.")

    def _scan_frames(self):
        """Scan image folders for the current dataset and populate frame_paths."""
        cfg = self._current_cfg
        self._frame_paths = []

        if cfg.get("type") == "video":
            self._scan_video_frames(cfg)
        else:
            self._scan_image_folders(cfg)

        # Duplicate last camera if fewer folders than configured cameras
        cam_count = cfg.get("cameras", 4)
        while len(self._frame_paths) < cam_count:
            if self._frame_paths:
                self._frame_paths.append(self._frame_paths[-1])
            else:
                self._frame_paths.append([])

        # Apply camera image remapping if configured (only if no detection_remap)
        if not cfg.get("detection_remap", None):
            remap = cfg.get("camera_remap", None)
            if remap and len(remap) == cam_count:
                remapped = [self._frame_paths[remap[i]] if remap[i] < len(self._frame_paths) else []
                            for i in range(cam_count)]
                self._frame_paths = remapped

        self._total_frames = len(self._frame_paths[0]) if self._frame_paths else 0

    def _scan_video_frames(self, cfg: dict):
        """Terrace-style: scan modified/ subdirectories."""
        image_dir = cfg.get("image_dir", "")
        if not os.path.isdir(image_dir):
            return

        frame_folders = sorted([
            d for d in os.listdir(image_dir)
            if os.path.isdir(os.path.join(image_dir, d))
        ])
        for folder in frame_folders:
            folder_path = os.path.join(image_dir, folder)
            images = natsorted([
                os.path.join(folder_path, f)
                for f in os.listdir(folder_path)
                if f.lower().endswith(cfg.get("image_ext", ".bmp"))
            ])
            if images:
                self._frame_paths.append(images)

    def _scan_image_folders(self, cfg: dict):
        """Wildtrack/MultiviewX-style: scan C1, C2, ... directories."""
        image_dir = cfg.get("image_dir", "")
        if not os.path.isdir(image_dir):
            return

        cam_count = cfg.get("cameras", 6)
        ext = cfg.get("image_ext", ".png")

        for i in range(1, cam_count + 1):
            cam_folder = os.path.join(image_dir, f"C{i}")
            if os.path.isdir(cam_folder):
                images = natsorted([
                    os.path.join(cam_folder, f)
                    for f in os.listdir(cam_folder)
                    if f.lower().endswith(ext)
                ])
                self._frame_paths.append(images)

    def get_frame_num(self, frame_index: int) -> int:
        """Get the frame number for a given index (parsed from filename)."""
        if not self._frame_paths or not self._frame_paths[0]:
            return 0
        if frame_index >= len(self._frame_paths[0]):
            return 0
        path = self._frame_paths[0][frame_index]
        try:
            return int(Path(path).stem)
        except ValueError:
            return 0

    def find_index_for_frame(self, frame_num: int) -> int:
        """Find the frame index closest to a frame number."""
        if not self._frame_paths or not self._frame_paths[0]:
            return 0
        for i, path in enumerate(self._frame_paths[0]):
            try:
                if int(Path(path).stem) >= frame_num:
                    return i
            except ValueError:
                continue
        return 0
