"""Localization: multi-view projection using full camera model."""

import os
from app.camera_model import CameraModel


class LocalizationEngine:
    """Multi-view localization using camera models loaded from parameter.txt."""

    def __init__(self):
        self.cameras: list[CameraModel] = []
        self.scale_for_camera = 30.0
        self.shift = 250.0
        self.frame_scale = 2.0  # 720/360: BMP frames are half camera resolution

    def load_from_parameter_file(self, path: str):
        """Load camera parameters from a parameter.txt file."""
        if not os.path.exists(path):
            return
        with open(path, "r", encoding="utf-8") as f:
            lines = f.readlines()
        i = 0
        while i < len(lines):
            if lines[i].strip().startswith("camera") and i + 3 < len(lines):
                extr = [float(x.strip()) for x in lines[i + 1].split(":")[1].split(",")]
                geom = [float(x.strip()) for x in lines[i + 2].split(":")[1].split(",")]
                intr = [float(x.strip()) for x in lines[i + 3].split(":")[1].split(",")]
                cam = CameraModel()
                cam.setExtrinsic(*extr)
                cam.setGeometry(*geom)
                cam.setIntrinsic(*intr)
                cam.internalInit()
                self.cameras.append(cam)
                i += 4
            else:
                i += 1

    def image_to_world(self, camera_id: int, x: float, y: float, z: float = 0) -> tuple:
        """Project image point to world coordinates (ground plane z=0)."""
        if camera_id < 0 or camera_id >= len(self.cameras):
            return 0, 0
        cam = self.cameras[camera_id]
        # Scale image coords by frameScale (same as old: x = x * frameScale)
        fx = x * self.frame_scale
        fy = y * self.frame_scale
        Xw, Yw = cam.imageToWorld(fx, fy, z)
        return Xw, Yw

    def world_to_top(self, Xw: float, Yw: float) -> tuple:
        """Convert world coordinates to top-view pixel coordinates."""
        tx = Xw / self.scale_for_camera + self.shift
        ty = Yw / self.scale_for_camera + self.shift
        return tx, ty

    def project_to_top(self, camera_id: int, foot_point: tuple) -> tuple:
        """Project a foot point from camera image to top-view pixel coordinates."""
        if camera_id < 0 or camera_id >= len(self.cameras):
            return 0, 0
        fx, fy = foot_point
        Xw, Yw = self.image_to_world(camera_id, fx, fy, 0)
        return self.world_to_top(Xw, Yw)

    def top_to_world(self, tx: float, ty: float, z: float = 0) -> tuple:
        """Convert top-view pixel coords back to world coords."""
        Xw = (tx - self.shift) * self.scale_for_camera
        Yw = (ty - self.shift) * self.scale_for_camera
        return Xw, Yw, z

    def world_to_image(self, camera_id: int, tx: float, ty: float, z: float = 0) -> tuple:
        """Project from top-view pixel to camera image coordinates."""
        if camera_id < 0 or camera_id >= len(self.cameras):
            return 0, 0
        Xw, Yw, Zw = self.top_to_world(tx, ty, z)
        cam = self.cameras[camera_id]
        xi, yi = cam.worldToImage(Xw, Yw, Zw)
        return xi / self.frame_scale, yi / self.frame_scale

    def get_camera_count(self) -> int:
        return len(self.cameras)
