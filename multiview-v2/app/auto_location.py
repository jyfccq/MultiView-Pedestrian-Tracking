"""Project individual Wildtrack detections onto the ground. No identity matching."""
import csv
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from app.calibration_loader import CalibrationLoader

CAMERAS = ("CVLab1", "CVLab2", "CVLab3", "CVLab4", "IDIAP1", "IDIAP2", "IDIAP3")


class GroundProjector:
    """Inverse image homographies for Z=0. World coordinates are in cm."""

    def __init__(self, inverses, scale, shift):
        self.inverses = inverses
        self.scale = float(scale)
        self.shift = float(shift)
        if not isfinite(self.scale) or self.scale <= 0 or not isfinite(self.shift):
            raise ValueError("俯视图比例或原点无效")

    @classmethod
    def from_config(cls, cfg):
        if cfg.get("name") != "Wildtrack" or cfg.get("cameras") != len(CAMERAS):
            raise ValueError("自动定位需要 Wildtrack 的七路标定")
        # The released frames are undistorted. Do not use intrinsic_original.
        intr = Path(cfg["intrinsic_dir"])
        extr = Path(cfg["extrinsic_dir"])
        inverses = []
        for name in CAMERAS:
            try:
                kdata = CalibrationLoader._parse_opencv_matrix(str(intr / f"intr_{name}.xml"))
                pose = CalibrationLoader._parse_opencv_matrix(str(extr / f"extr_{name}.xml"))
                k = kdata["camera_matrix"].reshape(3, 3)
                if np.any(kdata["distortion_coefficients"]) or k[0, 0] <= 0 or k[1, 1] <= 0:
                    raise ValueError("需要去畸变内参")
                rotation = cv2.Rodrigues(pose["rvec"].reshape(3, 1))[0]
                h = k @ np.column_stack((rotation[:, :2], pose["tvec"].reshape(3)))
                if not np.isfinite(h).all():
                    raise ValueError("投影矩阵无效")
                inverse = np.linalg.inv(h)
                if not np.isfinite(inverse).all():
                    raise ValueError("标定无法反投影")
                inverses.append(inverse)
            except (OSError, ValueError, KeyError, SyntaxError, cv2.error, np.linalg.LinAlgError) as exc:
                raise ValueError(f"{name} 标定读取失败，{exc}") from exc
        return cls(inverses, cfg["top_scale"], cfg["top_shift"])

    def project(self, camera, x, y):
        """Zero-based image camera, NOT the original Mask file camera number."""
        if not 0 <= camera < len(self.inverses) or not (isfinite(x) and isfinite(y)):
            return None
        if not (0 <= x <= 1920.02 and 0 <= y <= 1080.02):
            return None
        a, b, inv_depth = self.inverses[camera] @ (x, y, 1.)
        if not isfinite(inv_depth) or inv_depth <= 1e-10:
            return None  # ray above or parallel to ground
        world = float(a / inv_depth), float(b / inv_depth)
        return world if all(map(isfinite, world)) else None

    def to_map(self, x_cm, y_cm):
        return x_cm / self.scale + self.shift, y_cm / self.scale + self.shift


@dataclass(frozen=True)
class Footpoint:
    camera: int  # zero based, in image order
    number: int  # within this camera and this frame only
    pixel: tuple
    score: Optional[float]
    world: Optional[tuple]
    top: Optional[tuple]
    pixel_box: Optional[tuple] = None

    @property
    def status(self):
        if self.world is None:
            return "无法投影"
        if self.top is None:
            return "图外"
        if self.pixel[1] >= 1079:
            return "下沿截断"
        return "图内"

    def description(self):
        prefix = f"C{self.camera+1}  ·  框 {self.number}"
        if self.world is None:
            return f"{prefix}  ·  {self.status}"
        x, y = self.world
        return f"{prefix}  ·  X {x/100:.2f} m    Y {y/100:.2f} m  ·  {self.status}"


def locate_frame(projector, detections, canvas_for, map_size):
    """Preserve rejected and off-map results for inspection without pinning them to a border."""
    counts = [0] * len(projector.inverses)
    rows = []
    for det in detections:
        camera = canvas_for(det.camera) - 1
        if camera not in range(len(counts)):
            raise ValueError(f"检测相机号 {det.camera} 不在标定范围")
        counts[camera] += 1
        pixel = det.foot_pixel
        world = projector.project(camera, *pixel)
        top = None
        if world is not None:
            x, y = projector.to_map(*world)
            if 0 <= x < map_size[0] and 0 <= y < map_size[1]:
                top = x, y
        rows.append(Footpoint(camera, counts[camera], pixel, det.confidence, world, top,
                              getattr(det, "pixel_box", None)))
    return sorted(rows, key=lambda p: p.camera)


def export_frame(path, source, frame, rows):
    with Path(path).open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(["数据集", "帧号", "检测源", "相机", "本图框序号", "置信度",
                         "脚点u_px", "脚点v_px", "地面X_m", "地面Y_m", "俯视x_px", "俯视y_px", "状态"])
        for p in rows:
            world = ["", ""] if p.world is None else [f"{v/100:.4f}" for v in p.world]
            top = ["", ""] if p.top is None else [f"{v:.3f}" for v in p.top]
            writer.writerow(["Wildtrack", frame, source, f"C{p.camera+1}", p.number, p.score,
                             *[f"{v:.3f}" for v in p.pixel], *world, *top, p.status])
