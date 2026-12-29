"""Calibration loader: OpenCV XML format → CameraModel conversion."""

import os
import math
import cv2
import numpy as np
from lxml import etree
from app.camera_model import CameraModel


class CalibrationLoader:
    """Load camera calibration from OpenCV XML format (rvec/tvec + camera_matrix)."""

    @staticmethod
    def _parse_opencv_matrix(xml_path: str) -> dict:
        """Parse an OpenCV XML calibration file. Handles both:
        - MultiviewX format: rvec/tvec wrapped in <opencv-matrix> with rows/cols/data
        - Wildtrack format: rvec/tvec as plain text elements (no matrix wrapper)
        """
        tree = etree.parse(xml_path)
        root = tree.getroot()
        result = {}

        for child in root:
            tag = child.tag

            # Check if this is an <opencv-matrix> wrapped element
            type_id = child.get("type_id", "")
            if type_id == "opencv-matrix":
                rows = int(child.findtext("rows", "0"))
                cols = int(child.findtext("cols", "0"))
                data_text = child.findtext("data", "")
                values = [float(x) for x in data_text.strip().split()]
                if len(values) == 0:
                    continue
                if rows == 1 and cols == 1:
                    result[tag] = np.array(values, dtype=np.float64)
                elif rows == 1 or cols == 1:
                    # Vector: flatten to 1D
                    result[tag] = np.array(values, dtype=np.float64).flatten()
                else:
                    result[tag] = np.array(values, dtype=np.float64).reshape(rows, cols)
            else:
                # Plain element (Wildtrack rvec/tvec format)
                # Just parse the text content as space-separated numbers
                text = child.text
                if text:
                    values = [float(x) for x in text.strip().split()]
                    if values:
                        result[tag] = np.array(values, dtype=np.float64)
        return result

    @classmethod
    def load_opencv_xml(cls, extrinsic_dir: str, intrinsic_dir: str,
                        camera_count: int, *, use_fy=False) -> list[CameraModel]:
        """Load OpenCV XML calibrations and return list of CameraModel.

        Scans directories for any matching XML files (extr_*.xml, intr_*.xml)
        and maps them to camera indices by their order in sorted listing.
        """
        # Discover all extrinsic/intrinsic files (sorted by name)
        ext_files = sorted([
            f for f in os.listdir(extrinsic_dir)
            if f.startswith("extr_") and f.endswith(".xml")
        ]) if os.path.isdir(extrinsic_dir) else []

        int_files = sorted([
            f for f in os.listdir(intrinsic_dir)
            if f.startswith("intr_") and f.endswith(".xml")
        ]) if os.path.isdir(intrinsic_dir) else []

        # Pair files: match by suffix (e.g., extr_Camera1.xml ↔ intr_Camera1.xml)
        pairs = []
        for ef in ext_files:
            suffix = ef[5:]  # remove "extr_" prefix → "Camera1.xml" or "CVLab1.xml" etc.
            matching_int = f"intr_{suffix}"
            if matching_int in int_files:
                pairs.append((os.path.join(extrinsic_dir, ef),
                              os.path.join(intrinsic_dir, matching_int)))

        # Pad to camera_count
        while len(pairs) < camera_count:
            pairs.append((None, None))

        cameras = []
        for i, (ext_path, int_path) in enumerate(pairs[:camera_count]):
            cam = CameraModel()
            if not ext_path or not int_path:
                cameras.append(cam)
                continue

            try:
                ext = cls._parse_opencv_matrix(ext_path)
                intr = cls._parse_opencv_matrix(int_path)

                # ── Extrinsic: rvec → rotation matrix, tvec → translation ──
                rvec = ext.get("rvec")
                tvec = ext.get("tvec")

                if rvec is not None and tvec is not None and len(rvec) == 3 and len(tvec) == 3:
                    # Ensure rvec is 3x1 for cv2.Rodrigues
                    rvec_3x1 = rvec.reshape(3, 1).astype(np.float64)
                    rmat, _ = cv2.Rodrigues(rvec_3x1)
                    rx, ry, rz = CalibrationLoader._rotation_matrix_to_euler(rmat)
                    # Handle both 1D and 2D tvec
                    tx = float(tvec.flat[0])
                    ty = float(tvec.flat[1])
                    tz = float(tvec.flat[2])
                    cam.setExtrinsic(tx, ty, tz, float(rx), float(ry), float(rz))

                # ── Intrinsic ──
                cmat = intr.get("camera_matrix")
                dist = intr.get("distortion_coefficients")

                if cmat is not None:
                    focal = float(cmat.flat[0])  # fx
                    # cmat is 3x3: [fx, 0, cx; 0, fy, cy; 0, 0, 1]
                    if cmat.ndim == 2:
                        cx = float(cmat[0, 2])
                        cy = float(cmat[1, 2])
                    else:
                        cx = float(cmat[2])
                        cy = float(cmat[5])
                    sx = 1.0
                    # OpenCV k1 is for normalized coords; scale to pixel coords (k1_px = k1 / f^2)
                    k1_norm = float(dist.flat[0]) if dist is not None and len(dist) > 0 else 0.0
                    kappa1 = k1_norm / (focal * focal) if focal != 0 else 0.0
                    cam.setIntrinsic(focal, kappa1, cx, cy, sx)

                # ── Geometry (image dimensions) ──
                # Default to 1920×1080 for Wildtrack/MultiviewX
                # CameraModel uses a single focal length. Match Wildtrack's fy too.
                dy = focal / float(cmat[1, 1]) if use_fy and cmat is not None else 1.0
                cam.setGeometry(1920, 1080, 1920, 1920, 1.0, 1.0, 1.0, dy)

                cam.internalInit()
                cameras.append(cam)

            except Exception as e:
                print(f"Warning: failed to load calibration for camera {i}: {e}")
                cameras.append(cam)

        return cameras

    @staticmethod
    def _rotation_matrix_to_euler(R: np.ndarray) -> tuple:
        """Convert 3x3 rotation matrix to Euler angles (rx, ry, rz)."""
        # R = Rz(rz) * Ry(ry) * Rx(rx)
        sy = math.sqrt(R[0, 0] ** 2 + R[1, 0] ** 2)
        singular = sy < 1e-6
        if not singular:
            rx = math.atan2(R[2, 1], R[2, 2])
            ry = math.atan2(-R[2, 0], sy)
            rz = math.atan2(R[1, 0], R[0, 0])
        else:
            rx = math.atan2(-R[1, 2], R[1, 1])
            ry = math.atan2(-R[2, 0], sy)
            rz = 0
        return rx, ry, rz
