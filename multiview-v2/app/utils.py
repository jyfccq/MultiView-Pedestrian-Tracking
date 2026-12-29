"""Utility functions."""

import os
import numpy as np
import cv2


def imread_safe(path: str, flags: int = 1) -> np.ndarray:
    """Safe imread that handles non-ASCII paths via imdecode."""
    try:
        with open(path, "rb") as f:
            data = f.read()
        return cv2.imdecode(np.frombuffer(data, dtype=np.uint8), flags)
    except Exception:
        return None


def imwrite_safe(path: str, img: np.ndarray, ext: str = ".bmp") -> bool:
    """Safe imwrite that handles non-ASCII paths via imencode."""
    try:
        ret, buf = cv2.imencode(ext, img)
        if ret:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            buf.tofile(path)
            return True
        return False
    except Exception:
        return False


def bgr_to_qimage(img: np.ndarray):
    """Convert OpenCV BGR image to QImage."""
    from PyQt5.QtGui import QImage
    if img is None or img.size == 0:
        return QImage()
    if img.ndim == 3:
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    elif img.ndim == 2:
        rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    else:
        return QImage()
    h, w = rgb.shape[:2]
    return QImage(rgb.data, w, h, rgb.strides[0], QImage.Format_RGB888)
