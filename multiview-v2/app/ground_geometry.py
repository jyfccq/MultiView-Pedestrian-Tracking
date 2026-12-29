"""Wildtrack and MultiviewX projection in centimetres and native image pixels."""
from pathlib import Path
from xml.etree import ElementTree

import cv2
import numpy as np
from app.ground_spec import spec_for

# Keep the training environment independent of the desktop application's lxml.
CAMERAS = ("CVLab1", "CVLab2", "CVLab3", "CVLab4", "IDIAP1", "IDIAP2", "IDIAP3")
MX_CAMERAS = tuple(f"Camera{i}" for i in range(1, 7))


def _values(root, tag):
    text = root.findtext(tag + "/data") or root.findtext(tag)
    if not text or not text.strip():
        raise ValueError(f"缺少 {tag}")
    return np.asarray(text.split(), dtype=np.float64)


def _cameras(cfg):
    names = {"Wildtrack": CAMERAS, "MultiviewX": MX_CAMERAS}.get(cfg.get("name"))
    if not names or cfg.get("cameras") != len(names):
        raise ValueError("地面特征融合需要 Wildtrack 七路或 MultiviewX 六路标定")
    return names


def _camera(cfg, name):
    """Return intrinsics, distortion and a front-positive world-to-camera transform."""
    intr = Path(cfg["intrinsic_dir"])
    extr = Path(cfg["extrinsic_dir"])
    try:
        data = ElementTree.parse(intr / f"intr_{name}.xml")
        pose = ElementTree.parse(extr / f"extr_{name}.xml")
        k = _values(data, "camera_matrix").reshape(3, 3)
        d = _values(data, "distortion_coefficients")
        if (not np.isfinite(k).all() or min(k[0, 0], k[1, 1]) <= 0 or
                not np.isfinite(d).all() or d.size != 5):
            raise ValueError("内参或畸变系数无效")
        rotation = cv2.Rodrigues(_values(pose, "rvec").reshape(3, 1))[0]
        translation = _values(pose, "tvec").reshape(3)
        if cfg["name"] == "MultiviewX":
            # The synthetic cameras look down -Z. Negate all three components
            # together so pixel ratios are preserved, and convert metres to cm.
            transform = -np.column_stack((rotation, 100. * translation))
        else:
            if np.any(d):
                raise ValueError("需要去畸变内参 intrinsic_zero")
            transform = np.column_stack((rotation, translation))
        if not np.isfinite(transform).all():
            raise ValueError("投影矩阵无效")
    except (OSError, ValueError, ElementTree.ParseError, cv2.error) as exc:
        raise ValueError(f"{name} 标定读取失败，{exc}") from exc
    return k, d, transform


def _matrices(cfg):
    """Linear projection to undistorted pixels only."""
    for name in _cameras(cfg):
        k, _, transform = _camera(cfg, name)
        yield k @ transform


def inverse_ground(cfg, cam, xy):
    """Back-project N native image points to z=0 in cm. Invalid rays return NaNs."""
    names = _cameras(cfg)
    if not 0 <= cam < len(names):
        raise ValueError("相机编号超出范围")
    pixels = np.asarray(xy, dtype=np.float64)
    if pixels.shape == (0,):
        pixels = pixels.reshape(0, 2)
    if pixels.ndim != 2 or pixels.shape[1] != 2 or not np.isfinite(pixels).all():
        raise ValueError("像素坐标需要 N×2 有限数值")
    if not len(pixels):
        return pixels.copy()
    k, d, transform = _camera(cfg, names[cam])
    # OpenCV 5 merged undistortPointsIter into undistortPoints.
    undistort = getattr(cv2, "undistortPointsIter", cv2.undistortPoints)
    rays = undistort(
        np.ascontiguousarray(pixels).reshape(-1, 1, 2), k, d, R=None, P=None,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 25, 1.e-8)).reshape(-1, 2)
    inv = np.linalg.inv(transform[:, [0, 1, 3]])
    world = rays @ inv[:, :2].T + inv[:, 2]
    return np.divide(world[:, :2], world[:, 2:], out=np.full_like(pixels, np.nan),
                     where=world[:, 2:] > 1.e-10)


def _project(cfg, xy, heights):
    """Project all heights together, keeping invalid samples far outside the image."""
    if not np.isfinite(xy).all() or not np.isfinite(heights).all():
        raise ValueError("世界坐标和高度必须是有限数值")
    names = _cameras(cfg)
    pixels = np.full((len(names), len(heights), len(xy), 2), -10000., np.float32)
    for camera, name in enumerate(names):
        k, d, transform = _camera(cfg, name)
        # Keep Wildtrack's original matrix multiplication order. MultiviewX
        # has non-zero lens distortion, especially in C4.
        distorted = np.any(d)
        matrix = transform if distorted else k @ transform
        base = (matrix[:, :2] @ xy.T) + matrix[:, 3:4]
        uvw = base[None, :, :] + heights[:, None, None] * matrix[None, :, 2:3]
        depth = uvw[:, 2, :]
        front = depth > 1e-10
        uv = uvw[:, :2, :].transpose(0, 2, 1)
        np.divide(uv, depth[..., None], out=uv, where=front[..., None])
        if distorted:
            # Limit normalized coordinates before the radial polynomial to
            # exclude rays far beyond the sensor, including near-zero depths.
            front &= (np.abs(uv) < 2.).all(axis=2)
            if np.any(front):
                points = np.column_stack((uv[front], np.ones(front.sum())))
                uv[front] = cv2.projectPoints(points, np.zeros(3), np.zeros(3), k, d)[0].reshape(-1, 2)
        inside = front & (uv >= 0).all(axis=2) & (uv < (1920, 1080)).all(axis=2)
        pixels[camera][inside] = uv[inside]
    return pixels


def project_points(cfg, xy, height=0.0):
    """Return [cameras, N, 2] float32 (u,v) at height in cm."""
    xy = np.asarray(xy, dtype=np.float64)
    if xy.shape == (0,):
        xy = xy.reshape(0, 2)
    if xy.ndim != 2 or xy.shape[1] != 2:
        raise ValueError("地面坐标需要 N×2 的 (x, y) 数组")
    return _project(cfg, xy, np.array([float(height)]))[:, 0]


def projection(cfg, heights=None):
    """[cameras, heights, rows, cols, 2] pixels for 10 cm cell centres."""
    spec = spec_for(cfg.get("name"))
    if heights is None:
        heights = spec.heights
    heights = np.asarray(heights, dtype=np.float64)
    if heights.ndim != 1 or not heights.size:
        raise ValueError("请指定一组采样高度")
    rows, cols = spec.shape
    x0, y0 = spec.origin
    row, col = np.indices((rows, cols), dtype=np.float64)
    xy = np.column_stack((x0 + 10. * col.ravel(), y0 + 10. * row.ravel()))
    return _project(cfg, xy, heights).reshape(len(_cameras(cfg)), len(heights), rows, cols, 2)


def box_feet(cfg, boxes, frames):
    """Back-project YOLO bottom centres once per camera in frame and box order."""
    output = {}
    for cam in range(cfg["cameras"]):
        pixels = [((x1+x2)*.5,y2) for f in frames for x1,_,x2,y2,_ in boxes[f,cam]]
        world = inverse_ground(cfg,cam,pixels)
        offset = 0
        for f in frames:
            n = len(boxes[f,cam])
            output[f,cam] = world[offset:offset+n]
            offset += n
    return output
