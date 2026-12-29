"""Multi-camera ground detection. All coordinates and distances are in cm."""
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

from app.ground_spec import spec_for, WILDTRACK
from app.ground_geometry import box_feet
from app.auto_location import Footpoint, GroundProjector
from app.detection_eval import read_predictions
from app.fusion import fuse_points

FRAMES = WILDTRACK.frames  # No ground truth for the 401st image at frame 2000.


def _frame_number(frame, dataset="Wildtrack"):
    valid = spec_for(dataset).frames
    if (isinstance(frame, bool) or not isinstance(frame, (int, np.integer))
            or int(frame) not in valid):
        raise ValueError(f"{dataset} 标注帧号应为 {valid[0]}, {valid[1]}, …, {valid[-1]}，收到 {frame!r}")
    return int(frame)


def ground_truth(cfg, frame):
    """Read every person, including duplicate ground cells and occluded people."""
    spec = spec_for(cfg.get('name'))
    frame = _frame_number(frame, spec.dataset)
    digits = spec.annotation_digits if spec.dataset == 'MultiviewX' else cfg['frame_digits']
    path = Path(cfg["annotation_dir"]) / f"{frame:0{digits}d}.json"
    people = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(people, list):
        raise ValueError(f"{path.name} 应为行人标注列表")
    xy = []
    for i, person in enumerate(people):
        if not isinstance(person, dict) or "positionID" not in person:
            raise ValueError(f"{path.name} 第 {i+1} 人缺少 positionID")
        xy.append(spec.position_cm(person["positionID"]))
    return np.asarray(xy, dtype=float).reshape(-1, 2)


def baseline(cfg, frames, size=640, min_views=2):
    """Apply the existing geometric association to all 0.15 YOLO11s detections.

    As in the viewer, fuse before filtering group centres to the target region.
    Never load annotations or 2D truth assignments here.
    """
    spec = spec_for(cfg.get("name", "Wildtrack"))
    frames = [_frame_number(f, spec.dataset) for f in frames]
    if len(set(frames)) != len(frames):
        raise ValueError("基线评估帧号重复")
    projector = GroundProjector.from_config(cfg) if spec is WILDTRACK else None
    xmin, xmax, ymin, ymax = spec.bounds
    if not 1 <= min_views <= cfg["cameras"]:
        raise ValueError("最少视角数超出范围")
    boxes = read_predictions(cfg, size, frames, model="YOLO11s")
    feet = box_feet(cfg, boxes, frames) if projector is None else None
    result = {}
    for frame in frames:
        points = []
        for cam in range(cfg["cameras"]):
            for i, (left, _, right, bottom, score) in enumerate(boxes[frame, cam], 1):
                pixel = ((left + right) / 2, bottom)
                if feet is not None:
                    world = tuple(feet[frame,cam][i-1])
                    if not np.isfinite(world).all():
                        continue
                else:
                    world = projector.project(cam, *pixel)
                points.append(Footpoint(cam, i, pixel, score, world, None))
        groups = fuse_points(points, radius_cm=100)
        centres = [g.world for g in groups if len(g.members) >= min_views
                   and xmin <= g.world[0] < xmax and ymin <= g.world[1] < ymax]
        result[frame] = np.asarray(centres, dtype=float).reshape(-1, 2)
    return result


def _refine(centre, left, right):
    """Vertex of the 1D quadratic fitted to three neighbouring values."""
    curvature = 2 * centre - left - right
    offset = np.divide(right - left, 2 * curvature, out=np.zeros_like(centre),
                       where=curvature > 0)
    return np.clip(offset, -.5, .5)


def peaks(prob, threshold, nms_cm=50, *, dataset="Wildtrack"):
    """Return [x, y, score] in descending score order on a 10 cm cell grid."""
    spec = spec_for(dataset)
    p = np.asarray(prob, dtype=float)
    if (p.shape != spec.shape or not np.isfinite(p).all()
            or p.min() < 0 or p.max() > 1):
        raise ValueError(f"地面概率图应为 {spec.shape}，取值在 [0, 1] 内")
    if not 0 <= threshold <= 1 or not np.isfinite(nms_cm) or nms_cm < 0:
        raise ValueError("检测阈值或抑制距离无效")
    maxima = (p > 0) & (p >= threshold) & (p == cv2.dilate(p, None))
    rows, cols = np.nonzero(maxima)
    if not len(rows):
        return np.empty((0, 3))

    # Select one actual maximum nearest the centre of each flat plateau.
    n, labels, _, centres = cv2.connectedComponentsWithStats(maxima.astype(np.uint8))
    if n - 1 < len(rows):
        ids = labels[rows, cols]
        d2 = (cols - centres[ids, 0])**2 + (rows - centres[ids, 1])**2
        order = np.lexsort((d2, ids))
        keep = order[np.r_[True, np.diff(ids[order]) != 0]]
        rows, cols = rows[keep], cols[keep]

    scores = p[rows, cols]
    dx = _refine(scores, p[rows, cols - 1], p[rows, (cols + 1) % p.shape[1]])
    dy = _refine(scores, p[rows - 1, cols], p[(rows + 1) % p.shape[0], cols])
    dx[(cols == 0) | (cols == p.shape[1] - 1)] = 0
    dy[(rows == 0) | (rows == p.shape[0] - 1)] = 0
    candidates = np.column_stack((spec.origin[0] + 10 * (cols + dx), spec.origin[1] + 10 * (rows + dy), scores))
    tree = cKDTree(candidates[:, :2])
    suppressed = np.zeros(len(candidates), dtype=bool)
    selected = []
    for i in np.argsort(-scores, kind="stable"):
        if not suppressed[i]:
            selected.append(i)
            suppressed[tree.query_ball_point(candidates[i, :2], nms_cm)] = True
    return candidates[selected]


def _xy(points):
    arr = np.asarray(points, dtype=float)
    if arr.shape == (0,):
        return arr.reshape(0, 2)
    if arr.ndim != 2 or arr.shape[1] not in (2, 3) or not np.isfinite(arr).all():
        raise ValueError("地面点应为 N×2 或 N×3 的有限数值")
    return arr[:, :2]


def match(pred, gt, radius=50):
    """Maximum-cardinality assignment, then minimum total in-radius distance."""
    if not np.isfinite(radius) or radius < 0:
        raise ValueError("匹配半径无效")
    distances = cdist(_xy(pred), _xy(gt))
    # Any extra invalid edge costs more than all valid edges combined.
    penalty = (min(distances.shape) + 1) * (radius + 1.)
    rows, cols = linear_sum_assignment(np.where(distances <= radius, distances, penalty))
    return [(int(i), int(j), float(distances[i, j])) for i, j in zip(rows, cols)
            if distances[i, j] <= radius]


def metrics(list_of_pred_arrays, list_of_gt_arrays, radius=50):
    """Micro detection rates, mean matched distance, and frame-wise count MAE.

    Rates are fractions (MODA can be negative). Empty denominators yield zero.
    """
    preds, truths = list(list_of_pred_arrays), list(list_of_gt_arrays)
    if len(preds) != len(truths) or not preds:
        raise ValueError("需要数量相同且非空的预测帧和标注帧")
    tp = fp = fn = count_error = 0
    total_distance = 0.
    for pred, gt in zip(preds, truths):
        pairs = match(pred, gt, radius)
        tp += len(pairs)
        fp += len(pred) - len(pairs)
        fn += len(gt) - len(pairs)
        count_error += abs(len(pred) - len(gt))
        total_distance += sum(d for _, _, d in pairs)
    return dict(tp=tp, fp=fp, fn=fn,
                precision=tp / (tp + fp) if tp + fp else 0.,
                recall=tp / (tp + fn) if tp + fn else 0.,
                f1=2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.,
                moda=1 - (fp + fn) / (tp + fn) if tp + fn else 0.,
                mean_cm=total_distance / tp if tp else 0.,
                mae=count_error / len(preds))
