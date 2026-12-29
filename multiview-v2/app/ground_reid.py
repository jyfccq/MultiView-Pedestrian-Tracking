"""Associate ground peaks with measured YOLO boxes and local ReID crops."""
from collections import defaultdict

import numpy as np
from scipy.optimize import linear_sum_assignment

from app import reid
from app.detection_eval import read_predictions
from app.ground_geometry import _project
from app.ground_spec import spec_for
from app.mask_loader import MaskLoader


def pair_view(uv, boxes, weak):
    """Assign each view's boxes once, giving priority to regular occupancy peaks.

    uv contains foot, torso and head projections. Errors use pixel scale relative
    to each box so that close and distant walkers have comparable costs.
    """
    if not len(boxes) or not uv.shape[1]:
        return []
    foot, mid, head = uv
    visible = (foot[:, 0] >= 0) & (mid[:, 0] >= 0)
    full = head[:, 0] >= 0
    height = np.where(full, foot[:, 1]-head[:, 1], (foot[:, 1]-mid[:, 1])*1.9)
    x1, y1, x2, y2, conf = np.asarray(boxes, dtype=float).T
    h, w = y2-y1, x2-x1
    x = (x1+x2)*.5
    dx = (mid[:, 0, None]-x)/np.maximum(w, h*.22)
    bottom = (foot[:, 1, None]-y2)/h
    top = np.where(full[:, None], (head[:, 1, None]-y1)/h, 0.)
    scale = height[:, None]/h
    ok = (visible[:, None] & (np.abs(dx) < .65) & (np.abs(bottom) < .24)
          & (np.abs(top) < .32) & (scale > .55) & (scale < 1.65)
          & (h >= 32) & (w >= 8))
    error = (dx/.45)**2 + (bottom/.15)**2 + (top/.24)**2
    cost = error + (1.-conf)*.45 + np.asarray(weak)[:, None]*1.25
    cost[~ok] = 1.e6
    n = len(foot)
    rows, cols = linear_sum_assignment(np.column_stack([cost, np.full((n, n), 4.)]))
    pairs = []
    for i, j in zip(rows, cols):
        if j < len(boxes):
            q = conf[j] * np.exp(-.55*error[i, j]) * min(1., h[j]/130.)
            if q >= .075:
                pairs.append((int(i), int(j), float(q)))
    return pairs


def _view_counts(uv, detections, paired):
    """Count usable, matched and possibly occluded views of a weak peak.

    Only unpaired views can be considered blocked. A foreground box must cover
    the projected torso or feet and extend below the predicted foot. This is
    a 2D occlusion cue, not a depth measurement.
    """
    visible = blocked = 0
    for cam, (foot, mid, _) in enumerate(uv):
        if min(foot[0], mid[0]) < 0:
            continue
        visible += 1
        if cam in paired:
            continue
        for x1, y1, x2, y2, conf in detections[cam]:
            if conf < .25 or y2 <= foot[1] + .05*(y2-y1):
                continue
            if any(x1 <= x <= x2 and y1 <= y <= y2 for x, y in (mid, foot)):
                blocked += 1
                break
    return visible, len(paired), blocked


def view_inputs(cfg, frames, cancelled, progress):
    """Return box coordinates and cached crop embeddings in the same camera order."""
    source = next(s for s in cfg['detection_sources'] if s['label'] == 'YOLO 640')
    spec = spec_for(cfg['name'])
    progress(f"正在核对 {spec.cameras} 路 YOLO 640 检测框")
    boxes = read_predictions(cfg, 640, frames)
    loader = MaskLoader()
    loader.load_terrace(source['file'], is_yolo=True)
    observations = {f: tuple(loader.get_detections(f)) for f in frames}
    mapping = tuple(range(1, spec.cameras+1))
    vectors = reid.descriptors(cfg, observations, mapping, source['label'], cancelled, progress)
    return boxes, vectors


def extract_looks(cfg, groups, cutoff, cancelled=None, progress=None, *, view_counts=None):
    """Use the original 640 model's box order and the existing checked cache."""
    progress = progress or (lambda _: None)
    frames = sorted(groups)
    spec = spec_for(cfg['name'])
    boxes, vectors = view_inputs(cfg, frames, cancelled, progress)
    if vectors is None:
        return None
    points = np.array([g.world for f in frames for g in groups[f]], dtype=float).reshape(-1, 2)
    pixels = _project(cfg, points, np.array(spec.heights))
    offset, looks = 0, {}
    for k, f in enumerate(frames):
        if cancelled is not None and cancelled.is_set():
            return None
        if k % 40 == 0:
            progress(f"正在匹配地面坐标与相机画面   {k} / {len(frames)}")
        items = groups[f]
        weak = [g.score < cutoff for g in items]
        selected = defaultdict(list)
        paired = defaultdict(set)
        cameras = [boxes[f, cam] for cam in range(spec.cameras)]
        for cam in range(spec.cameras):
            uv = pixels[cam, :, offset:offset+len(items)]
            for i, j, quality in pair_view(uv, cameras[cam], weak):
                if weak[i]:
                    paired[i].add(cam)
                vector = vectors.get((f, cam, j+1))
                if vector is not None and vector.any():
                    selected[i].append((quality, vector))
        for i, choices in selected.items():
            mean = sum(weight*v for weight, v in choices)
            norm = np.linalg.norm(mean)
            if norm > 1.e-6:
                looks[f, items[i].label] = np.asarray(mean/norm, dtype=np.float32)
                if view_counts is not None and weak[i]:
                    view_counts[f, items[i].label] = _view_counts(pixels[:, :, offset+i], cameras, paired[i])
        offset += len(items)
    if not looks and len(points):
        raise ValueError("未匹配到有效的多视角外观特征，请检查相机标定和 YOLO 640 检测框。")
    progress("正在用外观与运动信息关联轨迹")
    return looks


# On the validation segment this tied for fewest switches and fragments, with
# fewer changed IDs after a gap than the two heavier weights (170 and 230).
APPEARANCE_WEIGHT = 100.
RECOVERY_COSINE = .55
RECOVERY_RADIUS_CM = 45.


def adjust_costs(tracks, peaks, frame, looks, cost, allowed, long_gap):
    """No descriptor keeps the usual motion cost. Long gaps need strong evidence."""
    known = [(i, t.profile) for i, t in enumerate(tracks) if t.profile is not None]
    visible = [(i, looks[frame, p.label]) for i, p in enumerate(peaks) if (frame, p.label) in looks]
    similarity = np.full_like(cost, .50)
    if known and visible:
        rows, a = zip(*known)
        cols, b = zip(*visible)
        dots = np.einsum('ik,jk->ij', np.asarray(a), np.asarray(b))
        similarity[np.ix_(rows, cols)] = np.clip(dots, -1., 1.)
    allowed &= ~long_gap | (similarity >= reid.RECOVERY_SIMILARITY)
    cost += APPEARANCE_WEIGHT * (.50-similarity)


def recover_gaps(result, groups, threshold, looks, *, view_counts=None):
    """Recover only measured lower peaks between two confirmed hits.

    The line between endpoints is a search prior, never a measurement. Keep the
    other (strong) track positions and identities fixed for an auditable comparison.
    """
    from dataclasses import replace
    from app.ground_tracking import ReIDSample

    requests = defaultdict(list)
    for key, path in result.paths.items():
        for left, right in zip(path, path[1:]):
            if not right.gap:
                continue
            a = looks.get((left.frame, left.group.label))
            b = looks.get((right.frame, right.group.label))
            if a is None or b is None or a @ b < .45:
                continue
            profile = a+b
            profile = profile/np.linalg.norm(profile)
            for f in range(left.frame+result.step, right.frame, result.step):
                alpha = (f-left.frame)/(right.frame-left.frame)
                target = (1-alpha)*np.asarray(left.position) + alpha*np.asarray(right.position)
                requests[f].append((key, target, profile))

    additions = defaultdict(list)
    for f, rows in requests.items():
        weak = [p for p in groups[f] if p.score < threshold and (f, p.label) in looks]
        if not weak:
            continue
        ids, target, profiles = zip(*rows)
        xy = np.asarray([p.world for p in weak])
        distance = np.linalg.norm(np.array(target)[:, None] - xy, axis=2)
        descriptors = np.array([looks[f, p.label] for p in weak])
        cosine = np.clip(np.asarray(profiles) @ descriptors.T, -1., 1.)
        cost = distance + 80.*(1.-cosine)
        cost[(distance > RECOVERY_RADIUS_CM) | (cosine < RECOVERY_COSINE)] = 1.e6
        ixs, jxs = linear_sum_assignment(cost)
        for i, j in zip(ixs, jxs):
            if cost[i, j] < 1.e6:
                evidence = (view_counts or {}).get((f, weak[j].label), (0, 0, 0))
                additions[ids[i]].append(ReIDSample(ids[i], f, weak[j], similarity=float(cosine[i, j]),
                                                    recovered=True, view_counts=evidence))
    for key, extra in additions.items():
        path = sorted(result.paths[key]+extra, key=lambda sample: sample.frame)
        result.paths[key] = [replace(s, gap=(s.frame-path[i-1].frame)//result.step-1 if i else 0)
                             for i, s in enumerate(path)]
    if additions:
        result.by_frame = {f: [] for f in result.frames}
        for path in result.paths.values():
            for point in path:
                result.by_frame[point.frame].append(point)
