"""Offline YOLO11s 640 + YOLO26s 1280 gap recovery for MultiviewX.

Keep the six-camera occupancy tracks as immutable anchors. A gap prediction
is only a search window. Filling it requires actual, distinct-camera hits,
including a YOLO26s box, calibrated reprojection and crop appearance.
"""
from collections import defaultdict
from dataclasses import dataclass, replace
from math import dist

import numpy as np

from app import reid
from app.detection_eval import read_predictions
from app.ground_consistency import Change, _unit
from app.ground_geometry import _project
from app.ground_reid import pair_view
from app.ground_spec import MULTIVIEWX as SPEC
from app.ground_tracking import Peak, ReIDSample

PRIMARY = "YOLO11s"
HELPER = "YOLO26s"
MIN_SPACE_CM = 50.


@dataclass(frozen=True)
class _Crop:
    camera: int
    pixel_box: tuple
    model: str
    quality: float


@dataclass(frozen=True)
class _Gap:
    left: ReIDSample
    right: ReIDSample
    centers: tuple


def _gaps(tracks):
    """Bracketed gaps only, using centimetres per 0.5 s sample."""
    for path in tracks.paths.values():
        for a, b in zip(path, path[1:]):
            dt = b.frame - a.frame
            if dt not in (2, 3) or not 40. <= dist(a.position, b.position)/dt <= 75.:
                continue
            centers = tuple(tuple((x*(dt-i) + y*i)/dt for x, y in zip(a.position, b.position))
                            for i in range(1, dt))
            if any(dist(xy, p.position) < MIN_SPACE_CM for f, xy in enumerate(centers, a.frame+1)
                   for p in tracks.by_frame[f]):
                continue
            yield _Gap(a, b, centers)


def _overlap(a, b):
    x1, y1, x2, y2 = a
    u1, v1, u2, v2 = b
    area = max(0., min(x2, u2)-max(x1, u1)) * max(0., min(y2, v2)-max(y1, v1))
    return area / ((x2-x1)*(y2-y1) + (u2-u1)*(v2-v1) - area)


def _camera_hits(uv, primary, helper, regular, helper_name="YOLO26s 1280"):
    """Reserve boxes for existing people first, then resolve duplicate crops.

    The two models may give the same person two slightly different boxes.
    A detection claimed by an anchor in either model cannot vote for a gap.
    """
    fixed, pending = [], []
    sources = ((PRIMARY, primary), (helper_name, helper))
    for model, boxes in sources:
        for i, j, q in pair_view(uv[:, :regular], boxes, [False]*regular):
            fixed.append((i, model, tuple(boxes[j][:4]), q))
    n = uv.shape[1] - regular
    if n:
        for model, boxes in sources:
            free = [b for b in boxes if not any(_overlap(b[:4], r[2]) >= .55 for r in fixed)]
            for i, j, q in pair_view(uv[:, regular:], free, [True]*n):
                pending.append((regular+i, model, tuple(free[j][:4]), q))
    used = {}
    for i, model, rect, quality in sorted(fixed+pending, key=lambda hit: -hit[-1]):
        if i in used or any(_overlap(rect, item[1]) >= .55 for item in used.values()):
            continue
        used[i] = model, rect, quality
    return used


def _observations(tracks, gaps, cfg, cancelled, progress, auxiliary=(HELPER, 1280)):
    needed, missing = set(), defaultdict(dict)
    for gap in gaps:
        key = gap.left.track_id
        needed.update(((gap.left.frame, key), (gap.right.frame, key)))
        for f, xy in enumerate(gap.centers, gap.left.frame+1):
            missing[f][key] = xy
            needed.add((f, key))
    frames = sorted({f for f, _ in needed})
    name = f"{auxiliary[0]} {auxiliary[1]}" if auxiliary else "仅主检测器"
    progress(f"正在核对六路检测框   ·   YOLO11s 640   ·   {name}")
    primary = read_predictions(cfg, 640, frames, model=PRIMARY)
    helper = (read_predictions(cfg, auxiliary[1], frames, model=auxiliary[0])
              if auxiliary else defaultdict(list))
    rows = {f: [(p.track_id, p.position) for p in tracks.by_frame[f]]
            + list(missing[f].items()) for f in frames}
    points = np.array([xy for row in rows.values() for _, xy in row], dtype=float)
    heights = np.array(SPEC.heights)
    pixels = _project(cfg, points, heights)
    dx = (_project(cfg, points+[2., 0.], heights)-pixels)/2.
    dy = (_project(cfg, points+[0., 2.], heights)-pixels)/2.
    observations, owners, geometry = defaultdict(list), {}, {}
    visibility = defaultdict(int)
    offset = 0
    for f in frames:
        if cancelled is not None and cancelled.is_set():
            return None
        end = offset+len(rows[f])
        for cam in range(SPEC.cameras):
            uv = pixels[cam, :, offset:end]
            visible = (uv[0, :, 0] >= 0) & (uv[1, :, 0] >= 0)
            for i in range(len(tracks.by_frame[f]), len(rows[f])):
                visibility[f, rows[f][i][0]] += int(visible[i])
            hits = _camera_hits(uv, primary[f, cam], helper[f, cam], len(tracks.by_frame[f]), name)
            seq = 0
            for i, (model, box, quality) in sorted(hits.items()):
                key = rows[f][i][0]
                if (f, key) not in needed:
                    continue
                seq += 1
                crop = _Crop(cam, box, model, quality)
                observations[f].append(crop)
                owners[f, cam, seq] = key, crop
                if key in missing[f]:
                    k = offset+i
                    geometry[f, key, cam] = pixels[cam, :, k], dx[cam, :, k], dy[cam, :, k]
        offset = end
    # Only run the embedding model on actual selected boxes. Key by their
    # own coordinates and order, never the primary detector's box index.
    cache = "dual-11s640-26s1280-v1" if auxiliary == (HELPER, 1280) else f"dual-control-{name}-v1"
    vectors = reid.descriptors(cfg, observations, tuple(range(1, SPEC.cameras+1)),
                               cache, cancelled, progress)
    if vectors is None:
        return None
    hits = defaultdict(list)
    for index, (key, crop) in owners.items():
        vec = vectors.get(index)
        if vec is not None and np.any(vec):
            hits[index[0], key].append((crop, vec))
    return hits, geometry, visibility


def _profile(row):
    return _unit([c.quality*v for c, v in row])


def _fit(xy, views, geometry, f, key):
    """Fit the torso centre x and foot y with a weak motion prior in cm."""
    matrix, residual = [], []
    for crop, _ in views:
        uv, dx, dy = geometry[f, key, crop.camera]
        x1, y1, x2, y2 = crop.pixel_box
        weight = np.sqrt(crop.quality)*150./max(80., y2-y1)
        for plane, axis, observed, factor in ((1, 0, (x1+x2)/2., 1.), (0, 1, y2, .45)):
            jac = np.array([dx[plane, axis], dy[plane, axis]], dtype=float)
            # A finite difference may cross the edge of the native sensor.
            if np.linalg.norm(jac) <= 25.:
                matrix.append(jac * weight * factor)
                residual.append((observed-uv[plane, axis]) * weight * factor)
    if not matrix:
        return None
    m = np.array(matrix)
    if np.linalg.matrix_rank(m) < 2:
        return None
    offset = np.linalg.solve(m.T@m + .035*np.eye(2), m.T@residual)
    return tuple(xy+offset)


def _proposal(gap, obs, store, *, require_helper=True):
    """Accept a whole gap or none. Never use another new point as an anchor."""
    hits, geometry, visibility = obs
    a, b = gap.left, gap.right
    key = a.track_id
    sides = [_profile(hits[p.frame, key]) for p in (a, b)]
    if any(v is None for v in sides) or sides[0] @ sides[1] < .55:
        return []
    reference = _unit(sides)
    added = []
    for f, center in enumerate(gap.centers, a.frame+1):
        views = hits[f, key]
        cameras = {crop.camera for crop, _ in views}
        quality = sum(crop.quality for crop, _ in views)
        if len(cameras) < 2 or quality < .45:
            return []
        if require_helper and all(c.model == PRIMARY for c, _ in views):
            return []
        appearance = _profile(views)
        if appearance is None:
            return []
        similarity = float(np.clip(reference @ appearance, -1., 1.))
        if similarity < .65:
            return []
        fit = _fit(center, views, geometry, f, key)
        if fit is None or dist(center, fit) > 30.:
            return []
        x, y = fit
        xmin, xmax, ymin, ymax = SPEC.bounds
        if not (xmin <= x < xmax and ymin <= y < ymax):
            return []
        # The score remains a probability from the original occupancy map.
        # Detector and appearance scores are distinct pieces of evidence.
        score = float(store.probability(f)[int((y-ymin)//10), int((x-xmin)//10)])
        estimate = tuple(.7*t + .3*z for t, z in zip(center, fit))
        sample = ReIDSample(key, f, Peak(fit, score, f"D{key}"), estimate=estimate,
                            similarity=similarity, recovered=True,
                            view_counts=(visibility[f, key], len(cameras), 0))
        models = "、".join(f"C{c.camera+1} {c.model if c.model != PRIMARY else 'YOLO11s 640'}"
                          for c, _ in views)
        reason = (f"{len(cameras)} 路相机支持，重投影偏差 {dist(center, fit):.1f} cm，"
                  f"外观相似度 {similarity:.2f}。{models}")
        change = Change("fill", reason, " ".join(f"C{j+1}" for j in sorted(cameras)),
                        quality, models)
        added.append((sample, change))
    return added


def _merge(tracks, proposals, suffix):
    """Resolve near-collisions by evidence strength and rebuild both indexes."""
    paths = {k: list(row) for k, row in tracks.paths.items()}
    occupied = {f: [p.position for p in row] for f, row in tracks.by_frame.items()}
    additions = {}
    for group in sorted(proposals, key=lambda g: -min(change.quality for _, change in g)):
        if any(dist(p.position, xy) < MIN_SPACE_CM for p, _ in group for xy in occupied[p.frame]):
            continue
        for sample, change in group:
            paths[sample.track_id].append(sample)
            occupied[sample.frame].append(sample.position)
            additions[sample.frame, sample.track_id] = change
    by_frame = {f: [] for f in tracks.frames}
    for path in paths.values():
        path.sort(key=lambda p: p.frame)
        for i, p in enumerate(path):
            gap = p.frame-path[i-1].frame-1 if i else 0
            if gap != p.gap:
                path[i] = p = replace(p, gap=gap)
            by_frame[p.frame].append(p)
    return replace(tracks, paths=paths, by_frame=by_frame, source=tracks.source+" + "+suffix), additions


def _confirmed_backup(gap, helper, backup, store):
    """Require overlap of both high-resolution detectors in a shared view.

    The second pass still needs two *different* cameras. A YOLO26s crop
    validates the YOLO11s box, but does not increase the camera count.
    """
    group = _proposal(gap, backup, store)
    confirmed = []
    for p, change in group:
        index = p.frame, p.track_id
        shared = sorted(c.camera for c, _ in helper[0][index] for other, _ in backup[0][index]
                        if c.camera == other.camera and c.model == "YOLO26s 1280"
                        and other.model == "YOLO11s 1280"
                        and _overlap(c.pixel_box, other.pixel_box) >= .55)
        if not shared:
            return []
        note = "、".join(f"C{j+1}" for j in shared) + " 由 YOLO26s 1280 同视角确认"
        confirmed.append((p, replace(change, reason=change.reason+"，"+note,
                                      evidence=change.evidence+"，"+note)))
    return confirmed


def dual_tracks(consistent, store, cfg, *, cancelled=None, progress=None):
    """Return the refined copy and per-point evidence, or None on cancellation."""
    return _recover(consistent, store, cfg, (HELPER, 1280), cancelled, progress, cross_check=True)


def _recover(consistent, store, cfg, auxiliary, cancelled=None, progress=None, *, cross_check=False):
    """Only the offline controls vary the auxiliary input or leave it out."""
    if (cfg.get("name") != SPEC.dataset or store.dataset != SPEC.dataset
            or consistent.dataset != SPEC.dataset or not consistent.reid or consistent.step != 1):
        raise ValueError("双模型协同需要 MultiviewX 的多视角校验轨迹")
    if cancelled is not None and cancelled.is_set():
        return None
    progress = progress or (lambda _: None)
    suffix = ("双模型协同 (YOLO11s 640/1280 + YOLO26s 1280)" if cross_check
              else "复核对照 " + (f"{auxiliary[0]} {auxiliary[1]}" if auxiliary else "仅 YOLO11s 640"))
    gaps = list(_gaps(consistent))
    if not gaps:
        return _merge(consistent, [], suffix)
    obs = _observations(consistent, gaps, cfg, cancelled, progress, auxiliary)
    if obs is None or (cancelled is not None and cancelled.is_set()):
        return None
    progress("双模型正在复核遮挡缺口与外观特征")
    proposals = [_proposal(gap, obs, store, require_helper=auxiliary is not None) for gap in gaps]
    if cross_check and not all(proposals):
        # Match the same full candidate pool in both passes so other gaps
        # cannot steal the boxes of an already accepted proposal.
        backup = _observations(consistent, gaps, cfg, cancelled, progress, (PRIMARY, 1280))
        if backup is None or (cancelled is not None and cancelled.is_set()):
            return None
        proposals = [group or _confirmed_backup(gap, obs, backup, store)
                     for gap, group in zip(gaps, proposals)]
    return _merge(consistent, [group for group in proposals if group], suffix)
