"""Track synchronized Wildtrack groups, optionally with ReID. No annotation input."""
import csv
from dataclasses import dataclass
from math import dist
from pathlib import Path
from typing import Optional

import numpy as np

from app.auto_location import locate_frame
from app.fusion import Group, fuse_points

MAX_MISSED = 2
REID_MAX_MISSED = 5
MAX_CORRECTION_CM = 40.


@dataclass(frozen=True)
class Sample:
    track_id: int
    frame: int
    group: Group
    gap: int = 0  # missing samples since the previous actual observation
    estimate: Optional[tuple] = None
    similarity: Optional[float] = None

    @property
    def world(self):
        """Original fused measurement in centimetres, retained for audit/export."""
        return self.group.world

    @property
    def position(self):
        """Offline trajectory position, defined only at real observations."""
        return self.world if self.estimate is None else self.estimate

    @property
    def label(self):
        return f"T{self.track_id:03d}"

    def description(self):
        x, y = self.position
        return (f"{self.label}   ·   第 {self.frame} 帧   ·   {self.group.cameras}\n"
                f"跟踪位置  X {x/100:.2f} m    Y {y/100:.2f} m\n"
                f"原始观测  X {self.world[0]/100:.2f} m    Y {self.world[1]/100:.2f} m")


@dataclass
class TrackResult:
    source: str
    radius_cm: float
    frames: tuple
    step: int
    by_frame: dict
    paths: dict
    reid: bool = False
    dataset: str = "Wildtrack"

    def trail(self, sample, length=None):
        start = self.frames[0] if length is None else sample.frame - (length-1)*self.step
        return [p for p in self.paths[sample.track_id] if start <= p.frame <= sample.frame]


class _Track:
    """Constant-velocity predictor, with raw observations kept for drawing and export."""
    def __init__(self, frame, group, profile=None):
        self.profile = profile
        self.similarities = {}
        self.hits = [(frame, group, 0)]
        self.pos = np.asarray(group.world, dtype=float)
        self.velocity = np.zeros(2)
        self.camera_bits = _cameras(group)

    def update(self, frame, group, dt):
        z = np.asarray(group.world, dtype=float)
        prior = self.pos + dt*self.velocity
        innovation = z - prior
        # More weight on a multi-view observation than a single-camera recovery.
        alpha = .70 if group.multi else .54
        beta = .80 if len(self.hits) == 1 else (.34 if group.multi else .18)
        self.pos = prior + alpha*innovation
        self.velocity += (beta/dt)*innovation
        self.camera_bits = _cameras(group)
        self.hits.append((frame, group, dt-1))


def _cameras(group):
    return sum(1 << int(p.camera) for p in group.members)


def _associate(tracks, groups, frame, step, looks=None):
    """Minimum-cost one-to-one assignment with explicit options to skip a match."""
    if not tracks or not groups:
        return []
    from scipy.optimize import linear_sum_assignment

    dt = np.array([(frame-t.hits[-1][0])//step for t in tracks])[:, None]
    positions = np.array([t.pos for t in tracks])
    predicted = positions + dt*np.array([t.velocity for t in tracks])
    xy = np.array([g.world for g in groups])
    def distance(points):
        return np.hypot(points[:, 0, None]-xy[:, 0], points[:, 1, None]-xy[:, 1])

    error = distance(predicted)
    shift = distance(positions)
    shared = (np.array([t.camera_bits for t in tracks])[:, None] &
              np.array([_cameras(g) for g in groups])) != 0
    single = np.array([not g.multi for g in groups])[None, :]
    tentative = np.array([len(t.hits) == 1 for t in tracks])[:, None]
    # Distances and speeds use cm and dataset steps (5 raw frame numbers).
    gate = np.where(tentative, 145., 105. + 38.*(dt-1))
    gate = np.where(single, np.minimum(gate, 90. + 15.*(dt-1)), gate)
    allowed = (error <= gate) & (shift <= 155.*dt) & (~single | shared)
    # Four observation slots, zero for missing history. Cap the per-hit support
    # so even a seven-view group cannot override the distance and speed gates.
    support = np.array([sum(min(4, len(g.members)) for _, g, _ in t.hits[-4:])/4
                        for t in tracks])[:, None]
    evidence = np.array([min(4, len(g.members)) for g in groups])[None, :]
    cost = (.95*error + .05*shift + 35.*single + 10.*(~shared) + 15.*(dt-1)
            + 5.*tentative - 8.*(support-2.)*(evidence-1.))
    if looks is not None:
        from app.reid import apply_appearance
        apply_appearance(tracks, groups, frame, looks, cost, allowed, dt > MAX_MISSED+1)
    cost[~allowed] = 1.e6
    # One dummy column per track permits misses even in equally sized sets.
    skip = np.full((len(tracks), len(tracks)), 125.)
    rows, columns = linear_sum_assignment(np.column_stack((cost, skip)))
    return [(int(i), int(j)) for i, j in zip(rows, columns) if j < len(groups)]


def _positions(hits, step):
    """Fit a smooth velocity curve to measured points, without filling gaps.

    Minimize weighted squared displacement plus 5 times squared changes in
    velocity per sample. Time intervals include misses. Each penalty touches
    three consecutive measurements, so the system has just three lower bands.
    """
    if len(hits) < 3:
        return [g.world for _, g, _ in hits]
    from scipy.linalg import solveh_banded

    xy = np.asarray([g.world for _, g, _ in hits], dtype=float)
    weight = np.array([1. if g.multi else .65 for _, g, _ in hits])
    dt = np.diff([f for f, _, _ in hits])/step
    left, right = 1./dt[:-1], 1./dt[1:]
    middle = -(left+right)
    penalty = 5. * 2./(dt[:-1]+dt[1:])
    band = np.zeros((3, len(hits)))
    band[0] = weight
    band[0, :-2] += penalty*left*left
    band[0, 1:-1] += penalty*middle*middle
    band[0, 2:] += penalty*right*right
    band[1, :-2] += penalty*left*middle
    band[1, 1:-1] += penalty*middle*right
    band[2, :-2] += penalty*left*right
    fitted = solveh_banded(band, xy*weight[:, None], lower=True)
    offset = fitted-xy
    length = np.hypot(offset[:, 0], offset[:, 1])
    bounded = xy + offset*(MAX_CORRECTION_CM/np.maximum(MAX_CORRECTION_CM, length))[:, None]
    # The convex map extent containing the input must also contain the output.
    return list(map(tuple, np.clip(bounded, xy.min(axis=0), xy.max(axis=0))))


def track_sequence(frames, grouped, step, source, radius_cm, cancelled=None, looks=None,
                   *, associate=_associate, sample_type=Sample):
    """Offline confirmation after two hits. A single view can continue a track."""
    frames = tuple(frames)
    if (not frames or step <= 0 or any(b <= a or (b-a) % step for a, b in zip(frames, frames[1:]))):
        raise ValueError("帧序列必须按采样间隔递增")
    if looks is not None:
        from app.reid import blend
    retention = REID_MAX_MISSED if looks is not None else MAX_MISSED
    active, created = [], []
    for frame in frames:
        if cancelled is not None and cancelled.is_set():
            return None
        groups = grouped[frame]
        active = [t for t in active if (frame-t.hits[-1][0])//step <=
                  (1 if len(t.hits) == 1 else retention+1)]
        # A new candidate cannot take an established track's best detection.
        # Split before updating so each track participates in exactly one pass.
        confirmed = [t for t in active if len(t.hits) > 1]
        tentative = [t for t in active if len(t.hits) == 1]
        pools = (confirmed, tentative)
        if looks is not None:
            # Try longer occlusions only on observations left by recent tracks.
            limit = (MAX_MISSED+1)*step
            recent = [t for t in confirmed if frame-t.hits[-1][0] <= limit]
            lost = [t for t in confirmed if frame-t.hits[-1][0] > limit]
            pools = (recent, lost, tentative)
        for pool in pools:
            taken = set()
            for i, j in associate(pool, groups, frame, step, looks):
                t = pool[i]
                t.update(frame, groups[j], (frame-t.hits[-1][0])//step)
                if looks is not None:
                    feature = looks.get((frame, groups[j].label))
                    if t.profile is not None and feature is not None:
                        t.similarities[frame] = float(np.clip(t.profile @ feature, -1., 1.))
                    t.profile = blend(t.profile, feature)
                taken.add(j)
            groups = [g for j, g in enumerate(groups) if j not in taken]
        for group in groups:
            if group.multi:
                t = _Track(frame, group, looks.get((frame, group.label)) if looks is not None else None)
                active.append(t)
                created.append(t)
    paths = {}
    by_frame = {f: [] for f in frames}
    for t in created:
        if cancelled is not None and cancelled.is_set():
            return None
        if len(t.hits) < 2:
            continue
        key = len(paths)+1
        paths[key] = [sample_type(key, frame, g, gap, estimate, t.similarities.get(frame))
                      for (frame, g, gap), estimate in zip(t.hits, _positions(t.hits, step))]
        for p in paths[key]:
            by_frame[p.frame].append(p)
    return TrackResult(source, radius_cm, frames, step, by_frame, paths, reid=looks is not None)


def build_tracks(projector, observations, camera_map, step, source, radius_cm, cancelled=None,
                 reid_config=None, progress=None):
    """Use every view even if the user has focused an individual camera."""
    groups = {}
    for frame, detections in observations.items():
        if cancelled is not None and cancelled.is_set():
            return None
        points = locate_frame(projector, detections, camera_map.__getitem__, (1000, 1000))
        candidates = fuse_points(points, radius_cm)
        # Off-map intersections near the horizon can be hundreds of km away.
        groups[frame] = [g for g in candidates if all(0 <= v < 1000 for v in projector.to_map(*g.world))]
    looks = None
    if reid_config is not None:
        from app.reid import descriptors, group_features
        vectors = descriptors(reid_config, observations, camera_map, source, cancelled, progress)
        if vectors is None:
            return None
        looks = group_features(groups, vectors)
        if not looks:
            raise ValueError("没有可用于 ReID 的有效行人图像，请检查图片和检测框。")
    return track_sequence(sorted(groups), groups, step, source, radius_cm, cancelled, looks)


def export_tracks(path, result, track_id=None):
    """One row per measurement. Never export extrapolated/interpolated positions."""
    with Path(path).open("w", encoding="utf-8-sig", newline="") as stream:
        out = csv.writer(stream)
        out.writerow(["数据集", "检测源", "组内间距上限_cm", "轨迹ID", "原始帧号", "相对时间_s", "地面X_m", "地面Y_m",
                      "本帧组号", "视角数", "相机及本图框号", "距上次观测缺失采样数", "本步观测位移_m",
                      "跟踪X_m", "跟踪Y_m", "位置修正_cm"] + (["跟踪模式", "历史外观余弦相似度"] if result.reid else []))
        for key, samples in result.paths.items():
            if track_id is not None and track_id != key:
                continue
            prev = None
            for p in samples:
                refs = " ".join(f"C{m.camera+1}#{m.number}" for m in p.group.members)
                move = "" if prev is None else f"{dist(prev, p.world)/100:.4f}"
                out.writerow(["Wildtrack", result.source, result.radius_cm, p.label, p.frame, p.frame/10.,
                              *[f"{v/100:.4f}" for v in p.world], p.group.label,
                              len(p.group.members), refs, p.gap, move, *[f"{v/100:.4f}" for v in p.position],
                              f"{dist(p.world, p.position):.2f}"] +
                             (["ReID", "" if p.similarity is None else f"{p.similarity:.5f}"] if result.reid else []))
                prev = p.world
