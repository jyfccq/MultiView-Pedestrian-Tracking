"""Identity association on fused occupancy peaks, independent of the reference layer."""
import csv
from dataclasses import dataclass, replace
from math import dist
from pathlib import Path
import re

import numpy as np
from scipy.optimize import linear_sum_assignment

from app.tracking import Sample, track_sequence, MAX_MISSED
from app.ground_adaptive import adaptive_decisions
from app.ground_spec import spec_for


@dataclass(frozen=True)
class Peak:
    world: tuple
    score: float
    label: str
    # A peak is already a fusion output. It can start a track, but has no
    # box-level view membership or individual camera appearance descriptors.
    multi = True
    members = ()
    cameras = "地面占据"


class GroundSample(Sample):
    @property
    def label(self):
        return f"G{self.track_id:03d}"


@dataclass(frozen=True)
class ReIDSample(GroundSample):
    recovered: bool = False
    view_counts: tuple = (0, 0, 0)  # projected, paired, potentially occluded

    @property
    def label(self):
        return f"R{self.track_id:03d}"


def _match_peaks(tracks, peaks, frame, step, looks):
    """One-to-one matching in cm. Use the probability instead of camera support."""
    if not tracks or not peaks:
        return []
    dt = np.array([(frame-t.hits[-1][0])//step for t in tracks])[:, None]
    pos = np.array([t.pos for t in tracks])
    predicted = pos + dt*np.array([t.velocity for t in tracks])
    xy = np.array([p.world for p in peaks])
    error = np.linalg.norm(predicted[:, None] - xy, axis=2)
    shift = np.linalg.norm(pos[:, None] - xy, axis=2)
    new = np.array([len(t.hits) == 1 for t in tracks])[:, None]
    # A first hit has no velocity. Once established, allow uncertainty to grow
    # with missed samples. Do not pull an old track across the scene.
    gate = np.where(new, 135., 87. + 34.*(dt-1))
    eligible = (error <= gate) & (shift <= 150.*dt)
    score = np.array([p.score for p in peaks])
    costs = .95*error + .05*shift + 16.*(1.-score) + 16.*(dt-1)
    if looks is not None:
        from app.ground_reid import adjust_costs
        adjust_costs(tracks, peaks, frame, looks, costs, eligible, dt > MAX_MISSED+1)
    costs[~eligible] = 1.e6
    skip = np.full((len(tracks), len(tracks)), 145.)
    ii, jj = linear_sum_assignment(np.column_stack([costs, skip]))
    return [(int(i), int(j)) for i, j in zip(ii, jj) if j < len(peaks)]


def peak_groups(store, threshold, cancelled=None):
    groups = {}
    for f in store.frames:
        if cancelled is not None and cancelled.is_set():
            return None
        groups[f] = [Peak((float(x), float(y)), float(p), f"P{j:03d}")
                     for j, (x, y, p) in enumerate(store.predict(f, threshold), 1)]
    return groups


def associate_peaks(groups, threshold, looks=None, cancelled=None, *, dataset="Wildtrack"):
    strong = {f: [p for p in row if p.score >= threshold] for f, row in groups.items()}
    source = f'地面占据 {threshold:.2f}' + (' + ReID' if looks is not None else '')
    result = track_sequence(tuple(groups), strong, spec_for(dataset).frames.step, source,
                            50., cancelled, looks, associate=_match_peaks,
                            sample_type=ReIDSample if looks is not None else GroundSample)
    if result is not None:
        result.dataset = dataset
    return result


def build_tracks(store, cancelled=None, reid_config=None, progress=None, *, recover="optimized"):
    """Choose False, legacy, optimized (also True), or adaptive for offline ReID."""
    if recover not in (False, True, "legacy", "optimized", "adaptive"):
        raise ValueError("未知的断点恢复模式")
    enabled = reid_config is not None
    dataset = getattr(store, "dataset", "Wildtrack")
    if enabled and reid_config.get("name", dataset) != dataset:
        raise ValueError("地面占据图与 ReID 数据集不一致")
    threshold = store.threshold
    groups = peak_groups(store, min(.10, threshold) if enabled else threshold, cancelled)
    if groups is None:
        return None
    looks = None
    if enabled:
        from app.ground_reid import extract_looks
        view_counts = {}
        looks = extract_looks(reid_config, groups, threshold, cancelled, progress,
                              view_counts=view_counts if recover else None)
        if looks is None:
            return None
    result = associate_peaks(groups, threshold, looks, cancelled, dataset=dataset)
    if result is not None and enabled and recover:
        from app.ground_reid import recover_gaps
        recover_gaps(result, groups, threshold, looks, view_counts=view_counts)
        if recover != "legacy":
            optimized = optimized_recovery(result)
            return adaptive_recovery(optimized) if recover == "adaptive" else optimized
    return result


def parse_id(text, reid=False):
    prefix = "[Rr]" if reid else "[Gg]"
    match = re.fullmatch(prefix + r"?\s*([0-9]{1,8})", text.strip())
    return int(match[1]) if match else None


def without_recovery(result):
    """A recovery never starts, joins or changes a track. Restore its original gaps."""
    return _filter_recovery(result, optimized=False)


def optimized_recovery(result):
    """Veto unreliable low peaks only, keeping all original observations and IDs."""
    return _filter_recovery(result, optimized=True)


def adaptive_recovery(optimized, *, decisions=None):
    """Apply the extra checks to a previously optimized set of measured peaks."""
    if not optimized.reid:
        return optimized
    if decisions is None:
        decisions = adaptive_decisions(optimized)
    return _filter_recovery(optimized, optimized=True, decisions=decisions)


# Same physical margin on both datasets, in centimetres. The margin is
# symmetric; an interior track is never rejected for having a short history.
BOUNDARY_CM = 100.
WEAK_SCORE = .25
CONTEXT_STEPS = 5
MIN_OBSERVATIONS = 8
SUPPORT_SCORE = .80


def _supported(point, regular, step, dataset="Wildtrack"):
    """Veto a weak boundary peak only if both the count and mean support are low."""
    x, y = point.world
    x0,x1,y0,y1 = spec_for(dataset).bounds
    margin = min(x-x0, x1-x, y-y0, y1-y)
    if margin >= BOUNDARY_CM or point.group.score >= WEAK_SCORE:
        return True
    scores = [s.group.score for s in regular if abs(s.frame-point.frame) <= CONTEXT_STEPS*step]
    return len(scores) >= MIN_OBSERVATIONS or bool(scores and sum(scores)/len(scores) >= SUPPORT_SCORE)


def _filter_recovery(result, *, optimized, decisions=None):
    if not result.reid:
        return result
    paths = {}
    by_frame = {f: [] for f in result.frames}
    for key, path in result.paths.items():
        regular = [s for s in path if not s.recovered]
        if decisions is not None:
            kept = [s for s in path if not s.recovered or decisions[s.frame, key].keep]
        elif optimized:
            kept = [s for s in path if not s.recovered or _supported(s, regular, result.step, result.dataset)]
        else:
            kept = regular
        paths[key] = []
        for i, s in enumerate(kept):
            gap = (s.frame-kept[i-1].frame)//result.step-1 if i else 0
            point = replace(s, gap=gap) if s.gap != gap else s
            paths[key].append(point)
            by_frame[point.frame].append(point)
    return replace(result, paths=paths, by_frame=by_frame)


def path_length(path):
    """Total observed displacement in metres without bridging gaps."""
    return sum(dist(a.position, b.position) for a, b in zip(path, path[1:]) if not b.gap)/100.


def export_tracks(target, result, selected=None):
    """Write actual observations only. Blank step lengths indicate start/gap."""
    ids = sorted(result.paths) if selected is None else [selected]
    if selected is not None and selected not in result.paths:
        raise ValueError("跟踪编号不存在")
    with Path(target).open("w", newline="", encoding="utf-8-sig") as stream:
        out = csv.writer(stream)
        out.writerow(["跟踪编号", "原始帧号", "时间_s", "跟踪X_m", "跟踪Y_m", "峰值概率",
                      "原始X_m", "原始Y_m", "距上次缺失采样数", "连续位移_m", "跟踪来源"]
                     + (["外观余弦相似度", "低阈值恢复"] if result.reid else []))
        for key in ids:
            prev = None
            for point in result.paths[key]:
                offset = "" if prev is None or point.gap else f"{dist(prev,point.position)/100:.4f}"
                out.writerow([point.label, point.frame, point.frame / result.step * .5,
                              *(f"{v/100:.4f}" for v in point.position), f"{point.group.score:.6f}",
                              *(f"{v/100:.4f}" for v in point.world), point.gap, offset, result.source]
                             + (["" if point.similarity is None else f"{point.similarity:.5f}",
                                 int(point.recovered)] if result.reid else []))
                prev = point.position
