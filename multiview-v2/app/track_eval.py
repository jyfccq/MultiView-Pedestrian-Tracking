"""Post-hoc coverage, adjacent ID agreement and tracking gaps on ground coordinates."""
import json
from dataclasses import dataclass
from math import dist
from pathlib import Path
from statistics import median
from typing import Optional

import numpy as np
from scipy.optimize import linear_sum_assignment

from app.ground_spec import spec_for

GATE_CM = 50.0


@dataclass(frozen=True)
class TrackStats:
    frames: int
    gt: int
    predicted: int
    matched: int
    median_cm: Optional[float]
    adjacent: int
    paired: int
    consistent: int
    switches: int
    jumps: int
    fragments: int = 0
    relink_switches: int = 0

    @property
    def coverage(self):
        return self.matched / self.gt if self.gt else None

    @property
    def missed(self):
        return self.gt - self.matched

    @property
    def unmatched(self):
        # Includes predictions outside the annotated region.
        return self.predicted - self.matched

    @property
    def continuity(self):
        return self.consistent / self.paired if self.paired else None


def _assign(truth, observed):
    """Maximize pairs within the gate, then minimize their total distance."""
    if not truth or not observed:
        return {}, []
    people = list(truth)
    tracks = list(observed)
    a = np.asarray(list(truth.values()), dtype=float)
    b = np.asarray(list(observed.values()), dtype=float)
    costs = np.hypot(a[:, 0, None] - b[:, 0], a[:, 1, None] - b[:, 1])
    if not np.isfinite(costs).all():
        raise ValueError("跟踪坐标必须为有限数值")
    # An invalid pair must cost more than all possible valid pairs combined.
    penalty = (min(costs.shape) + 1) * GATE_CM
    rows, cols = linear_sum_assignment(np.where(costs <= GATE_CM, costs, penalty))
    pairs = {}
    errors = []
    for i, j in zip(rows, cols):
        if costs[i, j] <= GATE_CM:
            pairs[people[i]] = tracks[j]
            errors.append(float(costs[i, j]))
    return pairs, errors


def load_track_truth(cfg, frames):
    """Read annotation files by numeric index, independently of image filename padding."""
    spec = spec_for(cfg["name"])
    step = cfg.get("frame_step", spec.frames.step)
    paths = {}
    for p in Path(cfg["annotation_dir"]).glob("*.json"):
        if not p.stem.isdecimal():
            continue
        f = int(p.stem)
        if f in paths:
            raise ValueError(f"第 {f} 帧存在多个标注文件")
        paths[f] = p
    if "evaluation_frames" in cfg:
        expected = range(0, cfg["evaluation_frames"] * step, step)
        missing = [f for f in expected if f not in paths]
        if missing:
            raise ValueError(f"缺少 {len(missing)} 个标注帧，首个帧号为 {missing[0]}")
        paths = {f: paths[f] for f in expected}
    labels = {}
    for frame in frames:
        if frame not in paths:
            continue
        truth = labels[frame] = {}
        for person in json.loads(paths[frame].read_text(encoding="utf-8-sig")):
            pid = person["personID"]
            if pid in truth:
                raise ValueError(f"第 {frame} 帧标注 personID 重复")
            truth[pid] = spec.position_cm(person["positionID"])
    return labels


def evaluate_tracks(cfg, result, *, labels=None):
    """Evaluate completed tracks. The assignment is independent in each frame.

    Only labeled frames count. Consecutive ID comparisons require the same GT
    person and a match on both ends of one original dataset step. Any missed
    detection or skipped frame breaks that comparison. Separately, a matched
    person missed for one or more samples and then matched again counts once
    as a fragment, provided their annotations are continuous throughout.
    """
    step = cfg.get("frame_step", spec_for(cfg["name"]).frames.step)
    if labels is None:
        labels = load_track_truth(cfg, result.frames)

    frames = gt = predicted = adjacent = paired = switches = jumps = 0
    fragments = relink_switches = 0
    last_known = {}  # Last matched track per continuously annotated person.
    errors = []
    last_frame = None
    last_truth, last_pairs = {}, {}
    for frame in result.frames:
        if frame not in labels:  # The unlabeled Wildtrack frame 2000 is for display only.
            continue
        if last_frame is not None and frame <= last_frame:
            raise ValueError("跟踪帧号必须严格递增")
        truth = labels[frame]
        observed = {}
        for point in result.by_frame[frame]:
            if point.track_id in observed:
                raise ValueError(f"第 {frame} 帧出现重复跟踪编号")
            # Older saved results expose only the unfiltered world coordinate.
            observed[point.track_id] = getattr(point, "position", point.world)
        matches, distances = _assign(truth, observed)
        frames += 1
        gt += len(truth)
        predicted += len(observed)
        errors.extend(distances)
        if last_frame is None or frame != last_frame + step:
            last_known.clear()
        else:
            for pid in last_truth.keys() - truth.keys():
                last_known.pop(pid, None)
            for pid in last_truth.keys() & truth.keys():
                adjacent += 1
                # Report improbable GT jumps without silently removing them.
                jumps += int(dist(last_truth[pid], truth[pid]) > 200)
                if pid in matches and pid in last_pairs:
                    paired += 1
                    switches += int(matches[pid] != last_pairs[pid])
                elif pid in matches and pid in last_known:
                    fragments += 1
                    relink_switches += int(matches[pid] != last_known[pid])
        last_known.update(matches)
        last_frame, last_truth, last_pairs = frame, truth, matches
    if not frames:
        raise ValueError("没有与跟踪结果对应的标注帧")
    return TrackStats(frames, gt, predicted, len(errors), median(errors) if errors else None,
                      adjacent, paired, paired-switches, switches, jumps, fragments, relink_switches)
