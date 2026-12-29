"""Frame-local spatial association of independent camera footpoints (centimetres)."""
import csv
from dataclasses import dataclass
from itertools import combinations
from math import dist, isfinite
from pathlib import Path
from statistics import median

import numpy as np

DEFAULT_RADIUS_CM = 100
RADII_CM = (40, 60, 80, 100, 120, 150)


@dataclass(frozen=True)
class Group:
    members: tuple
    world: tuple
    diameter_cm: float
    label: str

    @property
    def multi(self):
        return len(self.members) > 1

    @property
    def cameras(self):
        return " ".join(f"C{p.camera+1}" for p in self.members)

    def description(self):
        x, y = self.world
        return (f"{self.label}   ·   {self.cameras}\nX {x/100:.2f} m    Y {y/100:.2f} m"
                f"   ·   组内最大间距 {self.diameter_cm:.1f} cm")


def fuse_points(points, radius_cm=DEFAULT_RADIUS_CM):
    """Nearest edges first, with a hard maximum diameter and unique cameras.

    Input is one synchronized frame. Off-map intersections remain eligible.
    No labels, images, identity information or other frames enter this step.
    """
    if not isfinite(radius_cm) or radius_cm <= 0:
        raise ValueError("最大间距必须为正数")
    pts = [p for p in points if p.world is not None and all(map(isfinite, p.world))]
    if not pts:
        return []
    # Deterministic order also when the Mask TXT and evaluation enumerate boxes differently.
    pts.sort(key=lambda p: (p.camera, p.world, p.pixel, p.number))
    xy = np.asarray([p.world for p in pts], dtype=float)
    d2 = (xy[:, None, 0] - xy[:, 0])**2 + (xy[:, None, 1] - xy[:, 1])**2
    close = d2 <= radius_cm**2
    a, b = np.nonzero(np.triu(close, k=1))
    edges = np.argsort(d2[a, b], kind="stable")
    owner = list(range(len(pts)))
    clusters = {i: [i] for i in owner}
    cameras = [{p.camera} for p in pts]
    for k in edges:
        left, right = owner[a[k]], owner[b[k]]
        if not cameras[left].isdisjoint(cameras[right]):
            continue
        # An A-B-C chain must not bind A to C if either endpoint is too far away.
        if not all(close[i, j] for i in clusters[left] for j in clusters[right]):
            continue
        for j in clusters.pop(right):
            owner[j] = left
            clusters[left].append(j)
        cameras[left].update(cameras[right])

    results = []
    for indices in clusters.values():
        members = tuple(pts[i] for i in sorted(indices))
        if len(members) == 1:
            center, diameter = members[0].world, 0.
        else:
            center = tuple(median(p.world[k] for p in members) for k in (0, 1))
            diameter = max(dist(p.world, q.world) for p, q in combinations(members, 2))
        results.append((members, center, diameter))
    results.sort(key=lambda r: (-len(r[0]), r[2], r[1]))
    groups = []
    singles = 0
    for members, center, diameter in results:
        if len(members) == 1:
            singles += 1
            label = f"S{singles:02d}"
        else:
            label = f"G{len(groups)+1:02d}"
        groups.append(Group(members, center, diameter, label))
    return groups


def export_groups(path, source, frame, radius_cm, groups, invalid, checks=None):
    """One prediction per row. Group labels have no meaning across frames."""
    with Path(path).open("w", newline="", encoding="utf-8-sig") as stream:
        out = csv.writer(stream)
        out.writerow(["数据集", "帧号", "检测源", "间距上限_cm", "本帧组号", "类型", "视角数", "组内最大间距_cm",
                      "融合X_m", "融合Y_m", "相机", "本图框序号", "置信度", "脚点u_px", "脚点v_px",
                      "单路X_m", "单路Y_m", "投影状态", "标注核对"])

        def add(p, fields):
            world = [f"{v/100:.4f}" for v in p.world] if p.world else ["", ""]
            out.writerow(["Wildtrack", frame, source, radius_cm, *fields, f"C{p.camera+1}", p.number,
                          p.score, *[f"{v:.3f}" for v in p.pixel], *world, p.status,
                          (checks or {}).get(fields[0], "")])

        for g in groups:
            fields = [g.label, "多视角" if g.multi else "单路", len(g.members),
                      f"{g.diameter_cm:.2f}", *[f"{v/100:.4f}" for v in g.world]]
            for p in g.members:
                add(p, fields)
        for p in invalid:
            add(p, ["", "无法投影", 0, "", "", ""])
