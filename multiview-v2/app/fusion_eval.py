"""Wildtrack cross-camera association on matched detections, scored per frame."""
import argparse
from collections import Counter
import csv
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
from typing import Optional
import warnings

import numpy as np

from app.auto_eval import position_cm
from app.auto_location import Footpoint, GroundProjector
from app.config_loader import load_config_file
from app.detection_eval import (CONFIG, HEIGHT, MASK, SCORES, WIDTH, Counts, evaluate, match_image,
                                source_label)
from app.fusion import DEFAULT_RADIUS_CM, fuse_points


def _people(path, cameras):
    """Keep annotation-row identity, even for two people on the same ground cell."""
    boxes, ids = ([[] for _ in range(cameras)] for _ in range(2))
    positions = []
    for person_id, person in enumerate(json.loads(path.read_text(encoding="utf-8-sig"))):
        positions.append(position_cm(person["positionID"]))
        for view in person["views"]:
            cam = view["viewNum"]
            x, y = max(0, view["xmin"]), max(0, view["ymin"])
            r, b = min(WIDTH, view["xmax"]), min(HEIGHT, view["ymax"])
            if r > x and b > y:
                boxes[cam].append((x, y, r, b))
                ids[cam].append(person_id)
    return [np.asarray(b, dtype=float).reshape(-1, 4) for b in boxes], ids, positions


def check_frame(cfg, frame, groups, detections, canvas_for):
    """Annotate already formed groups. Box numbers refer to the original file order."""
    path = Path(cfg["annotation_dir"]) / f"{frame:0{cfg['frame_digits']}d}.json"
    if not path.is_file():
        return {g.label: "无标注" for g in groups if g.multi}
    boxes, ids, _ = _people(path, cfg["cameras"])
    by_cam = [[] for _ in boxes]
    for det in detections:
        by_cam[canvas_for(det.camera)-1].append(det)
    truth = {}
    for cam, items in enumerate(by_cam):
        if not items:
            continue
        # Sort explicitly to keep the reverse mapping to the on-screen box index.
        order = sorted(range(len(items)), key=lambda i: -(items[i].confidence or 0.))
        row = match_image(boxes[cam], [items[i].pixel_box for i in order], scored=False)
        for index, target in zip(order, row.assigned):
            if target >= 0:
                truth[cam, index+1] = ids[cam][target]
    checks = {}
    for g in groups:
        if not g.multi:
            continue
        labels = [truth.get((p.camera, p.number)) for p in g.members]
        if len(set(labels) - {None}) > 1:
            checks[g.label] = "误合"
        elif None in labels:
            checks[g.label] = "待核实"
        else:
            checks[g.label] = "一致"
    return checks


def _predictions(images, projector):
    """Project ALL predictions, without reading GT boxes, assignments or IDs."""
    points = []
    for cam, image in enumerate(images):
        for number, box in enumerate(image.predictions, 1):
            left, _, right, bottom = box[:4]
            pixel = (float(left + right) / 2, float(bottom))
            world = projector.project(cam, *pixel)
            top = None
            if world is not None:
                x, y = projector.to_map(*world)
                if 0 <= x < 1000 and 0 <= y < 1000:
                    top = x, y
            score = float(box[4]) if len(box) == 5 else None
            points.append(Footpoint(cam, number, pixel, score, world, top))
    return points


def _pairs(n):
    return n * (n - 1) // 2


@dataclass(frozen=True)
class FusionStats:
    source: str
    radius_cm: float
    frames: int
    matched: int
    total_pairs: int
    unknown_pairs: int
    tp: int
    fp: int
    fn: int
    precision: Optional[float]
    recall: Optional[float]
    f1: Optional[float]
    pure_groups: int
    median_cm: Optional[float]
    mean_cm: Optional[float]
    p90_cm: Optional[float]
    within_50cm: Optional[float]


@dataclass
class _Scores:
    matched: int = 0
    positives: int = 0
    total: int = 0
    known: int = 0
    tp: int = 0
    errors: list = field(default_factory=list)

    def add(self, images, groups, targets):
        boxes, ids, positions = targets
        # Each camera has a one-to-one assignment per person. Counting all
        # pairs per ID includes split groups and unprojectable matched boxes.
        truth = {}
        for cam, image in enumerate(images):
            if not np.array_equal(image.gt, boxes[cam]):
                raise ValueError(f"C{cam+1} 标注框顺序与检测评估不一致")
            for number, idx in enumerate(image.assigned, 1):
                if idx >= 0:
                    truth[cam, number] = ids[cam][idx]
        self.matched += len(truth)
        self.positives += sum(_pairs(n) for n in Counter(truth.values()).values())
        used = set()
        for group in groups:
            members = group.members
            if len({p.camera for p in members}) != len(members):
                raise ValueError("同一融合组含有重复相机")
            keys = [(p.camera, p.number) for p in members]
            if used.intersection(keys):
                raise ValueError("检测框重复参与融合")
            used.update(keys)
            if len(members) < 2:
                continue
            labels = [truth[key] for key in keys if key in truth]
            counts = Counter(labels)
            self.total += _pairs(len(members))
            self.known += _pairs(len(labels))
            self.tp += sum(_pairs(n) for n in counts.values())
            if len(labels) == len(members) and len(counts) == 1:
                self.errors.append(math.dist(group.world, positions[labels[0]]))

    def result(self, source, radius, frames):
        counts = Counts(self.tp, self.known - self.tp, self.positives - self.tp)
        distances = np.asarray(self.errors, dtype=float)
        location = (None,) * 4
        if len(distances):
            location = (float(np.median(distances)), float(distances.mean()),
                        float(np.percentile(distances, 90)), float(np.mean(distances <= 50)))
        return FusionStats(source_label(source), radius, frames, self.matched,
                           self.total, self.total - self.known, counts.tp, counts.fp,
                           counts.fn, *counts.metrics, len(distances), *location)


def evaluate_fusion(cfg, radius_cm=DEFAULT_RADIUS_CM):
    """Micro pair metrics on two matched endpoints. No cross-frame links.

    Ground truth is used only to score the groups. A true pair consists of
    predictions assigned by the 2D evaluator to one annotated person in two
    views. Location errors require an entirely labeled, single-person group.
    """
    if cfg.get("name") != "Wildtrack":
        raise ValueError("跨相机匹配评估只支持 Wildtrack")
    if not math.isfinite(radius_cm) or radius_cm <= 0:
        raise ValueError("距离阈值必须为正数")
    projector = GroundProjector.from_config(cfg)
    data = evaluate(cfg)
    if data.warning:
        warnings.warn(data.warning, RuntimeWarning)
    paths = {int(p.stem): p for p in Path(cfg["annotation_dir"]).glob("*.json")
             if p.stem.isdecimal()}
    scores = {s: _Scores() for s in data.matches}
    for frame in data.frames:
        targets = _people(paths[frame], cfg["cameras"])
        for source, by_image in data.matches.items():
            images = [by_image[frame, c] for c in range(cfg["cameras"])]
            groups = fuse_points(_predictions(images, projector), radius_cm)
            scores[source].add(images, groups, targets)
    return [stats.result(source, radius_cm, len(data.frames)) for source, stats in scores.items()]


def write_csv(path, rows):
    with Path(path).open("w", encoding="utf-8-sig", newline="") as stream:
        out = csv.writer(stream)
        out.writerow(["数据集", "检测源", "标注帧数", "距离阈值cm", "最低置信度", "IoU阈值",
                      "已匹配标注框", "预测同组点对", "无法判断点对", "可评估预测点对",
                      "真实同人点对", "TP正确关联", "FP误合", "FN误拆", "Precision", "Recall", "F1",
                      "纯净多视角组", "中位误差cm", "平均误差cm", "P90误差cm", "误差不超过50cm比例"])
        for r in rows:
            out.writerow(["Wildtrack", r.source, r.frames, r.radius_cm,
                          None if r.source == MASK else SCORES[0], .5, r.matched,
                          r.total_pairs, r.unknown_pairs, r.tp+r.fp, r.tp+r.fn, r.tp, r.fp, r.fn,
                          r.precision, r.recall, r.f1, r.pure_groups, r.median_cm, r.mean_cm,
                          r.p90_cm, r.within_50cm])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--radius-cm", type=float, default=DEFAULT_RADIUS_CM)
    args = parser.parse_args()
    cfg = load_config_file(args.config)["datasets"]["Wildtrack"]
    rows = evaluate_fusion(cfg, args.radius_cm)
    args.output.mkdir(exist_ok=True, parents=True)
    path = args.output / "Wildtrack_fusion.csv"
    write_csv(path, rows)
    for r in rows:
        metrics = ["—" if v is None else f"{v:.2%}" for v in (r.precision, r.recall, r.f1)]
        print(f"{r.source}  可判断同组点对 {r.tp+r.fp}/{r.total_pairs}  "
              f"P {metrics[0]}  R {metrics[1]}  F1 {metrics[2]}  纯净多视角组 {r.pure_groups}")
    print(path)


if __name__ == "__main__":
    main()
