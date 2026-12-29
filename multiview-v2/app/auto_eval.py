"""Evaluate Wildtrack ground positions for matched 2D detections, one view at a time."""
import argparse
import csv
import json
import math
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

from app.config_loader import load_config_file
from app.detection_eval import CONFIG, HEIGHT, MASK, SCORES, WIDTH, evaluate, source_label


def position_cm(position_id):
    """Decode Wildtrack README.txt's 480 × 1440 ground grid, X first."""
    if type(position_id) is not int or not 0 <= position_id < 480 * 1440:
        raise ValueError(f"Wildtrack positionID 无效，收到 {position_id!r}")
    row, col = divmod(position_id, 480)
    return -300 + 2.5 * col, -900 + 2.5 * row


def _targets(path, cameras):
    # Mirror detection_eval.read_gt's visibility and clipping, keeping person order.
    boxes = [[] for _ in range(cameras)]
    positions = [[] for _ in range(cameras)]
    for person in json.loads(path.read_text(encoding="utf-8-sig")):
        xy = position_cm(person["positionID"])
        for view in person["views"]:
            c = view["viewNum"]
            x, y = max(0, view["xmin"]), max(0, view["ymin"])
            r, b = min(WIDTH, view["xmax"]), min(HEIGHT, view["ymax"])
            if r > x and b > y:
                boxes[c].append((x, y, r, b))
                positions[c].append(xy)
    return [np.asarray(b, dtype=float).reshape(-1, 4) for b in boxes], positions


@dataclass(frozen=True)
class LocationStats:
    source: str
    camera: str
    score: Optional[float]
    matched: int
    valid: int
    median_cm: Optional[float]
    mean_cm: Optional[float]
    p90_cm: Optional[float]
    within_50cm: Optional[float]

    @property
    def excluded(self):
        return self.matched - self.valid

    @classmethod
    def summarize(cls, source, camera, score, matched, errors):
        values = np.asarray(errors, dtype=float)
        args = (source_label(source), camera, None if source == MASK else score, matched, len(values))
        if not len(values):
            return cls(*args, None, None, None, None)
        return cls(*args, float(np.median(values)), float(values.mean()),
                   float(np.percentile(values, 90)), float(np.mean(values <= 50)))


def evaluate_locations(cfg, score=SCORES[0], *, projector=None):
    """Return pooled and per-camera Euclidean error statistics for each source.

    Only matched boxes are eligible. A person seen in multiple cameras contributes
    multiple samples. Count every finite, front-facing ground intersection,
    including projections outside the displayed map and boxes touching the image
    boundary. No association across cameras is used.
    """
    if cfg["name"] != "Wildtrack":
        raise ValueError("只支持 Wildtrack 的地面坐标标注")
    if not SCORES[0] <= score <= 1:
        raise ValueError(f"YOLO 置信度须在 {SCORES[0]} 到 1 之间")
    if projector is None:
        from app.auto_location import GroundProjector
        projector = GroundProjector.from_config(cfg)
    data = evaluate(cfg)
    if data.warning:
        warnings.warn(data.warning, RuntimeWarning)
    cameras = cfg["cameras"]
    paths = {int(p.stem): p for p in Path(cfg["annotation_dir"]).glob("*.json")
             if p.stem.isdecimal()}
    errors = {s: [[] for _ in range(cameras)] for s in data.matches}
    matched = {s: [0] * cameras for s in data.matches}
    for frame in data.frames:
        boxes, positions = _targets(paths[frame], cameras)
        for source, images in data.matches.items():
            for cam in range(cameras):
                row = images[frame, cam]
                if not np.array_equal(boxes[cam], row.gt):
                    raise ValueError(f"第 {frame} 帧 C{cam+1} 的标注框顺序与检测评估不一致")
                for i in np.flatnonzero(row.keep(score) & (row.assigned >= 0)):
                    matched[source][cam] += 1
                    left, _, right, bottom = row.predictions[i, :4]
                    xy = projector.project(cam, (left + right) / 2, bottom)
                    if xy is None or not all(map(math.isfinite, xy)):
                        continue
                    gx, gy = positions[cam][row.assigned[i]]
                    errors[source][cam].append(math.hypot(xy[0] - gx, xy[1] - gy))
    rows = []
    for source, per_camera in errors.items():
        all_errors = [err for group in per_camera for err in group]
        rows.append(LocationStats.summarize(source, "全部", score, sum(matched[source]), all_errors))
        for cam, group in enumerate(per_camera):
            rows.append(LocationStats.summarize(source, f"C{cam+1}", score,
                                                matched[source][cam], group))
    return rows


def write_csv(path, rows):
    with Path(path).open("w", encoding="utf-8-sig", newline="") as stream:
        out = csv.writer(stream)
        out.writerow(["数据集", "检测源", "相机", "最低置信度", "IoU阈值", "匹配框",
                      "有效定位", "无效或排除", "中位误差cm", "平均误差cm", "P90误差cm",
                      "有效定位中误差不超过50cm的比例"])
        for row in rows:
            out.writerow(["Wildtrack", row.source, row.camera, row.score, .5,
                          row.matched, row.valid, row.excluded, row.median_cm,
                          row.mean_cm, row.p90_cm, row.within_50cm])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--output", type=Path, required=True, help="CSV 输出目录")
    parser.add_argument("--score", type=float, default=SCORES[0], help="YOLO 最低置信度")
    args = parser.parse_args()
    cfg = load_config_file(args.config)["datasets"]["Wildtrack"]
    rows = evaluate_locations(cfg, args.score)
    args.output.mkdir(exist_ok=True, parents=True)
    path = args.output / "Wildtrack_location.csv"
    write_csv(path, rows)
    for row in rows:
        if row.camera == "全部":
            stats = (f"中位误差 {row.median_cm:.2f} cm，平均误差 {row.mean_cm:.2f} cm，"
                     f"P90 {row.p90_cm:.2f} cm，50 cm 内占 {row.within_50cm:.2%}"
                     if row.valid else "无有效定位")
            print(f"{row.source}  有效定位 {row.valid}/{row.matched}，{stats}")
    print(path)


if __name__ == "__main__":
    main()
