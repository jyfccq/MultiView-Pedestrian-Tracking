"""Fit camera-specific confidence cutoffs on early frames, score only later ones."""
import argparse
import csv
from dataclasses import dataclass
import hashlib
import json
import logging
from pathlib import Path

import numpy as np

from app.config_loader import load_config_file
from app.detection_eval import (CONFIG, MASK, SCORES, SIZES, Counts,
                                evaluate, evaluation_label)

DIRECTORY = Path(__file__).resolve().parents[1] / "camera_thresholds"


def _total(rows):
    t = p = n = 0
    for row in rows:
        t += row.tp
        p += row.fp
        n += row.fn
    return Counts(t, p, n)


def _best(counts, fallback):
    # No labelled examples or no hits: do not infer a camera-specific cutoff.
    # For a tie keep the shared setting if possible, then prefer the lower cutoff.
    values = [c.metrics[2] or 0. for c in counts]
    best = max(values)
    if not best or values[SCORES.index(fallback)] == best:
        return fallback
    return SCORES[values.index(best)]


def _score_grid(images, frames, cam):
    # Matches have already been assigned independently per image, in score
    # order. Pool only the flags and scores so no match can cross a frame.
    rows = [images[f, cam] for f in frames]
    gt = sum(len(r.gt) for r in rows)
    scores = np.concatenate([r.predictions[:, 4] for r in rows])
    hits = np.concatenate([r.assigned for r in rows]) >= 0
    counts = []
    for threshold in SCORES:
        keep = scores >= threshold
        tp = int(np.count_nonzero(keep & hits))
        counts.append(Counts(tp, int(np.count_nonzero(keep))-tp, gt-tp))
    return counts


@dataclass(frozen=True)
class CameraPlan:
    key: object
    uniform: float
    thresholds: tuple
    fit_f1: float
    validation: tuple  # [uniform / per-camera][camera] -> Counts

    def summary(self, adaptive, camera=None):
        rows = self.validation[int(adaptive)]
        return _total(rows) if camera is None else rows[camera]


def fit_plans(result):
    """For each model and size pick the best micro-F1 cutoff for all, then per view."""
    middle = len(result.frames) // 2
    if not middle:
        return {}
    early, later = result.frames[:middle], result.frames[middle:]
    cameras = range(result.cfg["cameras"])
    plans = []
    for key, images in result.matches.items():
        if key == MASK:
            continue
        grid = [_score_grid(images, early, c) for c in cameras]
        all_cameras = [_total(column) for column in zip(*grid)]
        common = _best(all_cameras, SCORES[0])
        cutoffs = tuple(_best(row, common) for row in grid)
        fit = all_cameras[SCORES.index(common)].metrics[2] or 0.
        held_out = [_score_grid(images, later, c) for c in cameras]
        baseline = tuple(row[SCORES.index(common)] for row in held_out)
        adaptive = tuple(row[SCORES.index(cutoffs[c])] for c, row in enumerate(held_out))
        plans.append(CameraPlan(key, common, cutoffs, fit, (baseline, adaptive)))
    # Pick the initial model using the calibration split only.
    return {p.key: p for p in sorted(plans, key=lambda plan: -plan.fit_f1)}


def write_report(path, result, plans):
    """One paired measurement per model and camera, plus micro totals."""
    frames = result.frames
    split = len(frames) // 2
    n = result.cfg["cameras"]
    fields = ["TP", "FP", "FN", "精确率", "召回率", "F1"]
    def metrics(row):
        return [row.tp, row.fp, row.fn,
                *["" if x is None else f"{x:.8f}" for x in row.metrics]]
    with Path(path).open("w", newline="", encoding="utf-8-sig") as stream:
        out = csv.writer(stream)
        out.writerow(["数据集", "模型及尺寸", "相机", "校准起始帧", "校准结束帧", "校准帧数",
                      "验证起始帧", "验证结束帧", "验证帧数", "验证图片数", "IoU阈值",
                      "统一阈值", "相机阈值", *["统一"+s for s in fields],
                      *["自适应"+s for s in fields], "F1变化(百分点)"])
        for plan in plans.values():
            for cam in (None, *range(n)):
                a, b = plan.summary(False, cam), plan.summary(True, cam)
                f, g = a.metrics[2], b.metrics[2]
                delta = "" if f is None or g is None else f"{100*(g-f):.6f}"
                out.writerow([result.cfg["name"], evaluation_label(plan.key),
                              "全部" if cam is None else f"C{cam+1}", frames[0], frames[split-1],
                              split, frames[split], frames[-1], len(frames)-split,
                              (len(frames)-split)*(n if cam is None else 1), .50, plan.uniform,
                              "按相机" if cam is None else plan.thresholds[cam],
                              *metrics(a), *metrics(b), delta])


def _inputs(cfg):
    for src in cfg.get("detection_sources", []):
        for size in SIZES:
            if src.get("kind") == "yolo" and src.get("label") == f"YOLO {size}":
                yield evaluation_label(size), src["file"]
    for size, path in cfg.get("yolo26_eval", {}).items():
        yield f"YOLO26s {size}", path


def _digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def profile(result, plans):
    """Save calibrated thresholds for replay without reading GT at playback time."""
    files = dict(_inputs(result.cfg))
    return {"cameras": result.cfg["cameras"], "fit_frames": result.frames[:len(result.frames)//2],
            "models": {evaluation_label(p.key): {
                "thresholds": list(p.thresholds), "uniform": p.uniform,
                "sha256": _digest(files[evaluation_label(p.key)])} for p in plans.values()}}


def adaptive_sources(cfg, directory=DIRECTORY):
    """Add explicitly named replay options without changing the original sources."""
    if not cfg.get("evaluation_frames"):
        return []
    try:
        profiles = json.loads((directory/"profiles.json").read_text(encoding="utf-8"))
        entry = profiles.get(cfg["name"])
        if not entry or entry["cameras"] != cfg["cameras"]:
            return []
        if entry["fit_frames"] != [i*cfg["frame_step"] for i in range(cfg["evaluation_frames"]//2)]:
            return []
        paths = dict(_inputs(cfg))
        sources = []
        for name, p in entry["models"].items():
            scores = p["thresholds"]
            if (name not in paths or len(p.get("sha256", "")) != 64 or
                    not isinstance(scores, list) or len(scores) != cfg["cameras"] or
                    not all(x in SCORES for x in scores)):
                continue
            sources.append(dict(kind="yolo", label=name[4:]+" 自适应",
                                file=paths[name], camera_profile=p))
        return sources
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        logging.warning("无法载入相机阈值配置，保留原始检测源。%s", exc)
        return []


def filter_detections(path, data, camera_profile):
    """The input is the same 10-column YOLO file on which the cutoffs were fitted."""
    if _digest(path) != camera_profile["sha256"]:
        raise ValueError("检测文件已更换，请重新校准各相机置信度后使用自适应模式。")
    cutoffs = np.asarray(camera_profile["thresholds"], dtype=float)
    cams = data[:, 1]
    if not np.all((cams >= 0) & (cams < len(cutoffs)) & (cams % 1 == 0)):
        raise ValueError("检测文件的相机编号与自适应配置不符")
    return data[data[:, 6] >= cutoffs[cams.astype(int)]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--output", type=Path, default=DIRECTORY)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    profiles = {}
    for name, cfg in load_config_file(args.config)["datasets"].items():
        if not cfg.get("evaluation_frames"):
            continue
        result = evaluate(cfg, include_yolo26=True)
        if result.warning:
            print(result.warning, flush=True)
        plans = fit_plans(result)
        profiles[name] = profile(result, plans)
        write_report(args.output / f"{name}_adaptive.csv", result, plans)
        for key, p in plans.items():
            print(name, evaluation_label(key), p.uniform, p.thresholds,
                  p.summary(False).metrics[2], p.summary(True).metrics[2], flush=True)
    dst = args.output / "profiles.json"
    tmp = dst.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(profiles, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(dst)


if __name__ == "__main__":
    main()
