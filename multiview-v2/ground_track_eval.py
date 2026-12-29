"""WILDTRACK post-hoc comparison of two offline trackers on the same 400 instants."""
import argparse
from dataclasses import asdict
import json
from math import isfinite
from pathlib import Path
from types import SimpleNamespace

from app.config_loader import load_config_file
from app.detection_eval import CONFIG, read_predictions
from app.fusion import DEFAULT_RADIUS_CM
from app.ground_eval import FRAMES
from app.ground_spec import spec_for
from app.ground_store import GroundStore
from app.track_eval import GATE_CM, evaluate_tracks
from app.track_report import run_source


def _inside(sample, bounds=None):
    x, y = sample.position
    if not isfinite(x) or not isfinite(y):
        raise ValueError("跟踪坐标必须为有限数值")
    xmin, xmax, ymin, ymax = bounds if bounds is not None else spec_for("Wildtrack").bounds
    return xmin <= x < xmax and ymin <= y < ymax


def score(cfg, result, frames, *, crop=True, labels=None):
    """Restrict evaluation after tracking. Keep the original IDs and positions."""
    bounds = spec_for(cfg["name"]).bounds
    by_frame = {f: [s for s in result.by_frame[f] if not crop or _inside(s, bounds)]
                for f in frames}
    stats = evaluate_tracks(cfg, SimpleNamespace(frames=frames, by_frame=by_frame), labels=labels)
    if stats.frames != len(frames):
        raise ValueError("评估帧缺失标注")
    ids = {s.track_id for samples in by_frame.values() for s in samples}
    return dict(asdict(stats), tracks=len(ids),
                fp=stats.unmatched, fn=stats.missed,
                precision=stats.matched / stats.predicted if stats.predicted else None,
                recall=stats.coverage,
                f1=2 * stats.matched / (stats.gt+stats.predicted) if stats.gt+stats.predicted else None,
                continuity=stats.continuity,
                switch_rate=stats.switches / stats.paired if stats.paired else None)


def compare(cfg):
    from app.ground_tracking import build_tracks

    if cfg["frame_step"] != FRAMES.step:
        raise ValueError("Wildtrack 原始帧号步长必须为 5")
    # The original tracker consumes the same YOLO11s boxes as the desktop UI.
    # Validate the per-camera counts and the detector metadata before loading.
    inputs = {k: v for k, v in cfg.items() if k != "annotation_dir"}
    read_predictions(inputs, 640, FRAMES, model="YOLO11s")
    source = next(s for s in inputs["detection_sources"]
                  if s["kind"] == "yolo" and s["label"] == "YOLO 640")
    baseline = run_source(inputs, source, FRAMES, DEFAULT_RADIUS_CM, reid=False)
    store = GroundStore(inputs)
    # Expose only inference methods. In particular, do not pass ground-truth
    # overlays, geometric baseline overlays or the viewer's evaluation table.
    predictions = SimpleNamespace(frames=store.frames, threshold=store.threshold,
                                  predict=store.predict, probability=store.probability)
    model = build_tracks(predictions)
    if any(tuple(r.frames) != tuple(FRAMES) for r in (model, baseline)):
        raise ValueError("跟踪结果帧序列不完整")
    report = {
        "settings": {
            "dataset": "Wildtrack", "source": "YOLO11s 640", "box_threshold": 0.15,
            "occupancy_threshold": store.threshold, "radius_cm": DEFAULT_RADIUS_CM,
            "reid": False, "match_cm": GATE_CM, "step": FRAMES.step,
            "region_cm": {"x": [-300, 900], "y": [-900, 2700]},
            "protocol": [
                "两种方法先在 0–1995 全部 400 个时刻连续离线跟踪，再分段评估。测试段保留前序跟踪状态，首帧不跨段比较编号。",
                "model 和 baseline 在跟踪完成后按同一标注区域筛选平滑坐标，包含下界、不含上界。baseline_uncropped 保留旧软件原有的图外观测。",
                "每帧独立一对一匹配，先最大化匹配数，再最小化距离。median_cm 仅统计匹配点。tracks 统计该段可见的编号数，不代表独立行人数。",
                "paired 是同一标注行人相邻两次采样均成功匹配的对数。switches 是其中编号变化的次数，continuity 是编号保持比例。",
                "fragments 统计标注连续、失配至少一次后重新匹配的事件。relink_switches 是其中恢复时换号的次数，不计入相邻换号。"
            ]
        }
    }
    for name, frames in (("all", FRAMES), ("test", FRAMES[-80:])):
        report[name] = {
            "first": frames[0], "last": frames[-1],
            "model": score(cfg, model, frames),
            "baseline": score(cfg, baseline, frames),
            "baseline_uncropped": score(cfg, baseline, frames, crop=False),
        }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cfg = load_config_file(args.config)["datasets"]["Wildtrack"]
    cfg.setdefault("ground_dir", str(args.config.resolve().parents[1]/"Wildtrack地面占据"))
    report = compare(cfg)
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output/"tracking_metrics.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False),
                    encoding="utf-8")
    for split in ("all", "test"):
        for method in ("model", "baseline", "baseline_uncropped"):
            print(split, method, report[split][method])
    print(path)


if __name__ == "__main__":
    main()
