"""Reproduce MultiviewX optimized tracking and audit multi-view refinement."""
import argparse
from collections import Counter
import csv
from dataclasses import fields
import json
from math import dist
from pathlib import Path
import numpy as np

from app.config_loader import load_config_file
from app.detection_eval import CONFIG
from app.ground_spec import MULTIVIEWX
from app.ground_tracking import build_tracks, export_tracks
from app.track_eval import GATE_CM, load_track_truth
from ground_adaptive_eval import _measure, _unmatched
from ground_recovery_eval import COUNTS, _check, inference_input, split_frames
from ground_track_eval import _inside


SPLITS = split_frames(MULTIVIEWX.frames)
MODES = ("optimized", "consistent")


def _index(tracks):
    """Validate both path and frame indexes before any reference matching."""
    if (tracks.dataset != MULTIVIEWX.dataset or tuple(tracks.by_frame) != tuple(MULTIVIEWX.frames)
            or any(not path for path in tracks.paths.values())):
        raise ValueError("需要完整且按帧排序的 MultiviewX 轨迹索引")
    points = _check(tracks, MULTIVIEWX.dataset)
    for (frame, key), point in points.items():
        if not _inside(point, MULTIVIEWX.bounds):
            raise ValueError(f"第 {frame} 帧编号 {key} 的跟踪位置超出地面范围")
    return points


def _verify(optimized, consistent, changes):
    before, after = _index(optimized), _index(consistent)
    if not consistent.paths.keys() <= optimized.paths.keys():
        raise ValueError("校验结果产生了新轨迹编号")
    expected = {k: "remove" for k in before.keys() - after.keys()}
    expected.update({k: "fill" for k in after.keys() - before.keys()})
    for k, action in expected.items():
        if k not in changes or changes[k].action != action:
            raise ValueError(f"轨迹变化 {k} 未正确登记为 {action}")
    for k, change in changes.items():
        if k not in expected and (k not in before or change.action not in ("correct", "smooth")):
            raise ValueError(f"轨迹变化 {k} 无法对应原始观测")
    # Gap values can change as a consequence of inserting or removing the previous point.
    for k in before.keys() & after.keys():
        if k not in changes and (dist(before[k].position, after[k].position) > 1.e-7 or
                                 dist(before[k].world, after[k].world) > 1.e-7):
            raise ValueError(f"轨迹位置变化 {k} 未登记")
    return before, after


def _goal_met(delta):
    return (delta["fp"] < 0 and delta["fragments"] < 0 and
            all(delta[k] <= 0 for k in ("switches", "relink_switches", "fn")))


def _check_archive(archive, report, output):
    if archive is None:
        return {"available": False}
    previous = json.loads((archive/"adaptive_metrics.json").read_text(encoding="utf-8-sig"))
    for field in ("dataset", "occupancy_threshold", "match_cm", "frame_step"):
        if previous["settings"][field] != report["settings"][field]:
            raise ValueError(f"与历史优化版的评估条件不同 {field}")
    for split in ("all", "test"):
        if previous[split]["optimized"] != report[split]["optimized"]:
            raise ValueError(f"{split} 优化版指标与历史结果不同")
    if (archive/"optimized.csv").read_bytes() != (output/"optimized.csv").read_bytes():
        raise ValueError("复跑的优化版 CSV 与历史结果不一致")
    return {"available": True, "metrics_verified": True, "optimized_csv_byte_identical": True}


def _write_changes(path, changes, points, events, truth):
    """Keep algorithm features and post-hoc GT assignments in separate columns."""
    matches = {mode: {(f, row[2]): pid for (f, pid), row in rows.items() if row[2]}
               for mode, rows in events.items()}
    features = sorted({field.name for change in changes.values() for field in fields(change)}
                      - {"action", "reason"})
    attrs = ("matched", "person_id", "error_cm", "x_cm", "y_cm", "raw_x_cm", "raw_y_cm",
             "score", "recovered")
    columns = ["split", "frame", "track", "action", "reason", "shift_cm"]
    columns.extend(f"{mode}_{attr}" for mode in MODES for attr in attrs)
    with path.open("w", newline="", encoding="utf-8-sig") as fp:
        writer = csv.writer(fp)
        writer.writerow(columns + [f"feature_{name}" if name in columns else name for name in features])
        for k, change in sorted(changes.items()):
            f, _ = k
            split = next(name for name, frames in SPLITS.items() if name != "all" and f in frames)
            old, new = (index.get(k) for index in points)
            label = (old or new).label
            shift = dist(old.position, new.position) if old and new else ""
            row = [split, f, label, change.action, change.reason, shift]
            for mode, p in zip(MODES, (old, new)):
                pid = matches[mode].get((f, label))
                error = dist(truth[f][pid], p.position) if pid is not None else ""
                row.extend([int(pid is not None), pid, error])
                row.extend([*p.position, *p.world, p.group.score, int(p.recovered)] if p else [""]*6)
            writer.writerow(row + [getattr(change, name, "") for name in features])


def _smooth_audit(points, events, truth):
    """Use identical, uninterrupted three-sample matches in both outputs.

    Compare second differences to GT so genuine turning is not penalized as jitter.
    Exclude gaps and identity transitions from the smoothing comparison.
    """
    shared = {(f,pid): row[2] for (f,pid),row in events["optimized"].items()
              if row[2] and events["consistent"][f,pid][2] == row[2]}
    triples = [(f,pid,int(label[1:])) for (f,pid),label in shared.items()
               if shared.get((f-1,pid)) == label and shared.get((f+1,pid)) == label]
    audit = {"triples":len(triples)}
    if not triples:
        return audit
    gt = np.array([[truth[t][pid] for t in (f-1,f,f+1)] for f,pid,_ in triples])
    for name,index in zip(MODES,points):
        pred = np.array([[index[t,key].position for t in (f-1,f,f+1)] for f,_,key in triples])
        error = pred-gt
        acceleration = np.diff(error, n=2, axis=1)
        audit[name] = dict(mean_center_error_cm=float(np.linalg.norm(error[:,1],axis=1).mean()),
                           mean_second_difference_error=float(np.linalg.norm(acceleration,axis=2).mean()))
    return audit


def evaluate(cfg, optimized, consistent, changes, output, threshold, archive=None):
    """Evaluate full-sequence outputs with all split boundaries reset for scoring."""
    if cfg["name"] != MULTIVIEWX.dataset or cfg.get("frame_step", 1) != 1:
        raise ValueError("请输入 MultiviewX 数据集和步长 1")
    if archive is not None and output.resolve() == archive.resolve():
        raise ValueError("请单独保存结果，不能覆盖上次优化版")
    points = _verify(optimized, consistent, changes)
    truth = load_track_truth(cfg, MULTIVIEWX.frames)
    if len(truth) != len(MULTIVIEWX.frames):
        raise ValueError("MultiviewX 标注不完整")
    output.mkdir(parents=True, exist_ok=True)
    settings = dict(dataset=cfg["name"], occupancy_threshold=threshold, match_cm=GATE_CM,
                    frame_step=MULTIVIEWX.frames.step, offline=True, delta="consistent - optimized",
                    evaluation="same-sequence retest", new_track_ids=False)
    report = {"settings": settings}
    event_rows = []
    for split, frames in SPLITS.items():
        part = report[split] = dict(first=frames[0], last=frames[-1])
        events = {}
        for mode, result in zip(MODES, (optimized, consistent)):
            part[mode], events[mode] = _measure(cfg, frames, truth, result)
        delta = part["delta"] = {k: part["consistent"][k]-part["optimized"][k] for k in COUNTS}
        part["goal_met"] = _goal_met(delta)
        part["smooth_audit"] = _smooth_audit(points, events, truth)
        part["changes"] = dict(Counter(v.action for (f, _), v in changes.items() if f in frames))
        after = events["consistent"]
        rows = [(split, f, pid, *row, *after[f, pid])
                for (f, pid), row in events["optimized"].items() if row != after[f, pid]]
        event_rows.extend(rows)
        part["changed_event_rows"] = len(rows)
        if split == "all":
            _write_changes(output/"consistency_changes.csv", changes, points, events, truth)
        if split == "test":
            _unmatched(output/"test_unmatched.csv", truth, consistent, after, frames,
                       part["consistent"]["fp"])
    with (output/"consistency_events.csv").open("w", newline="", encoding="utf-8-sig") as fp:
        writer = csv.writer(fp)
        writer.writerow(["split", "frame", "person_id"] + [
            f"{mode}_{field}" for mode in MODES
            for field in ("prev_frame", "prev_track", "track", "event")])
        writer.writerows(event_rows)
    export_tracks(output/"optimized.csv", optimized)
    export_tracks(output/"consistent.csv", consistent)
    report["archive"] = _check_archive(archive, report, output)
    passed = all(report[name]["goal_met"] for name in ("all", "test"))
    report["preferred_mode"] = "consistent" if passed else "optimized"
    (output/"consistency_metrics.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    return report


def main():
    from app.ground_consistency import refine_tracks

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--ground", type=Path, help="MultiviewX occupancy and optimized archive")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cfg = load_config_file(args.config)["datasets"][MULTIVIEWX.dataset]
    ground = Path(args.ground or cfg.get("ground_dir") or args.config.resolve().parents[1]/"MultiviewX地面占据")
    inputs = {k: v for k, v in cfg.items() if k != "annotation_dir"}
    store = inference_input(ground, MULTIVIEWX.dataset)
    optimized = build_tracks(store, reid_config=inputs, recover="optimized")
    consistent, changes = refine_tracks(optimized, store, inputs)
    report = evaluate(cfg, optimized, consistent, changes, args.output, store.threshold, ground)
    for split in SPLITS:
        part = report[split]
        print(split, part["delta"], "changes", part["changes"], "goal_met", part["goal_met"])
    print(report["archive"], "preferred_mode", report["preferred_mode"])


if __name__ == "__main__":
    main()
