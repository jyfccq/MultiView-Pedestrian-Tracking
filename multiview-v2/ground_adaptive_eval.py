"""Compare adaptive and optimized recovery on Wildtrack or MultiviewX."""
import argparse
import csv
from dataclasses import fields
import json
from math import dist
from pathlib import Path

from app.config_loader import load_config_file
from app.detection_eval import CONFIG
from app.ground_spec import spec_for
from app.ground_tracking import export_tracks
from app.track_eval import GATE_CM, load_track_truth
from ground_recovery_eval import COUNTS, _verify_filter, inference_input, split_frames
from ground_reid_eval import _events
from ground_track_eval import _inside, score


def _check_archive(archive, report, output):
    """Require the previous control to reproduce whenever its archive is available."""
    if archive is None or not archive.exists():
        return {"available": False}
    old = json.loads((archive/"recovery_metrics.json").read_text(encoding="utf-8-sig"))
    if old["settings"]["dataset"] != report["settings"]["dataset"]:
        raise ValueError("历史对照与当前数据集不同")
    for split in split_frames(spec_for(report["settings"]["dataset"]).frames):
        for mode in ("strict_reid", "legacy", "optimized"):
            if old[split][mode] != report[split][mode]:
                raise ValueError(f"{split}/{mode} 与上一版断点恢复指标不一致")
    if (archive/"optimized.csv").read_bytes() != (output/"optimized.csv").read_bytes():
        raise ValueError("优化版轨迹与上一版存档不一致")
    return {"available": True, "metrics_verified": True, "optimized_csv_byte_identical": True}


def _write_points(path, points, decisions, before, after, splits):
    """One row per decision. Store the features separately from the reference matches."""
    matches = [{(f, row[2]): pid for (f, pid), row in events.items() if row[2]}
               for events in (before, after)]
    columns = ["split", "frame", "track", "probability", "cosine", "x_cm", "y_cm",
               "kept", "optimized_matched", "adaptive_matched", "optimized_person_id",
               "adaptive_person_id", "reason"]
    features = [field.name for field in fields(next(iter(decisions.values())))
                if field.name not in ("keep", "reason")] if decisions else []
    with path.open("w", newline="", encoding="utf-8-sig") as fp:
        w = csv.writer(fp)
        w.writerow(columns + ["feature_"+k if k in columns else k for k in features])
        for (f, key), decision in sorted(decisions.items()):
            s = points[f, key]
            split = next(n for n, fs in splits.items() if n != "all" and f in fs)
            old, new = (m.get((f, s.label), "") for m in matches)
            w.writerow([split, f, s.label, s.group.score, s.similarity, *s.position,
                        int(decision.keep), int(old != ""), int(new != ""), old, new,
                        decision.reason, *(getattr(decision, k) for k in features)])


def _measure(cfg, frames, truth, result):
    bounds = spec_for(cfg["name"]).bounds
    stats = score(cfg, result, frames, labels=truth)
    events = _events(frames, truth, result, stats, dataset=cfg["name"])
    recovered = {(f, s.label) for f in frames for s in result.by_frame[f]
                 if s.recovered and _inside(s, bounds)}
    hits = sum((f, row[2]) in recovered for (f, _), row in events.items())
    stats.update(recovered=len(recovered), recovered_matched=hits,
                 recovered_unmatched=len(recovered)-hits)
    return stats, events


def _unmatched(path, truth, optimized, events, frames, expected):
    """Classify test errors only after one-to-one assignment, never for recovery."""
    matched = {(f, row[2]) for (f, _), row in events.items() if row[2]}
    spec = spec_for(optimized.dataset)
    count = 0
    with path.open("w", newline="", encoding="utf-8-sig") as fp:
        w = csv.writer(fp)
        w.writerow(["frame","track","recovered","score","nearest_gt_cm",
                    "nearest_raw_gt_cm","smoothing_shift_cm","reason"])
        for f in frames:
            gt = tuple(truth[f].values())
            for p in optimized.by_frame[f]:
                if (f, p.label) in matched or not _inside(p, spec.bounds):
                    continue
                near = min((dist(q, p.position) for q in gt), default=None)
                raw = min((dist(q, p.world) for q in gt), default=None)
                reason = ("范围内标注已被匹配" if near is not None and near <= GATE_CM else
                          "原始点在范围内，平滑后超出" if raw is not None and raw <= GATE_CM else
                          "原始点与平滑点均超出范围")
                w.writerow([f,p.label,int(p.recovered),p.group.score,near,raw,
                            dist(p.position, p.world),reason])
                count += 1
    if count != expected:
        raise ValueError("误检逐点核对不一致")


def evaluate(cfg, legacy, strict, optimized, adaptive, decisions, output, threshold, archive=None,
             motion=None):
    """Compare final tracks. Only this stage has access to ground-truth labels."""
    if archive is not None and output.resolve() == archive.resolve():
        raise ValueError("请将复测结果保存到历史存档以外的目录")
    dataset = cfg["name"]
    spec = spec_for(dataset)
    if any(tracks.dataset != dataset for tracks in (legacy, strict, optimized, adaptive)):
        raise ValueError("评估数据集与轨迹不符")
    splits = split_frames(spec.frames)
    _verify_filter(legacy, strict, optimized, dataset)
    points, kept = _verify_filter(optimized, strict, adaptive, dataset)
    if decisions.keys() != {k for k, s in points.items() if s.recovered}:
        raise ValueError("自适应决策与优化版的恢复点不对应")
    if any(d.keep != (k in kept) for k, d in decisions.items()):
        raise ValueError("自适应决策与实际保留的轨迹不一致")

    truth = load_track_truth(cfg, spec.frames)
    if len(truth) != len(spec.frames):
        raise ValueError(f"{dataset} 标注不完整")

    output.mkdir(parents=True, exist_ok=True)
    report = {"settings": dict(dataset=dataset, occupancy_threshold=threshold,
                               match_cm=GATE_CM, frame_step=spec.frames.step, offline=True,
                               regular_observations_unchanged=True, original_ids_unchanged=True,
                               evaluation=("same-sequence development retest" if dataset == "Wildtrack"
                                           else "transfer of Wildtrack recovery rules"),
                               delta="adaptive - optimized")}
    models = dict(strict_reid=strict, legacy=legacy, optimized=optimized, adaptive=adaptive)
    changes = []
    for split, frames in splits.items():
        part = report[split] = dict(first=frames[0], last=frames[-1])
        events = {}
        for mode, result in models.items():
            part[mode], events[mode] = _measure(cfg, frames, truth, result)
        delta = part["delta"] = {k: part["adaptive"][k]-part["optimized"][k] for k in COUNTS}
        part["goal_met"] = delta["fp"] < 0 and all(
            delta[k] <= 0 for k in ("fragments", "switches", "relink_switches"))
        part["no_extra_misses"] = delta["fn"] <= 0
        before, after = events["optimized"], events["adaptive"]
        changed = [(split, f, pid, *row, *after[f, pid])
                   for (f, pid), row in before.items() if row != after[f, pid]]
        part["changed_event_rows"] = len(changed)
        changes.extend(changed)
        if split == "all":
            _write_points(output/"adaptive_points.csv", points, decisions, before, after, splits)
        if split == "test":
            _unmatched(output/"test_unmatched.csv", truth, optimized, before, frames,
                       part["optimized"]["fp"])
        if motion is not None:
            stats = part["motion"] = score(cfg, motion, frames, labels=truth)
            _events(frames, truth, motion, stats, dataset=dataset)
    with (output/"adaptive_changes.csv").open("w", newline="", encoding="utf-8-sig") as fp:
        w = csv.writer(fp)
        w.writerow(["split", "frame", "person_id"] + [
            f"{mode}_{field}" for mode in ("optimized", "adaptive")
            for field in ("prev_frame", "prev_track", "track", "event")])
        w.writerows(changes)
    export_tracks(output/"optimized.csv", optimized)
    export_tracks(output/"adaptive.csv", adaptive)
    report["archive"] = _check_archive(archive, report, output)
    if motion is not None:
        comparison = {"settings": {"dataset": dataset, "occupancy_threshold": threshold}}
        for name in splits:
            row = report[name]
            comparison[name] = {k: row[k] for k in ("first", "last", "motion", "strict_reid")}
            comparison[name]["reid"] = row["legacy"]
        (output/"reid_metrics.json").write_text(
            json.dumps(comparison, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    (output/"adaptive_metrics.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    return report


def main():
    from app.ground_tracking import (adaptive_decisions, adaptive_recovery, build_tracks,
                                     optimized_recovery, without_recovery)

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--dataset", choices=("Wildtrack", "MultiviewX"), default="Wildtrack")
    parser.add_argument("--ground", type=Path, help="Folder containing metrics.json and occupancy.npz")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--archive", type=Path, help="Previous optimized recovery result folder")
    args = parser.parse_args()
    cfg = load_config_file(args.config)["datasets"][args.dataset]
    spec = spec_for(args.dataset)
    project = args.config.resolve().parents[1]
    cfg["ground_dir"] = str(args.ground or cfg.get("ground_dir") or project/f"{args.dataset}地面占据")
    if cfg["name"] != args.dataset or cfg["frame_step"] != spec.frames.step:
        raise ValueError(f"{args.dataset} 数据集名称或帧号步长不正确")
    archive = args.archive
    if archive is None and args.dataset == "Wildtrack":
        archive = project/"Wildtrack断点优化"
    inputs = {k: v for k, v in cfg.items() if k != "annotation_dir"}
    store = inference_input(Path(cfg["ground_dir"]), args.dataset)
    motion = build_tracks(store) if args.dataset == "MultiviewX" else None
    legacy = build_tracks(store, reid_config=inputs, recover="legacy")
    strict = without_recovery(legacy)
    optimized = optimized_recovery(legacy)
    decisions = adaptive_decisions(optimized)
    adaptive = adaptive_recovery(optimized, decisions=decisions)
    report = evaluate(cfg, legacy, strict, optimized, adaptive, decisions, args.output,
                      store.threshold, archive, motion=motion)
    for split in split_frames(spec.frames):
        part = report[split]
        print(split, json.dumps(part["delta"]), "goal_met", part["goal_met"],
              "changed_event_rows", part["changed_event_rows"])
    print(report["archive"])


if __name__ == "__main__":
    main()
