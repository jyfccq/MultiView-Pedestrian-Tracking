"""Compare WILDTRACK gap filters with the original ReID run. No threshold fitting."""
import argparse
import csv
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from app.auto_eval import position_cm
from app.config_loader import load_config_file
from app.detection_eval import CONFIG
from app.ground_eval import FRAMES, peaks
from app.ground_spec import spec_for
from app.ground_tracking import export_tracks
from app.ground_tracking import BOUNDARY_CM, WEAK_SCORE, CONTEXT_STEPS, MIN_OBSERVATIONS, SUPPORT_SCORE
from app.track_eval import GATE_CM
from ground_reid_eval import _events
from ground_track_eval import _inside, score


def split_frames(frames):
    return dict(all=frames, train=frames[:280], validation=frames[280:320], test=frames[320:])


SPLITS = split_frames(FRAMES)
COUNTS = ("fp", "fn", "matched", "paired", "switches", "fragments", "relink_switches",
          "recovered", "recovered_matched", "recovered_unmatched")


def inference_input(root, dataset="Wildtrack"):
    """The desktop store also reads a reference overlay. Avoid that in evaluation."""
    spec = spec_for(dataset)
    frames = spec.frames
    threshold = float(json.loads((root/"metrics.json").read_text(encoding="utf-8-sig"))["threshold"])
    with np.load(root/"occupancy.npz", allow_pickle=False) as archive:
        if not np.array_equal(archive["frames"], frames):
            raise ValueError(f"占据图帧号与 {dataset} 不符")
        data = archive["prob"]
    if data.shape != (len(frames), *spec.shape) or not .01 <= threshold <= 1:
        raise ValueError("占据图尺寸或阈值不正确")

    def probability(f):
        return data[frames.index(f)].astype(np.float32)

    def predict(f, cutoff=threshold):
        return peaks(probability(f), cutoff, dataset=dataset)

    return SimpleNamespace(dataset=dataset, frames=tuple(frames), threshold=threshold, root=root,
                           probability=probability, predict=predict)


def _check(result, dataset="Wildtrack"):
    """Cross-check the two indexes, the sampling gaps and unique peak usage."""
    frames = spec_for(dataset).frames
    if not result.reid or tuple(result.frames) != tuple(frames) or result.step != frames.step:
        raise ValueError(f"需要完整的 {dataset} {len(frames)} 帧 ReID 轨迹")
    points = {}
    for key, path in result.paths.items():
        last = None
        for s in path:
            if (s.track_id != key or s.frame not in frames or
                    (last is not None and last >= s.frame) or
                    s.gap != (0 if last is None else (s.frame-last)//result.step-1)):
                raise ValueError(f"轨迹 {key} 的编号、顺序或缺口错误")
            points[s.frame, s.track_id] = s
            last = s.frame
    total = 0
    for f in frames:
        seen = set()
        for s in result.by_frame[f]:
            if s != points.get((f, s.track_id)) or s.group.label in seen:
                raise ValueError(f"第 {f} 帧的索引不一致或重复使用观测点")
            seen.add(s.group.label)
            total += 1
    if total != len(points):
        raise ValueError("轨迹索引缺少观测点")
    return points


def _verify_filter(legacy, strict, optimized, dataset="Wildtrack"):
    checks = [_check(r, dataset) for r in (legacy, strict, optimized)]
    original, regular, kept = checks
    for r in (strict, optimized):
        if set(r.paths) != set(legacy.paths):
            raise ValueError("优化改变了原有轨迹的编号集合")
    if set(regular) != {k for k, p in original.items() if not p.recovered}:
        raise ValueError("无恢复结果与常规点不一致")
    if not regular.keys() <= kept.keys() <= original.keys():
        raise ValueError("优化增加了额外点或去掉了常规点")
    for subset in (regular, kept):
        for k, s in subset.items():
            old = original[k]
            if (s.group != old.group or s.position != old.position or s.label != old.label
                    or s.recovered != old.recovered or s.similarity != old.similarity):
                raise ValueError(f"{s.label} 在第 {s.frame} 帧的观测、外观或位置改变")
    return original, kept


def _archive_check(archive, report, output):
    """The previous run is a control, never an input to the association step."""
    if not archive or not (archive/"reid_metrics.json").is_file():
        return {"available": False}
    previous = json.loads((archive/"reid_metrics.json").read_text(encoding="utf-8-sig"))
    for split in ("all", "validation", "test"):
        for source, key in (("reid", "legacy"), ("strict_reid", "strict_reid")):
            for name, value in previous[split][source].items():
                actual = report[split][key][name]
                if value != actual and not (isinstance(value, float) and
                                            abs(value-actual) < 1.e-10):
                    raise ValueError(f"历史结果不一致 {split}/{key}/{name}")
    status = {"available": True, "metrics_verified": True}
    if (archive/"reid.csv").is_file():
        old, new = archive/"reid.csv", output/"legacy.csv"
        status["legacy_csv_byte_identical"] = old.read_bytes() == new.read_bytes()
        if not status["legacy_csv_byte_identical"]:
            # An updated exporter may append columns or rename the source.
            def records(path):
                with path.open(encoding="utf-8-sig", newline="") as fp:
                    rows = csv.reader(fp)
                    next(rows)
                    return [row[:10]+row[11:13] for row in rows]
            if records(old) != records(new):
                raise ValueError("旧版轨迹与存档中的编号、位置或恢复结果不一致")
        status["legacy_csv_verified"] = True
    return status


def _audit_rows(original, kept, legacy, optimized, events, output):
    """One row per original recovery. Do not sum whole-track differences across rows."""
    matches = [{(f, record[2]): pid for (f, pid), record in rows.items() if record[2]}
               for rows in events]
    with (output/"recovery_points.csv").open("w", newline="", encoding="utf-8-sig") as fp:
        w = csv.writer(fp)
        w.writerow(["split", "frame", "track", "probability", "cosine", "x_cm", "y_cm",
                    "kept", "legacy_matched", "optimized_matched", "legacy_person_id",
                    "optimized_person_id", "legacy_track_points", "optimized_track_points",
                    "legacy_track_gap_samples", "optimized_track_gap_samples"])
        for (f, key), s in sorted(original.items()):
            if not s.recovered:
                continue
            split = next(n for n, fs in SPLITS.items() if n != 'all' and f in fs)
            before, after = (m.get((f, s.label), "") for m in matches)
            paths = legacy.paths[key], optimized.paths[key]
            w.writerow([split, f, s.label, s.group.score, s.similarity, *s.position,
                        int((f, key) in kept), int(before != ""), int(after != ""), before, after,
                        *map(len, paths), *(sum(p.gap for p in path) for path in paths)])


def evaluate(cfg, legacy, strict, optimized, output, threshold, archive=None):
    """Only after the three runs are complete do we open annotation files."""
    original, kept = _verify_filter(legacy, strict, optimized)
    truth = {}
    for f in FRAMES:
        path = Path(cfg["annotation_dir"])/f"{f:0{cfg.get('frame_digits', 8)}d}.json"
        people = json.loads(path.read_text(encoding="utf-8-sig"))
        truth[f] = {p["personID"]: position_cm(p["positionID"]) for p in people}
    report = {"settings": dict(dataset="Wildtrack", occupancy_threshold=threshold,
                               match_cm=GATE_CM, frame_step=FRAMES.step, offline=True,
                               regular_observations_unchanged=True, original_ids_unchanged=True,
                               evaluation="same-sequence retest after revising the first trial",
                               filter=dict(boundary_cm=BOUNDARY_CM, weak_score=WEAK_SCORE,
                                           context_steps=CONTEXT_STEPS, min_observations=MIN_OBSERVATIONS,
                                           support_score=SUPPORT_SCORE),
                               delta="optimized - legacy")}
    output.mkdir(exist_ok=True, parents=True)
    changes = []
    for split, frames in SPLITS.items():
        part = report[split] = dict(first=frames[0], last=frames[-1])
        events = {}
        for key, result in (("strict_reid", strict), ("legacy", legacy), ("optimized", optimized)):
            stats = part[key] = score(cfg, result, frames)
            rows = events[key] = _events(frames, truth, result, stats)
            recovered = {(f, s.label) for f in frames for s in result.by_frame[f]
                         if _inside(s) and s.recovered}
            hit = sum((f, row[2]) in recovered for (f, _), row in rows.items())
            stats.update(recovered=len(recovered), recovered_matched=hit,
                         recovered_unmatched=len(recovered)-hit)
        delta = part["delta"] = {k: part["optimized"][k]-part["legacy"][k] for k in COUNTS}
        part["goal_met"] = delta["fp"] < 0 and all(
            delta[k] <= 0 for k in ("fragments", "switches", "relink_switches"))
        before, after = events["legacy"], events["optimized"]
        for (f, pid), a in before.items():
            b = after[f, pid]
            if a != b:
                changes.append((split, f, pid, *a, *b))
        if split == "all":
            _audit_rows(original, kept, legacy, optimized, (before, after), output)
    with (output/"recovery_changes.csv").open("w", newline="", encoding="utf-8-sig") as fp:
        w = csv.writer(fp)
        w.writerow(["split", "frame", "person_id"] + [
            f"{mode}_{field}" for mode in ("legacy", "optimized")
            for field in ("prev_frame", "prev_track", "track", "event")])
        w.writerows(changes)
    export_tracks(output/"legacy.csv", legacy)
    export_tracks(output/"optimized.csv", optimized)
    report["archive"] = _archive_check(archive, report, output)
    (output/"recovery_metrics.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    return report


def main():
    from app.ground_tracking import build_tracks, optimized_recovery, without_recovery

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--archive", type=Path, help="Previous WILDTRACK ReID result folder")
    args = parser.parse_args()
    cfg = load_config_file(args.config)["datasets"]["Wildtrack"]
    project = args.config.resolve().parents[1]
    cfg.setdefault("ground_dir", str(project/"Wildtrack地面占据"))
    if cfg["frame_step"] != FRAMES.step:
        raise ValueError("Wildtrack 原始帧号步长应为 5")
    inputs = {k: v for k, v in cfg.items() if k != "annotation_dir"}
    store = inference_input(Path(cfg["ground_dir"]))
    legacy = build_tracks(store, reid_config=inputs, recover="legacy")
    strict = without_recovery(legacy)
    optimized = optimized_recovery(legacy)
    report = evaluate(cfg, legacy, strict, optimized, args.output, store.threshold,
                      args.archive or project/"Wildtrack地面重识别")
    for split in SPLITS:
        print(split, json.dumps(report[split]["delta"]), "goal_met", report[split]["goal_met"])
    print(report["archive"])


if __name__ == "__main__":
    main()
