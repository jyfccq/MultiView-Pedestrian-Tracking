"""Audit offline MultiviewX YOLO11s 640 + YOLO26s 1280 gap recovery."""
import argparse
import csv
from dataclasses import replace
import json
from math import dist
from pathlib import Path
from tempfile import TemporaryDirectory

from app.config_loader import load_config_file
from app.detection_eval import CONFIG
from app.ground_spec import MULTIVIEWX
from app.ground_tracking import build_tracks, export_tracks
from app.track_eval import GATE_CM, load_track_truth
from ground_adaptive_eval import _measure, _unmatched
from ground_consistency_eval import SPLITS, _index
from ground_recovery_eval import COUNTS, inference_input


MODES = ("consistent", "dual")


def _verify(consistent, dual, additions):
    """Only registered observations inside existing gaps may be added."""
    before, after = _index(consistent), _index(dual)
    if consistent.paths.keys() != dual.paths.keys():
        raise ValueError("协同检测改变了原有轨迹编号")
    if not before.keys() <= after.keys() or after.keys() - before.keys() != additions.keys():
        raise ValueError("原有轨迹点缺失或补点记录不一致")
    for key, point in before.items():
        if replace(after[key], gap=point.gap) != point:
            raise ValueError(f"原观测 {key} 被修改")
    for (frame, key), change in additions.items():
        path = consistent.paths[key]
        if not path[0].frame < frame < path[-1].frame:
            raise ValueError(f"R{key} 第 {frame} 帧的补点超出轨迹首尾")
        if change.action != "fill" or not after[frame, key].recovered:
            raise ValueError(f"R{key} 第 {frame} 帧的恢复标记错误")
    return after


def _goal_met(delta):
    return (delta["fn"] < 0 and delta["fragments"] < 0
            and all(delta[k] <= 0 for k in ("fp", "switches", "relink_switches")))


def _check_archive(archive, report, output):
    if archive is None:
        return {"available": False}
    previous = json.loads((archive/"consistency_metrics.json").read_text(encoding="utf-8-sig"))
    for field in ("dataset", "occupancy_threshold", "match_cm", "frame_step"):
        if previous["settings"][field] != report["settings"][field]:
            raise ValueError(f"与多视角校验存档的评估条件不同 {field}")
    for split in SPLITS:
        if previous[split]["consistent"] != report[split]["consistent"]:
            raise ValueError(f"{split} 多视角校验指标与存档不同")
    if (archive/"consistent.csv").read_bytes() != (output/"consistent.csv").read_bytes():
        raise ValueError("多视角校验 CSV 与存档不符")
    return {"available": True, "metrics_verified": True, "consistent_csv_byte_identical": True}


def _write_changes(path, additions, points, matches, truth):
    """Record real camera evidence separately from post-hoc assignment to GT."""
    with path.open("w", newline="", encoding="utf-8-sig") as fp:
        writer = csv.writer(fp)
        writer.writerow(["split", "frame", "track", "action", "reason", "cameras", "quality",
                         "evidence", "score", "cosine", "x_cm", "y_cm", "raw_x_cm", "raw_y_cm",
                         "dual_matched", "dual_person_id", "dual_error_cm"])
        for k, change in sorted(additions.items()):
            frame, _ = k
            split = next(s for s, fs in SPLITS.items() if s != "all" and frame in fs)
            p = points[k]
            pid = matches.get((frame, p.label))
            error = dist(p.position, truth[frame][pid]) if pid is not None else None
            writer.writerow([split, frame, p.label, change.action, change.reason, change.cameras,
                             change.quality, change.evidence, p.group.score, p.similarity,
                             *p.position, *p.world, int(pid is not None), pid, error])


def evaluate(cfg, consistent, dual, additions, output, threshold, archive=None):
    """Score completed tracks. Only the evaluation step can access annotations."""
    if cfg["name"] != MULTIVIEWX.dataset or cfg.get("frame_step", 1) != 1:
        raise ValueError("需要步长为 1 的 MultiviewX 数据")
    if archive is not None and output.resolve() == archive.resolve():
        raise ValueError("不能覆盖多视角校验存档")
    points = _verify(consistent, dual, additions)
    truth = load_track_truth(cfg, MULTIVIEWX.frames)
    if set(truth) != set(MULTIVIEWX.frames):
        raise ValueError("MultiviewX 标注不完整")
    settings = dict(dataset=cfg["name"], occupancy_threshold=threshold, match_cm=GATE_CM,
                    frame_step=MULTIVIEWX.frames.step, offline=True, delta="dual - consistent",
                    evaluation="same-sequence retest", new_track_ids=False,
                    primary="YOLO11s 640", auxiliary="YOLO26s 1280", cross_check="YOLO11s 1280")
    report = {"settings": settings}
    event_rows = []
    for split, frames in SPLITS.items():
        part = report[split] = dict(first=frames[0], last=frames[-1])
        part["consistent"], before = _measure(cfg, frames, truth, consistent)
        part["dual"], after = _measure(cfg, frames, truth, dual)
        delta = part["delta"] = {k: part["dual"][k]-part["consistent"][k] for k in COUNTS}
        part["goal_met"] = _goal_met(delta)
        matches = {(f, r[2]): pid for (f, pid), r in after.items() if r[2]}
        added = [(f, points[f, k].label) for f, k in additions if f in frames]
        part["changes"] = {"fill": len(added)}
        part["added_matched"] = sum(k in matches for k in added)
        part["added_unmatched"] = len(added) - part["added_matched"]
        # Distinguish new detections from existing matches displaced by a new point.
        part["reassigned"] = sum(bool(row[2] and row[2] != after[k][2]) for k, row in before.items())
        rows = [(split, f, pid, *row, *after[f, pid])
                for (f, pid), row in before.items() if row != after[f, pid]]
        event_rows.extend(rows)
        part["changed_event_rows"] = len(rows)
        if split == "all":
            full_matches = matches
        if split == "test":
            test_events = after

    # Do not overwrite a previous valid run if the archived baseline fails verification.
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as temp:
        stage = Path(temp)
        export_tracks(stage/"consistent.csv", consistent)
        report["archive"] = _check_archive(archive, report, stage)
        export_tracks(stage/"dual.csv", dual)
        _write_changes(stage/"dual_changes.csv", additions, points, full_matches, truth)
        _unmatched(stage/"test_unmatched.csv", truth, dual, test_events, SPLITS["test"],
                   report["test"]["dual"]["fp"])
        with (stage/"dual_events.csv").open("w", newline="", encoding="utf-8-sig") as fp:
            writer = csv.writer(fp)
            writer.writerow(["split", "frame", "person_id"] + [
                f"{mode}_{field}" for mode in MODES
                for field in ("prev_frame", "prev_track", "track", "event")])
            writer.writerows(event_rows)
        passed = all(report[split]["goal_met"] for split in ("all", "test"))
        report["preferred_mode"] = "dual" if passed else "consistent"
        metrics = stage/"dual_metrics.json"
        metrics.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False),
                           encoding="utf-8")
        for path in stage.glob("*.csv"):
            path.replace(output/path.name)
        metrics.replace(output/metrics.name)
    return report


def _controls(inputs, store, consistent):
    """Hold anchors, gates, assignment and crop model fixed across controls."""
    from app.ground_dual import _recover

    results = {}
    for source in (None, ("YOLO11s", 1280), ("YOLO26s", 640), ("YOLO26s", 1280)):
        title = f"{source[0]} {source[1]}" if source else "YOLO11s 640 only"
        print("Control", title, flush=True)
        result, additions = _recover(consistent, store, inputs, source)
        _verify(consistent, result, additions)
        results[title] = result
    return results


def _score_controls(cfg, controls, report, output):
    # These experiments never choose a tracking mode or overwrite the main metrics.
    truth = load_track_truth(cfg, MULTIVIEWX.frames)
    data = {}
    for split, frames in SPLITS.items():
        baseline = report[split]["consistent"]
        data[split] = {"consistent": baseline}
        for name, result in controls.items():
            data[split][name], _ = _measure(cfg, frames, truth, result)
        data[split]["dual + cross-check"] = report[split]["dual"]
    with (output/"ablation.csv").open("w", newline="", encoding="utf-8-sig") as fp:
        writer = csv.writer(fp)
        columns = ("fp", "fn", "fragments", "switches", "relink_switches", "idf1", "median_cm")
        writer.writerow(["split", "auxiliary_or_control", *columns])
        for split, table in data.items():
            for name, scores in table.items():
                writer.writerow([split, name, *(scores[k] for k in columns)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--ground", type=Path, help="MultiviewX occupancy directory")
    parser.add_argument("--archive", type=Path, help="Previous multi-view consistency directory")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ablation", action="store_true",
                        help="Also compare primary-only, YOLO11s 1280 and YOLO26s 640 recovery")
    args = parser.parse_args()
    cfg = load_config_file(args.config)["datasets"][MULTIVIEWX.dataset]
    ground = Path(args.ground or cfg.get("ground_dir") or args.config.resolve().parents[1]/"MultiviewX地面占据")
    archive = args.archive or ground.parent/"MultiviewX一致性校验"
    if args.output.resolve() in (ground.resolve(), archive.resolve()):
        parser.error("请使用独立的输出目录，避免覆盖上一轮实验结果")

    from app.ground_consistency import refine_tracks
    from app.ground_dual import dual_tracks

    inputs = {k: v for k, v in cfg.items() if k != "annotation_dir"}
    store = inference_input(ground, MULTIVIEWX.dataset)
    optimized = build_tracks(store, reid_config=inputs, recover="optimized")
    consistent, _ = refine_tracks(optimized, store, inputs)
    dual, additions = dual_tracks(consistent, store, inputs)
    controls = _controls(inputs, store, consistent) if args.ablation else None
    report = evaluate(cfg, consistent, dual, additions, args.output, store.threshold, archive)
    if controls:
        _score_controls(cfg, controls, report, args.output)
    for split in SPLITS:
        part = report[split]
        print(split, part["delta"], "changes", part["changes"], "unmatched", part["added_unmatched"],
              "reassigned", part["reassigned"], "goal_met", part["goal_met"])
    print(report["archive"], "preferred_mode", report["preferred_mode"])


if __name__ == "__main__":
    main()
