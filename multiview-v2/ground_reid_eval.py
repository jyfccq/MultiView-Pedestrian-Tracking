"""Offline WILDTRACK ground ReID comparison. Labels are used only after association."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from app.auto_eval import position_cm
from app.config_loader import load_config_file
from app.detection_eval import CONFIG
from app.ground_eval import FRAMES
from app.ground_spec import spec_for
from app.ground_store import GroundStore
from app.track_eval import GATE_CM, _assign
from ground_track_eval import _inside, score

SPLITS = {"all": FRAMES, "validation": FRAMES[280:320], "test": FRAMES[320:]}
COLUMNS = ("split", "frame", "person_id", "x_cm", "y_cm",
           "motion_prev_frame", "motion_prev_id", "motion_id", "motion_event",
           "reid_prev_frame", "reid_prev_id", "reid_id", "reid_event", "comparison")
PAIRED = {"stable", "switch"}
RELINK = {"relink", "relink_switch"}
PROTOCOL = """# Wildtrack 地面占据跟踪的 ReID 对照实验

motion 只做运动关联，strict_reid 在同一固定阈值下增加外观关联，reid 在此基础上还允许在前后都有外观支持的缺口内恢复真实低概率峰。普通峰使用原验证阈值，恢复峰取 0.10 至普通阈值之间，不包含上界。recovered 统计恢复的观测数，recovered_matched 统计其中通过逐帧标注匹配的观测数。比较 motion 与 strict_reid 可检查外观关联本身的作用。逐人事件与案例表对比的是 motion 与 reid。

两种模式均使用同一套地面概率图。沿用运动跟踪的 G 编号与加入外观特征的 R 编号独立生成，数值相同不表示同一人。建轨和关联不使用人工标注。两种模式先分别对 0–1995 的 400 个同步时刻完整离线处理，之后才以人工标注复核。采样间隔为 5 个原始帧号。all 包含所有 400 个时刻，validation 为 1400–1595 的 40 个时刻，test 为 1600–1995 的 80 个时刻。分段保留已有轨迹和离线平滑结果，首帧不跨段统计事件。全段结果包含训练时段，不能当作独立测试结果。

## 逐帧位置和换号

- 取跟踪输出的平滑坐标。两组均只评估 X ∈ [−300, 900) cm、Y ∈ [−900, 2700) cm 的观测。每帧在 50 cm 以内含边界做一对一匹配，先最大化匹配数，再最小化距离和。位置误差 median_cm 为已匹配点距离的中位数。fp 是未匹配的预测点数，fn 是未匹配的标注数。tracks 是该段内出现的跟踪编号数，同一人可能对应多个编号。
- paired 是相邻采样中同一标注 ID 两次都匹配到预测点的次数。其中编号改变计为 switches，continuity 为未换号比例。没有匹配到的时刻不进入这个分母，须同时看漏检和断轨。
- 一名持续有标注的行人失配至少一次后再匹配计一次断轨 fragments。重新匹配时编号改变计入 relink_switches，不重复计入相邻换号。行人的标注本身中断时重置历史。没有恢复的缺失不会产生一次断轨事件，仍计为漏检。
- comparison 中 same_pairs 仅统计两种模式都能比较的同人相邻对。fixed_switches 是 G 换号而 R 连续，new_switches 是 G 连续而 R 换号。若一种模式在任一端未匹配，此例单列为不可直接比较的换号，不能据此声称另一模式修好了换号。

## 全段身份一致性

用每一对标注 ID 与跟踪 ID 在同一时刻相距至多 50 cm 的次数构建矩阵。这里使用全部符合距离条件的组合，不预先用逐帧分配截断。对矩阵做一次全局一对一指派并最大化重合次数，得到 idtp。idfp 等于预测数减 idtp，idfn 等于标注数减 idtp。idf1 等于 2 × idtp / (预测数 + 标注数)。各段独立指派。此处为本项目按地面距离实现的指标。

## 复核文件

reid_metrics.json 保存汇总。reid_events.csv 每行对应一个分段内一个时刻的一条标注，X、Y 是标注位置。两种模式各列出此前最近一次匹配的帧号、此前编号、当前编号和事件。start 为首次匹配，missing 为本帧未匹配，stable/switch 为相邻保持或换号，relink/relink_switch 为断轨后保持或换号。reid_cases.csv 单独筛出涉及换号或重连的行。复核测试段请按 split=test 筛选，不要把 all 与子段相加。
"""


def _identity(potential, stats):
    """One global trajectory pairing, allowing each identity at most one partner."""
    people = {p: i for i, p in enumerate(sorted({p for p, _ in potential}))}
    tracks = {t: i for i, t in enumerate(sorted({t for _, t in potential}))}
    matrix = np.zeros((len(people), len(tracks)), dtype=np.int32)
    for (person, track), count in potential.items():
        matrix[people[person], tracks[track]] = count
    i, j = linear_sum_assignment(matrix, maximize=True)
    tp = int(matrix[i, j].sum())
    total = stats["gt"] + stats["predicted"]
    return dict(idtp=tp, idfp=stats["predicted"]-tp, idfn=stats["gt"]-tp,
                idf1=2*tp/total if total else None)


def _events(frames, truth, result, stats, *, dataset="Wildtrack"):
    """Audit per-person events against the application's existing metric totals."""
    spec = spec_for(dataset)
    potential, counts = Counter(), Counter()
    previous, events = {}, {}
    for f in frames:
        gt = truth[f]
        samples = {s.track_id: s for s in result.by_frame[f] if _inside(s, spec.bounds)}
        observed = {t: s.position for t, s in samples.items()}
        if gt and observed:
            distances = cdist(list(gt.values()), list(observed.values()))
            people, ids = list(gt), list(observed)
            potential.update((people[i], ids[j]) for i, j in zip(*np.where(distances <= GATE_CM)))
        matches, _ = _assign(gt, observed)
        previous = {pid: record for pid, record in previous.items() if pid in gt}
        for pid in gt:
            last_frame, old = previous.get(pid, ("", ""))
            current = samples[matches[pid]].label if pid in matches else ""
            if not current:
                event = "missing"
            elif not old:
                event = "start"
            elif last_frame == f - spec.frames.step:
                event = "stable" if old == current else "switch"
            else:
                event = "relink" if old == current else "relink_switch"
            events[f, pid] = (last_frame, old, current, event)
            counts[event] += 1
            if current:
                previous[pid] = f, current
    check = dict(switches=counts['switch'], consistent=counts['stable'],
                 fragments=counts['relink']+counts['relink_switch'],
                 relink_switches=counts['relink_switch'], fn=counts['missing'])
    if any(stats[k] != value for k, value in check.items()):
        raise ValueError("逐帧事件与跟踪评估汇总不一致")
    stats.update(_identity(potential, stats))
    return events


def _case(motion, reid):
    a, b = motion[-1], reid[-1]
    if a in PAIRED and b in PAIRED:
        if a == b:
            return "both_switch" if a == "switch" else "both_stable"
        return "fixed_switch" if a == "switch" else "new_switch"
    if a == "switch" or b == "switch":
        return "motion_switch_unpaired" if a == "switch" else "reid_switch_unpaired"
    if a in RELINK and b in RELINK and motion[0] == reid[0]:
        if a == b:
            return "both_" + a
        return "fixed_relink_switch" if a == "relink_switch" else "new_relink_switch"
    if a in RELINK or b in RELINK:
        return "different_gap"
    return ""


def evaluate(cfg, motion, reid, output, threshold, strict=None):
    """All annotations are opened here, after both sets of tracks are final."""
    if any(tuple(result.frames) != tuple(FRAMES) for result in (motion, reid, strict) if result is not None):
        raise ValueError("必须包含完整的 400 个 Wildtrack 采样时刻")
    truth = {}
    for f in FRAMES:
        path = Path(cfg["annotation_dir"])/f"{f:0{cfg.get('frame_digits', 8)}d}.json"
        people = json.loads(path.read_text(encoding="utf-8-sig"))
        truth[f] = {p["personID"]: position_cm(p["positionID"]) for p in people}
    report = {"settings": dict(dataset="Wildtrack", occupancy_threshold=threshold,
                               match_cm=GATE_CM, frame_step=FRAMES.step, offline=True)}
    rows = []
    for split, frames in SPLITS.items():
        part = report[split] = dict(first=frames[0], last=frames[-1])
        part["motion"] = score(cfg, motion, frames)
        part["reid"] = score(cfg, reid, frames)
        base = _events(frames, truth, motion, part["motion"])
        test = _events(frames, truth, reid, part["reid"])
        if strict is not None:
            part["strict_reid"] = score(cfg, strict, frames)
            _events(frames, truth, strict, part["strict_reid"])
        recovered = {(f, s.label) for f in frames for s in reid.by_frame[f]
                     if _inside(s) and getattr(s, "recovered", False)}
        part["reid"]["recovered"] = len(recovered)
        part["reid"]["recovered_matched"] = sum(
            (f, item[2]) in recovered for (f, pid), item in test.items())
        counts = Counter()
        for key, before in base.items():
            f, pid = key
            after = test[key]
            case = _case(before, after)
            counts[case] += 1
            rows.append((split, f, pid, *truth[f][pid], *before, *after, case))
        part["comparison"] = dict(
            same_pairs=counts["both_stable"]+counts["both_switch"]+counts["fixed_switch"]+counts["new_switch"],
            fixed_switches=counts["fixed_switch"], new_switches=counts["new_switch"],
            both_switches=counts["both_switch"], motion_switch_unpaired=counts["motion_switch_unpaired"],
            reid_switch_unpaired=counts["reid_switch_unpaired"],
            fixed_relink_switches=counts["fixed_relink_switch"], new_relink_switches=counts["new_relink_switch"])
    output.mkdir(parents=True, exist_ok=True)
    for filename, cases_only in (("reid_events.csv", False), ("reid_cases.csv", True)):
        with (output/filename).open("w", encoding="utf-8-sig", newline="") as fp:
            writer = csv.writer(fp)
            writer.writerow(COLUMNS)
            writer.writerows(row for row in rows if not cases_only or row[-1] not in ("", "both_stable"))
    (output/"评估口径.md").write_text(PROTOCOL, encoding="utf-8")
    (output/"reid_metrics.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    return report


def main():
    from app.ground_tracking import build_tracks

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cfg = load_config_file(args.config)["datasets"]["Wildtrack"]
    cfg.setdefault("ground_dir", str(args.config.resolve().parents[1]/"Wildtrack地面占据"))
    if cfg["frame_step"] != FRAMES.step:
        raise ValueError("Wildtrack 帧号步长应为 5")
    inputs = {k: v for k, v in cfg.items() if k != "annotation_dir"}
    store = GroundStore(inputs)
    peaks = SimpleNamespace(frames=store.frames, threshold=store.threshold, root=store.root,
                            predict=store.predict, probability=store.probability)
    motion = build_tracks(peaks)
    # Preserve this historical comparison. See ground_recovery_eval for the new filter.
    reid = build_tracks(peaks, reid_config=inputs, recover="legacy")
    strict = build_tracks(peaks, reid_config=inputs, recover=False)
    report = evaluate(cfg, motion, reid, args.output, store.threshold, strict)
    for split in SPLITS:
        print(split, json.dumps(report[split], ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
