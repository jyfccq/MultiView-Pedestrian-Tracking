"""2D person detection evaluation on the annotated camera images. No Qt or GPU."""
import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from app.config_loader import load_config_file

SIZES = (640, 1280)
MASK = "Mask R-CNN"
SOURCES = (*SIZES, MASK)
YOLO26 = {size: f"YOLO26s {size}" for size in SIZES}
INPUT_SIZES = {key: size for size in SIZES for key in (size, YOLO26[size])}
SCORES = (.15, .25, .35, .50, .65, .75)
CONFIG = Path(__file__).resolve().parents[1] / "datasets.yaml"
WIDTH, HEIGHT = 1920, 1080


def source_label(source):
    return MASK if source == MASK else f"YOLO {source}"


def evaluation_label(key):
    # Keep the legacy source labels for localization and fusion.
    return f"YOLO11s {key}" if key in SIZES else key


def comparison_pairs(matches):
    options = {f"同尺寸 {size}": (size, key)
               for size, key in YOLO26.items() if size in matches and key in matches}
    options["YOLO11s 双尺寸"] = SIZES
    if all(key in matches for key in YOLO26.values()):
        options["YOLO26s 双尺寸"] = tuple(YOLO26.values())
    return options


def has_mask(cfg):
    # MultiviewX also uses kind="mask" for displaying GT in the main window.
    return (cfg.get("detection_format") == "terrace" and bool(cfg.get("detection_file"))
            and any(s["kind"] == "mask" and s["label"] == MASK
                    for s in cfg.get("detection_sources", ())))


@dataclass(frozen=True)
class Counts:
    tp: int
    fp: int
    fn: int

    @property
    def metrics(self):
        """Micro metrics. A zero denominator is left undefined."""
        t, p, n = self.tp, self.fp, self.fn
        return tuple(a / b if b else None for a, b in
                     ((t, t+p), (t, t+n), (2*t, 2*t+p+n)))


@dataclass
class Matches:
    # xyxy in pixels. YOLO adds confidence in column 5. Legacy Mask boxes are unscored.
    gt: np.ndarray
    predictions: np.ndarray
    assigned: np.ndarray  # matched index in gt or -1

    def keep(self, score):
        if self.predictions.shape[1] == 4:
            return np.ones(len(self.predictions), dtype=bool)
        return self.predictions[:, 4] >= score

    def visible(self, score):
        keep = self.keep(score)
        hit = self.assigned[keep]
        missed = np.ones(len(self.gt), dtype=bool)
        missed[hit[hit >= 0]] = False
        boxes = self.predictions[keep, :4]
        return boxes[hit >= 0], boxes[hit < 0], self.gt[missed]

    def counts(self, score):
        keep = self.keep(score)
        matched = int(np.count_nonzero(keep & (self.assigned >= 0)))
        return Counts(matched, int(keep.sum()) - matched, len(self.gt) - matched)


def match_image(gt, predictions, *, scored=True):
    """Greedy IoU >= 0.50. Unscored boxes and score ties keep file order."""
    gt = np.asarray(gt, dtype=float).reshape(-1, 4)
    pred = np.asarray(predictions, dtype=float).reshape(-1, 5 if scored else 4)
    if scored:
        pred = pred[np.argsort(-pred[:, 4], kind="stable")]
    assigned = np.full(len(pred), -1, dtype=int)
    if not len(gt) or not len(pred):
        return Matches(gt, pred, assigned)

    # Detector saves hundredths of a pixel. Integer areas keep the 0.5 boundary exact.
    a = np.rint(pred[:, :4] * 100).astype(np.int64)
    b = np.rint(gt * 100).astype(np.int64)
    tl = np.maximum(a[:, None, :2], b[:, :2])
    br = np.minimum(a[:, None, 2:], b[:, 2:])
    intersection = np.maximum(br - tl, 0).prod(axis=2)
    area_a = (a[:, 2:] - a[:, :2]).prod(axis=1)
    area_b = (b[:, 2:] - b[:, :2]).prod(axis=1)
    union = area_a[:, None] + area_b - intersection
    iou = intersection / union
    for i, row in enumerate(iou):
        j = int(row.argmax())
        if row[j] >= .5:
            assigned[i] = j
            iou[i+1:, j] = 0
    # Removing a low-score suffix cannot change earlier assignments.
    return Matches(gt, pred, assigned)


def read_gt(path, cameras):
    result = [[] for _ in range(cameras)]
    for person in json.loads(path.read_text(encoding="utf-8-sig")):
        seen = set()
        for view in person["views"]:
            cam = view["viewNum"]
            if cam not in range(cameras) or cam in seen:
                raise ValueError(f"{path.name} 的相机编号重复或越界")
            seen.add(cam)
            x, y = max(0, view["xmin"]), max(0, view["ymin"])
            right, bottom = min(WIDTH, view["xmax"]), min(HEIGHT, view["ymax"])
            if right > x and bottom > y:
                result[cam].append((x, y, right, bottom))
        if len(seen) != cameras:
            raise ValueError(f"{path.name} 的视角记录不完整")
    return [np.asarray(boxes, dtype=float).reshape(-1, 4) for boxes in result]


def image_path(cfg, frame, camera):
    filename = str(frame).zfill(cfg["frame_digits"]) + cfg["image_ext"]
    return Path(cfg["image_dir"]) / f"C{camera+1}" / filename


def read_predictions(cfg, size, frames, *, model="YOLO11s"):
    label = f"{model} {size}"
    if model == "YOLO26s":
        sources = cfg.get("yolo26_eval")
        file = sources.get(size) if isinstance(sources, dict) else None
    elif model == "YOLO11s":
        file = next((s["file"] for s in cfg["detection_sources"]
                     if s["kind"] == "yolo" and s["label"] == f"YOLO {size}"), None)
    else:
        raise ValueError(f"未知的检测模型 {model}")
    if not file:
        raise ValueError(f"缺少 {label} 配置")
    path = Path(file)
    meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8-sig"))
    if (meta["dataset"] != cfg["name"].lower() or meta["imgsz"] != size
            or meta["conf"] != SCORES[0] or meta["model"] != model.lower() + ".pt"):
        raise ValueError(f"{path.name} 检测配置不符，请使用阈值 0.15 的 {label} 全量结果")
    all_frames = meta["frames"]
    if len(set(all_frames)) != len(all_frames) or not set(frames).issubset(all_frames):
        raise ValueError(f"{label} 的帧号重复或缺少待评估的图片")
    cameras = cfg["cameras"]
    names = [f"C{i+1}" for i in range(cameras)]
    counts = meta["counts_by_camera"]
    if set(counts) != set(names) or any(len(counts[k]) != len(all_frames) for k in names):
        raise ValueError(f"{label} 的相机或图片数量不完整")
    expected = {(f, c): n for c, k in enumerate(names) for f, n in zip(all_frames, counts[k])}
    groups = {key: [] for key in expected}
    data = np.loadtxt(path, ndmin=2, encoding="utf-8-sig")
    if data.size == 0:
        data = np.empty((0, 10))
    if data.shape != (meta["boxes"], 10) or not np.isfinite(data).all():
        raise ValueError(f"{path.name} 行列数不符或存在无效数字")
    if (np.any(data[:, :2] % 1) or np.any(data[:, 4:6] <= 0)
            or np.any(data[:, 2:4] < 0) or np.any(data[:, 6] < meta["conf"])
            or np.any(data[:, 6] > 1)
            or np.any(data[:, 2:4] + data[:, 4:6] > np.array([WIDTH, HEIGHT]) + .02)):
        raise ValueError(f"{path.name} 存在无效坐标、编号或置信度")
    for f, c, x, y, w, h, score, *_ in data.tolist():
        key = int(f), int(c)
        if key not in groups:
            raise ValueError(f"{path.name} 的帧号或相机号超出统计范围")
        groups[key].append((x, y, x+w, y+h, score))
    if any(len(groups[k]) != n for k, n in expected.items()):
        raise ValueError(f"{label} 的 TXT 和逐图计数 JSON 不一致")
    return groups


def read_mask_predictions(cfg, frames):
    """Load the legacy per-person file. Columns after xywh describe geometry."""
    path = Path(cfg["detection_file"])
    cameras = cfg["cameras"]
    remap = cfg.get("detection_remap", list(range(cameras)))
    if sorted(remap) != list(range(cameras)):
        raise ValueError("相机映射缺失、重复或越界")
    data = np.loadtxt(path, ndmin=2, encoding="utf-8-sig")
    if data.shape[1] != 10 or not np.isfinite(data).all():
        raise ValueError(f"{path.name} 列数不符或存在无效数字")
    if (np.any(data[:, :2] % 1) or np.any(data[:, 1] < 0) or np.any(data[:, 1] >= cameras)
            or np.any(data[:, 4:6] <= 0) or np.any(data[:, 2:4] < 0)
            or np.any(data[:, 2:4] + data[:, 4:6] > [WIDTH, HEIGHT])):
        raise ValueError(f"{path.name} 存在无效坐标或相机、帧编号")
    offset = cfg.get("mask_frame_offset", 0)
    groups = {(f, c): [] for f in frames for c in range(cameras)}
    for f, c, x, y, w, h, *_ in data.tolist():
        key = int(f) + offset, remap[int(c)]
        if key in groups:  # Wildtrack also has frame 2000 without annotations.
            groups[key].append((x, y, x+w, y+h))
    # This file has no counts manifest to distinguish missing images from empty ones.
    missing = sum(not boxes for boxes in groups.values())
    if missing:
        raise ValueError(f"{missing} 张图无记录，无法确认预测是否完整")
    return groups


@dataclass
class Evaluation:
    cfg: dict
    frames: list
    matches: dict  # source -> (frame, zero-based camera) -> Matches
    warning: str = ""

    def summary(self, size, score, camera=None):
        t = p = n = 0
        for (_, cam), row in self.matches[size].items():
            if camera is None or cam == camera:
                counts = row.counts(score)
                t += counts.tp
                p += counts.fp
                n += counts.fn
        return Counts(t, p, n)

    def write_csv(self, path, *, details=False):
        """Six YOLO cutoffs and one fixed Mask result. Details use the lowest cutoff."""
        with Path(path).open("w", encoding="utf-8-sig", newline="") as stream:
            out = csv.writer(stream)
            out.writerow(["数据集", "输入尺寸", "最低置信度", "IoU阈值", "相机", "帧号",
                          "图片数", "标注框", "预测框", "TP", "FP", "FN", "Precision", "Recall", "F1", "检测源"])
            def add(size, score, cam, frame, count, r):
                out.writerow([self.cfg["name"], INPUT_SIZES.get(size, ""), score,
                              .5, "全部" if cam is None else f"C{cam+1}",
                              frame, count, r.tp+r.fn, r.tp+r.fp, r.tp, r.fp, r.fn,
                              *["" if v is None else f"{v:.8f}" for v in r.metrics], evaluation_label(size)])
            cameras = self.cfg["cameras"]
            for size in self.matches:
                cutoffs = (None,) if size == MASK else SCORES
                if details:
                    for (frame, cam), row in self.matches[size].items():
                        add(size, cutoffs[0], cam, frame, 1, row.counts(cutoffs[0]))
                else:
                    for score in cutoffs:
                        for cam in [None, *range(cameras)]:
                            count = len(self.frames) * (cameras if cam is None else 1)
                            add(size, score, cam, "", count, self.summary(size, score, cam))


def evaluate(cfg, *, include_yolo26=False):
    if not cfg.get("evaluation_frames"):
        raise ValueError("该数据集没有配置可供独立评估的真实标注")
    step = cfg["frame_step"]
    frames = [i*step for i in range(cfg["evaluation_frames"])]
    paths = {}
    for path in Path(cfg["annotation_dir"]).glob("*.json"):
        if path.stem.isdecimal():
            frame = int(path.stem)
            if frame in paths:
                raise ValueError(f"重复标注帧号 {frame}")
            paths[frame] = path
    missing = sorted(set(frames) - paths.keys())
    if missing:
        raise ValueError(f"{cfg['name']} 缺少 {len(missing)} 个标注帧，首个为 {missing[0]}")
    truth = {}
    for f in frames:
        for cam, gt in enumerate(read_gt(paths[f], cfg["cameras"])):
            img = image_path(cfg, f, cam)
            if not img.is_file():
                raise FileNotFoundError(f"缺少对应图片 {img}")
            truth[f, cam] = gt
    by_size = {}
    for size in SIZES:
        predictions = read_predictions(cfg, size, frames)
        by_size[size] = {k: match_image(gt, predictions[k]) for k, gt in truth.items()}
    warnings = []
    if include_yolo26 and cfg.get("yolo26_eval"):
        for size, key in YOLO26.items():
            try:
                predictions = read_predictions(cfg, size, frames, model="YOLO26s")
            except (OSError, ValueError, KeyError, TypeError) as exc:
                warnings.append(f"未计入 {key}，{exc}")
            else:
                by_size[key] = {k: match_image(gt, predictions[k]) for k, gt in truth.items()}
    if has_mask(cfg):
        try:
            predictions = read_mask_predictions(cfg, frames)
        except (OSError, ValueError) as exc:
            warnings.append(f"未计入 {MASK}，{exc}")
        else:
            by_size[MASK] = {k: match_image(gt, predictions[k], scored=False)
                             for k, gt in truth.items()}
    return Evaluation(cfg, frames, by_size, "。".join(warnings))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    configs = load_config_file(args.config)["datasets"]
    args.output.mkdir(exist_ok=True, parents=True)
    for name, cfg in configs.items():
        if cfg.get("evaluation_frames"):
            result = evaluate(cfg, include_yolo26=True)
            if result.warning:
                print(result.warning, flush=True)
            for size in result.matches:
                c = result.summary(size, SCORES[0])
                print(name, evaluation_label(size), c, c.metrics, flush=True)
            result.write_csv(args.output / f"{name}_summary.csv")
            result.write_csv(args.output / f"{name}_images.csv", details=True)


if __name__ == "__main__":
    main()
