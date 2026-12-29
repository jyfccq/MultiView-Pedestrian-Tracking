# -*- coding: utf-8 -*-
"""
用 YOLOv11s 对多摄像机数据集批量检测，输出 10 列检测结果。

输出格式（空格分隔，每行一个检测框）：
    帧号 摄像头号 bbox_x bbox_y bbox_w bbox_h 置信度 0 head_x head_y

其中摄像头号为 0 起始（按图片文件夹顺序），head 点取 bbox 顶部中心。

用法：
    python yolo_detect.py --dataset wildtrack
    python yolo_detect.py --dataset all --imgsz 640
    python yolo_detect.py --dataset multiviewx --start 0 --end 50
默认 640 写入 yolo_results，其他尺寸写入 yolo_results_尺寸。
指定起止帧时写到单独的子目录，避免用抽样结果覆盖全量结果。
"""
import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent

# 三个数据集配置：名称 -> (图片根目录, [(摄像头名, 目录名)...], 图片扩展名)
DATASETS = {
    "wildtrack": {
        "root": ROOT.parent / "URP2/Wildtrack/Wildtrack_dataset/Image_subsets",
        "frames": range(0, 2001, 5),
        "cams": ["C1", "C2", "C3", "C4", "C5", "C6", "C7"],
        "ext": ".png",
    },
    "terrace": {
        "root": ROOT / "Terrace video数据集文件/modified",
        "frames": range(5010),
        "cams": ["terrace1-c0", "terrace1-c1", "terrace1-c2", "terrace1-c3"],
        "ext": ".bmp",
    },
    "multiviewx": {
        "root": ROOT.parent / "URP2/MultiviewX/Image_subsets",
        "frames": range(400),
        "cams": ["C1", "C2", "C3", "C4", "C5", "C6"],
        "ext": ".png",
    },
}

MODEL_PATH = ROOT / "yolo11s.pt"
CONF = 0.15         # 置信度阈值
PERSON_CLS = 0      # COCO 中 person 类别
IMGSZ = 1280        # 原图为 1920x1080，640 会明显漏掉小行人


def output_dir(imgsz, start=None, end=None, out_dir=None):
    folder = "yolo_results" if imgsz == 640 else f"yolo_results_{imgsz}"
    target = Path(out_dir) if out_dir else ROOT / folder
    if target.resolve() in {(ROOT / "yolo_results").resolve(), (ROOT / "yolo_results_1280").resolve()}:
        if target.resolve() != (ROOT / folder).resolve():
            raise ValueError(f"尺寸 {imgsz} 与结果目录不匹配: {target}")
    if start is not None or end is not None:
        target /= f"sample_{start if start is not None else 'first'}_{end if end is not None else 'last'}"
    return target


def read_image(path):
    # Windows 中文路径
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"图片读取失败: {path}")
    return image


def scan_inputs(cfg, start, end):
    expected = [n for n in cfg["frames"] if (start is None or n >= start)
                and (end is None or n <= end)]
    if not expected:
        raise ValueError("该帧范围没有图片")
    cameras = []
    for cam in cfg["cams"]:
        folder = Path(cfg["root"]) / cam
        files = {int(p.stem): p for p in folder.iterdir()
                 if p.suffix.lower() == cfg["ext"] and p.stem.isdecimal()}
        missing = [n for n in expected if n not in files]
        if missing:
            raise FileNotFoundError(f"{folder} 缺少 {len(missing)} 帧: {missing[:10]}")
        cameras.append([files[n] for n in expected])
    return expected, cameras


def detect_one_dataset(
    name, cfg, model, start=None, end=None, out_dir=None,
    conf=CONF, imgsz=IMGSZ, device=None, batch=1
):
    if batch < 1 or not 0 < conf <= 1 or imgsz < 1:
        raise ValueError("请检查 batch、conf 和 imgsz")
    frames, cameras = scan_inputs(cfg, start, end)
    out_path = output_dir(imgsz, start, end, out_dir) / f"yolo_{name}.txt"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".txt.part")
    stats = {"dataset": name, "imgsz": imgsz, "conf": conf, "model": MODEL_PATH.name,
             "frames": frames, "counts_by_camera": {}}
    started = time.monotonic()
    total_lines = 0
    with ThreadPoolExecutor(max_workers=min(batch, 4)) as pool, tmp_path.open("w", encoding="utf-8") as f:
        for cam_id, paths in enumerate(cameras):
            cam_name = cfg["cams"][cam_id]
            counts = stats["counts_by_camera"][cam_name] = []
            for offset in range(0, len(paths), batch):
                chunk = paths[offset:offset + batch]
                images = list(pool.map(read_image, chunk))
                results = model(images, conf=conf, imgsz=imgsz, classes=[PERSON_CLS],
                                device=device, verbose=False, rect=True)
                if len(results) != len(chunk):
                    raise RuntimeError("推理结果数量与输入图片数量不匹配")
                for p, r in zip(chunk, results):
                    frame = int(p.stem)
                    before = total_lines
                    # score 是当前框的分数，绝不能改变后续图片的筛选阈值 conf。
                    for x1, y1, x2, y2, score, cls in r.boxes.data.cpu().tolist():
                        if int(cls) != PERSON_CLS:
                            continue
                        x, y, w, h = x1, y1, x2 - x1, y2 - y1
                        head_x = x + w / 2.0
                        head_y = y
                        # 帧号 摄像头 bbox(x,y,w,h) 置信度 0 head_x head_y
                        f.write(f"{frame} {cam_id} {x:.2f} {y:.2f} {w:.2f} {h:.2f} "
                                f"{score:.4f} 0 {head_x:.2f} {head_y:.2f}\n")
                        total_lines += 1
                    counts.append(total_lines - before)
                if len(counts) == len(paths) or len(counts) % 500 < batch:
                    print(f"[{name} {imgsz}] {cam_name} {len(counts)}/{len(paths)} "
                          f"累计 {total_lines} 框 {time.monotonic()-started:.1f}s", flush=True)
            if sum(counts) == 0 and start is None and end is None:
                raise RuntimeError(f"{cam_name} 全程无检测框，保留原结果，请核查")
    stats["boxes"] = total_lines
    stats["seconds"] = round(time.monotonic() - started, 2)
    stats_path = out_path.with_suffix(".json")
    tmp_stats = out_path.with_suffix(".json.part")
    tmp_stats.write_text(json.dumps(stats, ensure_ascii=False), encoding="utf-8")
    tmp_path.replace(out_path)
    tmp_stats.replace(stats_path)
    print(f"[{name}] 完成，共 {total_lines} 个检测框 -> {out_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="all", choices=["all", "wildtrack", "terrace", "multiviewx"])
    ap.add_argument("--start", type=int, default=None)
    ap.add_argument("--end", type=int, default=None)
    ap.add_argument("--imgsz", type=int, default=IMGSZ)
    ap.add_argument("--conf", type=float, default=CONF)
    ap.add_argument("--device", default=None)
    ap.add_argument("--output-dir", default=None)
    ap.add_argument("--batch", type=int, default=1)
    args = ap.parse_args()

    from ultralytics import YOLO
    model = YOLO(str(MODEL_PATH))
    print(f"模型已加载: {MODEL_PATH}")

    names = DATASETS.keys() if args.dataset == "all" else [args.dataset]
    for name in names:
        print(f"开始检测数据集: {name}")
        detect_one_dataset(
            name, DATASETS[name], model,
            start=args.start, end=args.end,
            out_dir=args.output_dir, conf=args.conf,
            imgsz=args.imgsz, device=args.device, batch=args.batch,
        )


if __name__ == "__main__":
    main()
