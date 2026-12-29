"""Local video inference worker. PyQt stays in the parent process."""
import argparse
import base64
import csv
import json
import math
import importlib.util
from pathlib import Path
import sys
import time
import traceback

import cv2

if __package__:
    from .camera_stream import CameraStream, RECORD_FPS, watch_dialog
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from camera_stream import CameraStream, RECORD_FPS, watch_dialog


def send(event, **data):
    print("URP:" + json.dumps(dict(event=event, **data), ensure_ascii=True), flush=True)


def load_model(weights, packages, cpu):
    # Local split installation: share only pure Python packages, never binary wheels.
    if packages:
        for name in ("filelock", "ultralytics"):
            folder = packages/name
            spec = importlib.util.spec_from_file_location(
                name, folder/"__init__.py", submodule_search_locations=[str(folder)])
            module = importlib.util.module_from_spec(spec)
            sys.modules[name] = module
            spec.loader.exec_module(module)
    if not weights.is_file():
        raise FileNotFoundError(f"未找到本地 YOLO 权重 {weights}")
    import torch
    from ultralytics import YOLO
    device = "cuda:0" if not cpu and torch.cuda.is_available() else "cpu"
    name = torch.cuda.get_device_name(0) if device != "cpu" else "CPU"
    return YOLO(str(weights)), device, name


def draw_box(frame, coords, name, score, class_id, labels):
    height, width = frame.shape[:2]
    x, y, r, b = map(round, coords)
    color = [(151, 235, 64), (255, 185, 78), (92, 208, 255), (255, 143, 200)][class_id % 4]
    line = max(1, round(min(height, width) / 420))
    scale = max(.36, min(height, width) / 1650)
    text = f"{name} {score:.2f}" if name else f"{score:.2f}"
    weight = max(1, line-1)
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, weight)
    cv2.rectangle(frame, (x, y), (r, b), color, line, cv2.LINE_AA)
    # Try the four corners. A crowded view still keeps every box and CSV score.
    tw, bh = tw+6, th+base+6
    for top in (y-bh, y, b-bh, b):
        if top < 0 or top+bh > height:
            continue
        for left in (max(0, min(x, width-tw)), max(0, min(r-tw, width-tw))):
            if any(l < left+tw and right > left and t < top+bh and bottom > top
                   for l, t, right, bottom in labels):
                continue
            labels.append((left, top, left+tw, top+bh))
            cv2.rectangle(frame, (left, top), (left+tw, top+bh), color, -1)
            cv2.putText(frame, text, (left+3, top+th+3), cv2.FONT_HERSHEY_SIMPLEX,
                        scale, (28, 24, 15), weight, cv2.LINE_AA)
            return


def preview(frame):
    h, w = frame.shape[:2]
    scale = min(1., 960/w, 660/h)
    if scale < 1:
        frame = cv2.resize(frame, (round(w*scale), round(h*scale)), interpolation=cv2.INTER_AREA)
    ok, data = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 84])
    return base64.b64encode(data).decode("ascii") if ok else ""


def run(args, info):
    live = args.camera is not None
    lost = watch_dialog() if live and args.watch_dialog else None

    def stopped():
        return (lost and lost.is_set()) or args.cancel.is_file()

    camera_id = args.camera if live else 0
    cap = camera = writer = tracks = None
    out = args.folder
    video = out / "annotated.mp4"
    info.update(reported_frames=0, video_frames=0, camera_id=camera_id)
    if live:
        info.update(backend=args.backend, source_type="camera", tracking=False, reid=False)
    else:
        info.update(source_type="file")
    expected = 0
    elapsed = slot = 0
    previous = None
    options = dict(imgsz=args.size, conf=args.conf, classes=[0] if args.target == "person" else None,
                   verbose=False, save=False)
    if stopped():
        return "cancelled"
    try:
        if not live:
            cap = cv2.VideoCapture(str(args.source))
            ok, frame = cap.read()
            if not ok:
                raise ValueError("视频无法解码，请尝试转换为 H.264 编码的 MP4。")
            fps = cap.get(cv2.CAP_PROP_FPS)
            expected = max(0, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
            if not math.isfinite(fps) or fps <= 0:
                raise ValueError("读不到视频帧率，请重新编码后导入。")
        send("status", message="正在加载本地 YOLO11s 模型…")
        model, device, gpu = load_model(args.weights, args.packages, args.cpu)
        options["device"] = device
        info.update(device=device, device_name=gpu)
        if stopped():
            return "cancelled"
        if live:
            # Pay the model's first inference cost before the camera starts recording.
            import numpy as np
            send("status", message=f"正在预热模型  ·  {gpu}")
            model.predict(np.zeros((720, 1280, 3), dtype=np.uint8), **options)
            if stopped():
                return "cancelled"
            if getattr(args, "tracking", False):
                from app.live_tracking import LiveTracks
                reid_python = getattr(args, "reid_python", None)
                send("status", message="正在载入实时跟踪和 ReID…" if reid_python else "正在载入实时跟踪…")
                tracks = LiveTracks(out, camera_id, info, reid_python)
                if stopped():
                    return "cancelled"
            send("status", message=f"正在连接摄像头 {camera_id}…")
            camera = CameraStream(camera_id, args.backend, stopped)
            sample = camera.read(0)
            if sample is None:
                return "cancelled"
            frame, elapsed, slot = sample
            fps = RECORD_FPS
        h, w = frame.shape[:2]
        info.update(fps=fps, width=w, height=h, reported_frames=expected)
        if stopped():
            return "cancelled"
        send("status", message=f"正在检测第一帧  ·  {gpu}")
        # mp4v needs an even frame size. Pad at the edges, keep source coordinates.
        writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"),
                                 fps, (w+w%2, h+h%2))
        if not writer.isOpened():
            raise OSError("无法创建 MP4，请检查输出目录权限、剩余空间与编码支持。")
        if tracks:
            tracks.start(w, h)
        start = time.monotonic()
        last_update = last_flush = 0
        with (out/"detections.csv").open("x", newline="", encoding="utf-8-sig") as boxes, \
                (out/"frames.csv").open("x", newline="", encoding="utf-8-sig") as frames:
            detections = csv.writer(boxes)
            counts = csv.writer(frames)
            extra = ["video_frame"] if live else []
            detections.writerow(["frame_id", "camera_id", "time_s", "class_id", "class_name",
                                 "confidence", "x", "y", "w", "h"] + extra)
            counts.writerow(["frame_id", "camera_id", "time_s", "count"] + extra)
            while not stopped():
                if frame.shape[:2] != (h, w):
                    raise ValueError("视频分辨率中途改变，无法保存在同一 MP4。")
                index = info["frames"]
                seconds = f"{elapsed:.6f}"
                extra = [slot] if live else []
                result = model.predict(frame, **options)[0]
                rows = result.boxes.data.cpu().tolist()
                labels = []
                if tracks:
                    tentative = tracks.process(frame, rows, slot, index, elapsed)
                    frame = frame.copy()  # Keep capture.mp4 and held slots free of overlays.
                    for p in tentative:
                        draw_box(frame, p.box, "person" if args.target == "all" else "",
                                 p.confidence, 0, labels)
                for x, y, r, b, score, cls in rows:
                    name = result.names[int(cls)]
                    detections.writerow([index, camera_id, seconds, int(cls), name, f"{score:.6f}",
                                         f"{x:.2f}", f"{y:.2f}", f"{r-x:.2f}", f"{b-y:.2f}"] + extra)
                    if not tracks or int(cls) != 0:
                        draw_box(frame, (x, y, r, b), name if args.target == "all" else "",
                                 score, int(cls), labels)
                if tracks:
                    tracks.overlay(frame)
                counts.writerow([index, camera_id, seconds, len(rows)] + extra)
                image = cv2.copyMakeBorder(frame, 0, h%2, 0, w%2, cv2.BORDER_REPLICATE) if (h%2 or w%2) else frame
                # Hold the previous result to preserve real time without inventing detections.
                while info["video_frames"] < slot:
                    writer.write(previous)
                    info["video_frames"] += 1
                writer.write(image)
                previous = image
                info["video_frames"] += 1
                info["frames"] += 1
                info["boxes"] += len(rows)
                now = time.monotonic()
                if live and now - last_flush > 1:
                    boxes.flush()
                    frames.flush()
                    if tracks:
                        tracks.stream.flush()
                    last_flush = now
                if now - last_update >= (.06 if live else .24) or index+1 == expected:
                    shown = tracks.preview(frame) if tracks else frame
                    send("progress", frames=index+1, total=expected, boxes=info["boxes"],
                         count=len(rows), preview=preview(shown), elapsed=elapsed,
                         width=w, height=h, speed=(index+1)/max(.001, now-start), device=gpu,
                         **(tracks.progress() if tracks else {}))
                    last_update = now
                if live:
                    try:
                        sample = camera.read(info["video_frames"])
                    except RuntimeError as exc:
                        info["warning"] = (info.get("warning","") + " " + str(exc)).strip()
                        break
                    if sample is None:
                        break
                    frame, elapsed, slot = sample
                else:
                    ok, frame = cap.read()
                    if not ok:
                        break
                    elapsed = info["frames"]/fps
    finally:
        if camera is not None:
            camera.close()
        if cap is not None:
            cap.release()
        if writer is not None:
            writer.release()
        if tracks:
            tracks.close()
            info["tracking_status"] = "cancelled" if not info["frames"] else "incomplete"

    if info["frames"]:
        outputs = (video, out/"capture.mp4") if tracks else (video,)
        for file in outputs:
            check = cv2.VideoCapture(str(file))
            try:
                n = int(check.get(cv2.CAP_PROP_FRAME_COUNT))
                if not check.read()[0] or n != info["video_frames"]:
                    raise OSError(f"{file.name} 未通过校验，请检查磁盘空间。")
            finally:
                check.release()
        info["duration_s"] = round(info["video_frames"]/fps, 4)
        if tracks:
            info["tracking_status"] = "partial" if info.get("warning") else "completed"
    if live:
        if info.get("warning"):
            return "partial"
        return "completed" if info["frames"] else "cancelled"
    if stopped() and ok:
        return "cancelled"
    if expected and info["frames"] < expected:
        info["warning"] = f"文件标称 {expected} 帧，实际解码 {info['frames']} 帧，可能提前结束。"
        return "partial"
    return "completed"


def main():
    parser = argparse.ArgumentParser()
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--source", type=Path)
    choice.add_argument("--camera", type=int, choices=range(16))
    parser.add_argument("--backend", choices=("dshow", "msmf", "auto"), default="auto")
    parser.add_argument("--watch-dialog", action="store_true")
    parser.add_argument("--tracking", action="store_true")
    parser.add_argument("--reid-python", type=Path)
    for field in ("folder", "weights", "cancel"):
        parser.add_argument("--"+field, type=Path, required=True)
    parser.add_argument("--size", type=int, choices=[640, 1280], required=True)
    parser.add_argument("--conf", type=float, required=True)
    parser.add_argument("--target", choices=["person", "all"], required=True)
    parser.add_argument("--packages", type=Path)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    if (args.tracking and args.camera is None) or (args.reid_python and not args.tracking):
        parser.error("实时跟踪需指定摄像头，ReID 需先启用实时跟踪。")
    source = args.source.name if args.source else f"camera_{args.camera}"
    info = dict(source=source, model=args.weights.name, imgsz=args.size,
                conf=args.conf, target=args.target, frames=0, boxes=0, audio=False)
    try:
        info["status"] = run(args, info)
    except Exception as exc:
        traceback.print_exc(file=sys.stderr)
        info.update(status="failed", error=str(exc) or type(exc).__name__)
    (args.folder/"summary.json").write_text(json.dumps(info, ensure_ascii=False, indent=2),
                                            encoding="utf-8")
    send("end", **info)
    return int(info["status"] == "failed")


if __name__ == "__main__":
    sys.exit(main())
