"""Second pass for local files. Runs under the GUI Python with OpenVINO and SciPy."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import monotonic
import traceback

import cv2
import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.single_tracking import Detection, Tracker, export_tracks, render_frame
from app.video_worker import send, preview, draw_box


class Cancelled(Exception):
    pass


def _boxes(folder, count, *, check=None, samples=None):
    people, other = defaultdict(list), defaultdict(list)
    with (folder/"detections.csv").open(encoding="utf-8-sig", newline="") as stream:
        for i, row in enumerate(csv.DictReader(stream)):
            if check is not None and i % 256 == 0:
                check()
            frame = int(row["frame_id"])
            if not 0 <= frame < count:
                raise ValueError("检测数据帧号超过视频长度")
            if samples is not None and int(row["video_frame"]) != samples[frame][0]:
                raise ValueError("检测框和摄像头录像时间表不一致。")
            x,y,w,h = (float(row[k]) for k in ("x","y","w","h"))
            box = (x,y,x+w,y+h)
            score, cls = float(row["confidence"]), int(row["class_id"])
            if cls:
                other[frame].append((box,row["class_name"],score,cls))
            elif w>0 and h>0:
                people[frame].append(Detection(box,score))
    return people, other


def _source(source, meta):
    cap = cv2.VideoCapture(str(source))
    if not cap.isOpened():
        raise ValueError("无法重新打开检测时的原片")
    try:
        for _ in range(meta["frames"]):
            ok, image = cap.read()
            if not ok or image.shape[:2] != (meta["height"],meta["width"]):
                raise ValueError("原片与检测结果不一致，请重新导入视频。")
            yield image
    finally:
        cap.release()


def _observe(source, meta, people, use_reid, progress, check, *,
             tracker=None, images=None, notify=True):
    """Batch only cropped images. Release each descriptor after updating its track."""
    if tracker is None:
        tracker = Tracker(meta["fps"], use_reid)
    if not use_reid or not people:
        for f in range(meta["frames"]):
            check()
            group = people.get(f, ())
            tracker.step(f,group)
            progress(f, len(group))
        return tracker.paths()

    from app import reid
    if notify:
        send("status", message="正在加载 ReID 外观模型…")
    reid.verify_model()
    check()
    compiled = reid._compile()
    check()
    batch = np.zeros((reid.BATCH,3,256,128), np.uint8)
    pending = []

    def infer():
        if pending:
            check()
            features = reid.infer_batch(compiled, batch, len(pending))
            for det, vector in zip(pending,features):
                if np.any(vector):
                    det.feature = vector.copy()
            pending.clear()

    start = 0
    if images is None:
        images = _source(source,meta)
    for f,image in enumerate(images):
        check()
        for det in people.get(f, ()):
            crop = reid.crop_box(image,det.box)
            if crop is None:
                continue
            batch[len(pending)] = crop.transpose(2,0,1)
            pending.append(det)
            if len(pending)==reid.BATCH:
                infer()
        if f-start >= 15 or f+1==meta["frames"]:
            infer()
            for n in range(start,f+1):
                check()
                rows = people.get(n, ())
                tracker.step(n,rows)
                for det in rows:
                    det.feature = None
            start = f+1
        progress(f,len(people.get(f, ())))
    return tracker.paths()


def _draw(file, source, meta, paths, other, progress, check):
    index = defaultdict(list)
    for key,path in paths.items():
        for i,p in enumerate(path):
            index[p.frame].append((key,i))
    fps, w, h = meta["fps"], meta["width"], meta["height"]
    writer = cv2.VideoWriter(str(file),cv2.VideoWriter_fourcc(*"mp4v"),fps,(w+w%2,h+h%2))
    try:
        if not writer.isOpened():
            raise OSError("无法写入跟踪视频，请检查磁盘和编码器。")
        for f,frame in enumerate(_source(source,meta)):
            check()
            labels = []
            for args in other.get(f, ()):
                draw_box(frame,*args,labels)
            current = index.get(f, ())
            render_frame(frame,paths,current,fps)
            if w%2 or h%2:
                frame = cv2.copyMakeBorder(frame,0,h%2,0,w%2,cv2.BORDER_REPLICATE)
            writer.write(frame)
            progress(f,len(current),frame)
    finally:
        writer.release()
    cap = cv2.VideoCapture(str(file))
    try:
        if int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) != meta["frames"] or not cap.read()[0]:
            raise OSError("跟踪视频不完整，原检测结果仍可使用。")
    finally:
        cap.release()


def run(source,folder,cancel,use_reid):
    info_path = folder/"summary.json"
    meta = json.loads(info_path.read_text(encoding="utf-8-sig"))
    if meta.get("source_type")!="file" or meta.get("status")!="completed" or not meta.get("frames"):
        raise ValueError("请先完整检测本地视频")
    if not source.is_file() or meta["source"] != source.name:
        raise ValueError("请使用本次检测的原始视频")
    artifacts = ("tracks.csv","track_index.csv","tracked.mp4")
    if any((folder/name).exists() for name in artifacts):
        raise FileExistsError("该目录已有跟踪文件，请在新目录中处理。")

    def check():
        if cancel.is_file():
            raise Cancelled()

    total = meta["frames"]
    started = monotonic()
    last = 0
    weight = .72 if use_reid else .15

    def progress(f,count,image=None):
        nonlocal last
        now = monotonic()
        if now-last < .26 and f+1<total:
            return
        last = now
        render = image is not None
        fraction = (weight+(1.-weight)*(f+1)/total) if render else weight*(f+1)/total
        operation = "绘制轨迹" if render else ("外观关联" if use_reid else "运动关联")
        send("progress",frames=f+1,total=total,fraction=fraction,stage=operation,
             boxes=meta["boxes"],count=count,preview=preview(image) if render else "",
             elapsed=f/meta["fps"],width=meta["width"],height=meta["height"],
             speed=fraction*total/max(.01, now-started),device="CPU · ReID" if use_reid else "CPU")

    check()
    people,other = _boxes(folder,total)
    paths = _observe(source,meta,people,use_reid,progress,check)
    check()
    with TemporaryDirectory(dir=folder, prefix=".tracking_") as tmp:
        tmp = Path(tmp)
        export_tracks(tmp/"tracks.csv", paths, meta["fps"])
        with (tmp/"track_index.csv").open("w",newline="",encoding="utf-8-sig") as stream:
            writer = csv.writer(stream)
            writer.writerow(["track_id","first_frame","last_frame","first_s","last_s","observations","missing_frames"])
            for path in paths.values():
                a,b = path[0],path[-1]
                writer.writerow([a.label,a.frame,b.frame,f"{a.frame/meta['fps']:.6f}",f"{b.frame/meta['fps']:.6f}",
                                 len(path),b.frame-a.frame+1-len(path)])
        _draw(tmp/"tracked.mp4", source, meta, paths, other, progress, check)
        check()
        meta.update(tracking=True, reid=use_reid, tracking_status="completed",
                    source_path=str(source.resolve()), tracks=len(paths),
                    tracked_boxes=sum(len(p) for p in paths.values()),
                    person_boxes=sum(len(p) for p in people.values()), trail_seconds=3,
                    similarity_samples=sum(p.similarity is not None for path in paths.values() for p in path),
                    tracking_time_s=round(monotonic()-started,3))
        (tmp/"summary.json").write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding="utf-8")
        for name in artifacts:
            (tmp/name).rename(folder/name)
        (tmp/"summary.json").replace(info_path)
    return meta


def main():
    cli = argparse.ArgumentParser()
    for name in ("source","folder","cancel"):
        cli.add_argument("--"+name, required=True, type=Path)
    cli.add_argument("--reid",action="store_true")
    args = cli.parse_args()
    try:
        send("end", **run(args.source,args.folder,args.cancel,args.reid))
    except Cancelled:
        send("end",status="cancelled",tracking=False)
    except Exception as exc:
        traceback.print_exc(file=sys.stderr)
        send("end",status="failed", error=str(exc) or type(exc).__name__,tracking=False)
        return 1
    return 0


if __name__=="__main__":
    sys.exit(main())
