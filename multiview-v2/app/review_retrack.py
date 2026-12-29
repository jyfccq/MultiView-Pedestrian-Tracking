"""Build the other tracking mode from saved detections, with no detector or output."""
from collections import defaultdict
import csv
from contextlib import closing
from math import isfinite
from pathlib import Path

import cv2

from .live_tracking import LiveTracks
from .single_tracking import Tracker
from .single_worker import _boxes, _observe, _source


class _CameraReplay(LiveTracks):
    """Reuse online confirmation, IDs and gap accounting. Never open a writer."""

    def __init__(self, folder, meta, samples, use_reid):
        super().__init__(folder, meta["camera_id"], {})
        self.samples = samples
        self.tracker = Tracker(meta["fps"], use_reid, streaming=True)
        self.points = defaultdict(list)

    def _emit(self, point):
        self.points[point.track_id].append(point)

    def step(self, index, detections):
        slot, elapsed = self.samples[index]
        self._record(slot, index, elapsed, detections)

    def paths(self):
        return dict(self.points)


def _samples(folder, meta, check):
    samples = []
    fps = meta["fps"]
    with (folder / "frames.csv").open(encoding="utf-8-sig", newline="") as stream:
        for index, row in enumerate(csv.DictReader(stream)):
            if index % 256 == 0:
                check()
            slot = int(row["video_frame"])
            elapsed = float(row["time_s"])
            if (int(row["frame_id"]) != index or int(row["camera_id"]) != meta["camera_id"]
                    or not isfinite(elapsed) or elapsed < 0 or abs(elapsed*fps-slot) > .501
                    or (samples and slot <= samples[-1][0])):
                raise ValueError("摄像头采样时间表与录像不一致，请检查 frames.csv。")
            samples.append((slot, elapsed))
    if (len(samples) != meta["frames"] or samples[0][0] != 0
            or samples[-1][0] != meta["video_frames"]-1):
        raise ValueError("摄像头采样时间表不完整，请检查 frames.csv。")
    return samples


def _camera_images(source, meta, samples, check):
    """Decode only actual detector inputs, skipping held MP4 slots and edge padding."""
    h, w = meta["height"], meta["width"]
    cap = cv2.VideoCapture(str(source))
    try:
        if not cap.isOpened():
            raise ValueError("无法打开摄像头的无框录像。")
        previous = -1
        for slot, _ in samples:
            for _ in range(slot-previous-1):
                check()
                if not cap.grab():
                    raise ValueError("无框录像短于摄像头时间表。")
            check()
            ok, image = cap.read()
            if not ok or image.shape[:2] != (h+h%2, w+w%2):
                raise ValueError("无框录像尺寸或帧数与原始检测不一致。")
            yield image[:h, :w]
            previous = slot
    finally:
        cap.release()


def retrack(folder, source, meta, progress, check):
    """Return paths for the opposite ReID setting. Progress counts actual detections."""
    check()
    total = meta["frames"]
    if total <= 0 or not isfinite(meta["fps"]) or meta["fps"] <= 0:
        raise ValueError("检测次数或帧率无效。")
    if meta.get("reid_interrupted"):
        raise ValueError("这段录像中 ReID 曾中断，无法作完整开关对照。可重新导入无框录像后再对比。")
    if not isinstance(meta.get("reid"), bool):
        raise ValueError("结果缺少 ReID 模式记录，无法对照。")

    folder = Path(folder)
    use_reid = not meta["reid"]
    if use_reid:
        source = Path(source)
        if str(source).startswith(("//", "\\\\")) or not source.is_file():
            raise ValueError("重算 ReID 请先选择本地原片或无框录像。")
    progress(0, total)
    camera = meta.get("source_type") == "camera"
    samples = _samples(folder, meta, check) if camera else None
    people, other = _boxes(folder, total, check=check, samples=samples)
    boxes = sum(map(len, people.values())) + sum(map(len, other.values()))
    if boxes != meta.get("boxes", boxes):
        raise ValueError("检测框数量与摘要不一致，请检查 detections.csv。")
    del other
    check()

    tracker = _CameraReplay(folder, meta, samples, use_reid) if camera else None
    # Both generators are lazy: a motion-only pass never opens the video.
    images = _camera_images(source, meta, samples, check) if camera else _source(source, meta)
    with closing(images):
        paths = _observe(source, meta, people, use_reid, lambda index, _: progress(index+1, total),
                         check, tracker=tracker, images=images, notify=False)
    check()
    return paths
