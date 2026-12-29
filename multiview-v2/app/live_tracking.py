"""Streaming person IDs. Keep recent points in memory and write real observations once."""
import csv
from dataclasses import replace
from pathlib import Path

import cv2

from .camera_stream import RECORD_FPS
from .flow import FlowCounter
from .single_tracking import CAMERA_FIELDS, Detection, Tracker, render_frame, track_row


def pad_image(image):
    h, w = image.shape[:2]
    if h%2 or w%2:
        return cv2.copyMakeBorder(image, 0, h%2, 0, w%2, cv2.BORDER_REPLICATE)
    return image


class LiveTracks:
    """Match at acquisition time; duplicate MP4 slots are not extra observations."""
    def __init__(self, folder, camera_id, info, reid_python=None):
        self.folder = Path(folder)
        self.camera_id = camera_id
        self.appearance = None
        self.raw = self.previous = self.stream = None
        self.counts = {}
        self.visible = {}
        self.flow = self.flow_pending = self.zone_counts = None
        self.flow_points = {}
        self.focus = 0
        self.tracker = Tracker(RECORD_FPS, bool(reid_python), streaming=True)
        self.info = info
        self.info.update(source="capture.mp4", tracking=True, reid=bool(reid_python),
                         tracks=0, tracked_boxes=0, person_boxes=0, similarity_samples=0,
                         trail_seconds=3, tracking_status="recording")
        if reid_python:
            from .live_reid import LiveReID
            self.appearance = LiveReID(reid_python)

    def start(self, width, height):
        self.flow = FlowCounter(width, height, RECORD_FPS)
        self.raw = cv2.VideoWriter(str(self.folder/"capture.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                   RECORD_FPS, (width+width%2, height+height%2))
        if not self.raw.isOpened():
            raise OSError("无法写入无框录像，请检查保存位置和磁盘空间。")
        self.stream = (self.folder/"tracks.csv").open("x", encoding="utf-8-sig", newline="")
        self.writer = csv.writer(self.stream)
        self.writer.writerow(CAMERA_FIELDS)

    def _emit(self, point):
        self.writer.writerow(track_row(point, RECORD_FPS))
        # Match the coordinate precision of tracks.csv when evaluating the boundary.
        self.flow_points.setdefault(point.frame, []).append(
            replace(point, foot=tuple(round(x,3) for x in point.foot)))
        self.info["tracked_boxes"] += 1
        self.info["similarity_samples"] += int(point.similarity is not None)
        entry = self.counts.setdefault(point.track_id, [point, point, 0, 0])
        entry[1] = point
        entry[2] += 1
        entry[3] += point.gap

    def _finish_sample(self):
        # Confirmation can backfill a new track's first observation. Wait one
        # actual sample before counting, then include it exactly once.
        if self.flow_pending is None:
            return
        slot, elapsed = self.flow_pending
        row = self.flow.step(slot, elapsed, self.flow_points.pop(slot, []))
        self.flow.events.clear()  # The offline view reconstructs the full event list from tracks.csv.
        self.zone_counts = dict(frame=slot, count=int(row.count), entries=int(row.entries),
                                exits=int(row.exits), peak=int(row.peak))
        self.flow_pending = None

    def _record(self, slot, index, elapsed, people):
        self.tracker.step(slot, people)
        self.visible.clear()
        tentative = []
        for t in self.tracker.active:
            if t.hits[-1].frame != slot:
                continue
            current = t.hits[-1]
            # Tracker uses recording slots for velocity. Gaps count only samples
            # actually processed by YOLO, never MP4 frames held between samples.
            gap = index-t.hits[-2].detection_frame-1 if len(t.hits)>1 else 0
            t.hits[-1] = replace(current, detection_frame=index, time_s=elapsed,
                                 camera_id=self.camera_id, gap=gap)
            if len(t.hits) == 1:
                tentative.append(current)
                continue
            if not t.live_id:
                self.info["tracks"] += 1
                t.live_id = self.info["tracks"]
                t.hits[0] = replace(t.hits[0], track_id=t.live_id)
                self._emit(t.hits[0])
            t.hits[-1] = replace(t.hits[-1], track_id=t.live_id)
            self._emit(t.hits[-1])
            # Keep at least two samples for velocity, and at most a short trail.
            while len(t.hits)>2 and t.hits[0].frame < slot-3*RECORD_FPS:
                del t.hits[0]
            self.visible[t.live_id] = t.hits
        return tentative

    def _requested_id(self):
        try:
            with (self.folder/"focus.txt").open(encoding="ascii") as stream:
                value = stream.read(16).strip()
            self.focus = int(value) if value.isdecimal() else 0
        except FileNotFoundError:
            self.focus = 0
        except (OSError, UnicodeError):
            pass  # Keep the selection if Windows briefly locks the control file.
        return self.focus

    def process(self, frame, rows, slot, index, elapsed):
        people = [Detection(tuple(row[:4]), row[4]) for row in rows
                  if int(row[5]) == 0 and row[2] > row[0] and row[3] > row[1]]
        self.info["person_boxes"] += len(people)
        if self.appearance and people:
            try:
                self.appearance.describe(frame, people)
            except (ValueError, RuntimeError, OSError, EOFError) as exc:
                # A lost inference process must not destroy the recording.
                self.appearance.close()
                self.appearance = None
                self.tracker.reid = False
                self.tracker.max_gap = self.tracker.short_gap
                self.info["reid_interrupted"] = True
                self.info["warning"] = f"ReID 中断，后续按运动跟踪，已保留录像。{exc}"
        tentative = self._record(slot, index, elapsed, people)
        self._finish_sample()
        self.flow_pending = (slot, round(elapsed,6))
        raw = pad_image(frame)
        for _ in range(self.info["video_frames"], slot):
            self.raw.write(self.previous)
        self.raw.write(raw)
        self.previous = raw
        return tentative

    def overlay(self, frame):
        points = [(key, len(path)-1) for key,path in self.visible.items()]
        render_frame(frame, self.visible, points, RECORD_FPS)

    def preview(self, annotated):
        """Focus affects only the on-screen preview, never the full saved video."""
        key = self._requested_id()
        if not key:
            return annotated
        source = self.previous[:annotated.shape[0], :annotated.shape[1]].copy()
        if key in self.visible:
            render_frame(source, self.visible, [(key, len(self.visible[key])-1)], RECORD_FPS)
        return source

    def progress(self):
        return dict(tracking=True, reid=self.appearance is not None, tracks=self.info["tracks"],
                    active_ids=list(self.visible), focus=self.focus, zone_counts=self.zone_counts)

    def close(self):
        if self.raw is not None:
            self.raw.release()
        if self.appearance is not None:
            self.appearance.close()
        if self.stream is None:
            return
        self.stream.close()
        self._finish_sample()
        if self.zone_counts is not None:
            self.info["default_zone_counts"] = self.zone_counts
            self.info["default_zone"] = self.flow.zone
        with (self.folder/"track_index.csv").open("x", newline="", encoding="utf-8-sig") as stream:
            writer = csv.writer(stream)
            writer.writerow(["track_id","first_frame","last_frame","first_s","last_s",
                             "observations","missing_frames"])
            for a,b,n,gaps in self.counts.values():
                writer.writerow([a.label,a.frame,b.frame,f"{a.time_s:.6f}",f"{b.time_s:.6f}",n,gaps])
