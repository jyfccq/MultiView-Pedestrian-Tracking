"""Tracking in image pixels for a single video, independent of Wildtrack calibration."""
from dataclasses import dataclass, replace
from pathlib import Path
import csv
import math
from typing import Optional

import cv2
import numpy as np


@dataclass
class Detection:
    box: tuple                 # left, top, right, bottom in source pixels
    confidence: float
    feature: Optional[np.ndarray] = None


@dataclass(frozen=True)
class Point:
    track_id: int
    frame: int
    box: tuple
    foot: tuple                # smoothed bottom centre, in image pixels
    confidence: float
    similarity: Optional[float] = None
    gap: int = 0
    # Only live capture has a separate inference counter and recording timeline.
    detection_frame: Optional[int] = None
    camera_id: Optional[int] = None
    time_s: Optional[float] = None

    @property
    def label(self):
        return f"T{self.track_id:03d}"


def _geometry(box):
    l, t, r, b = box
    return np.array([(l+r)/2, (t+b)/2, max(r-l, 1.), max(b-t, 1.)])


class _Track:
    def __init__(self, frame, detection):
        self.live_id = 0
        self.hits = []
        self.velocity = np.zeros(2)
        self.profile = None
        self.record(frame, detection)

    def record(self, frame, detection):
        observation = _geometry(detection.box)
        gap, score = 0, None
        if self.hits:
            dt = frame-self.hits[-1].frame
            gap = dt-1
            measured = (observation[:2]-self.state[:2])/dt
            gain = .80 if len(self.hits) == 1 else .38
            self.velocity += gain*(measured-self.velocity)
            observation[2:] = .60*observation[2:] + .40*self.state[2:]
        self.state = observation
        if detection.feature is not None:
            if self.profile is None:
                self.profile = detection.feature.copy()
            else:
                # Report the similarity before including the current crop.
                score = float(np.clip(self.profile @ detection.feature, -1., 1.))
                if score >= .30:
                    combined = .80*self.profile + .20*detection.feature
                    self.profile = combined / max(np.linalg.norm(combined), 1.e-8)
        left, _, right, bottom = detection.box
        self.hits.append(Point(0, frame, detection.box, ((left+right)/2, bottom),
                               detection.confidence, score, gap))


def _stream_assignment(cost):
    """Rectangular Hungarian matching for the camera's NumPy-only detector runtime.

    There is one spare column per row, so rows <= columns. Column zero is the
    temporary root of the augmenting path. No SciPy binary is loaded here.
    """
    n, m = cost.shape
    if m < n:
        raise ValueError("匹配候选列不足")
    u = np.zeros(n+1)
    v = np.zeros(m+1)
    row = np.zeros(m+1, dtype=int)
    parent = np.zeros(m+1, dtype=int)
    for i in range(1, n+1):
        row[0] = i
        col = 0
        visited = np.zeros(m+1, dtype=bool)
        slack = np.full(m, np.inf)
        while row[col]:
            visited[col] = True
            r = row[col]
            reduced = cost[r-1] - u[r] - v[1:]
            better = (~visited[1:]) & (reduced < slack)
            slack[better] = reduced[better]
            parent[1:][better] = col
            col = int(slack.argmin())+1
            delta = slack[col-1]
            if not np.isfinite(delta):
                raise ValueError("无有效的行人匹配代价")
            u[row[visited]] += delta
            v[visited] -= delta
            slack -= delta
            slack[col-1] = np.inf
        while col:
            prev = parent[col]
            row[col] = row[prev]
            col = prev
    assigned = np.empty(n, dtype=int)
    cols = np.flatnonzero(row[1:])
    assigned[row[cols+1]-1] = cols
    return np.arange(n), assigned


def _associate(pool, detections, frame, fps, recovery, streaming=False):
    """One-to-one assignment. Both unmatched tracks and unused boxes are legal."""
    if not pool or not detections:
        return []
    if streaming:
        linear_sum_assignment = _stream_assignment
    else:
        from scipy.optimize import linear_sum_assignment

    obs = np.array([_geometry(d.box) for d in detections])
    state = np.array([t.state for t in pool])
    age = np.array([frame-t.hits[-1].frame for t in pool], dtype=float)[:, None]
    elapsed = (age-1.)/fps
    # Dampen extrapolation after a long absence. Positions are normalized by
    # body size because a distant person moves fewer pixels than a close one.
    centre = state[:, :2] + np.minimum(age, 1.+.75*fps)*np.array([t.velocity for t in pool])
    delta = np.abs(centre[:, None, :] - obs[None, :, :2])
    size = state[:, None, 2:]
    seen = obs[None, :, 2:]
    inter = np.clip(.5*(size+seen)-delta, 0., np.minimum(size, seen)).prod(axis=2)
    union = size.prod(axis=2) + seen.prod(axis=2)-inter
    iou = inter/np.maximum(1., union)
    height = np.maximum(12., (size[:, :, 1]+seen[:, :, 1])*.5)
    error = np.hypot(delta[:, :, 0], delta[:, :, 1])/height
    scale = np.abs(np.log(seen[:, :, 1]/size[:, :, 1]))
    shift = np.linalg.norm(state[:, None, :2]-obs[None, :, :2], axis=2)/height
    max_step = .20 + 1.75*age/fps
    allowed = ((shift <= max_step) & (scale < .64)
               & (error <= .27 + 1.45/fps + .93*elapsed))
    cost = .42*(1.-iou) + .82*error + .34*scale + .22*elapsed
    rows = [(i,t.profile) for i,t in enumerate(pool) if t.profile is not None]
    cols = [(j,d.feature) for j,d in enumerate(detections) if d.feature is not None]
    if rows and cols:
        ii, a = zip(*rows)
        jj, b = zip(*cols)
        scores = np.einsum("ik,jk->ij", np.array(a), np.array(b))
        ix = np.ix_(ii,jj)
        if recovery:
            sim = np.full(cost.shape, -1.)
            sim[ix] = scores
            allowed &= (sim >= .72) & (scale < .46)
            cost = .33*error + .22*scale + 1.9*(1.-sim) + .08*elapsed
        else:
            allowed[ix] &= (scores > .16) | (iou[ix] > .56)
            cost[ix] += 1.05*(.56-scores)
    elif recovery:
        return []
    cost[~allowed] = 1.e6
    skip = np.full((len(pool), len(pool)), 1.05)
    ii, jj = linear_sum_assignment(np.column_stack((cost,skip)))
    return [(pool[i],int(j)) for i,j in zip(ii,jj) if j < len(detections)]


class Tracker:
    """Keep only live appearance profiles. Output contains observations, never crops."""
    def __init__(self, fps, reid, *, streaming=False):
        self.fps = fps
        self.reid = reid
        self.streaming = streaming
        self.short_gap = max(1, round(.45*fps))
        self.max_gap = max(self.short_gap, round(2*fps)) if reid else self.short_gap
        self.active = []
        self.history = []
        self.frame = -1

    def step(self, frame, detections):
        if frame <= self.frame:
            raise ValueError("跟踪帧号必须递增")
        previous = self.frame
        self.frame = frame
        recent, lost, new = [], [], []
        active = []
        for track in self.active:
            gap = frame-track.hits[-1].frame-1
            tentative = len(track.hits) < 2
            # A camera can deliver consecutive samples several recording slots apart.
            if tentative and (track.hits[-1].frame != previous or
                              gap > (self.short_gap if self.streaming else 0)):
                continue
            if gap > self.max_gap:
                continue
            active.append(track)
            if tentative:
                new.append(track)
            elif gap <= self.short_gap:
                recent.append(track)
            elif track.profile is not None:
                lost.append(track)
        self.active = active
        remaining = list(detections)
        if not self.reid:
            remaining = [replace(d,feature=None) for d in remaining]
        for pool in (recent, lost, new):
            taken = set()
            for track, j in _associate(pool, remaining, frame, self.fps, pool is lost, self.streaming):
                track.record(frame, remaining[j])
                taken.add(j)
            remaining = [d for j,d in enumerate(remaining) if j not in taken]
        for detection in remaining:
            track = _Track(frame, detection)
            self.active.append(track)
            if not self.streaming:
                self.history.append(track.hits)

    def paths(self):
        paths = {}
        for hits in self.history:
            if len(hits)<2:
                continue
            key = len(paths)+1
            path = []
            for i,p in enumerate(hits):
                foot = p.foot
                if 0 < i < len(hits)-1 and not p.gap and not hits[i+1].gap:
                    foot = tuple((a+2*b+c)*.25 for a,b,c in zip(hits[i-1].foot,foot,hits[i+1].foot))
                path.append(replace(p, track_id=key, foot=foot))
            paths[key] = path
        return paths


FIELDS = ("frame_id","time_s","track_id","confidence","x","y","w","h",
          "foot_x","foot_y","gap_frames","similarity")
CAMERA_FIELDS = FIELDS + ("detection_frame", "camera_id")


def track_row(p, fps):
    x,y,r,b = p.box
    seconds = p.frame/fps if p.time_s is None else p.time_s
    values = [p.frame, f"{seconds:.6f}", p.label, f"{p.confidence:.6f}",
              *(f"{v:.3f}" for v in (x,y,r-x,b-y,*p.foot)), p.gap,
              "" if p.similarity is None else f"{p.similarity:.6f}"]
    if p.detection_frame is not None:
        values.extend([p.detection_frame, p.camera_id])
    return values


def export_tracks(file, paths, fps):
    with Path(file).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        camera = any(path and path[0].detection_frame is not None for path in paths.values())
        writer.writerow(CAMERA_FIELDS if camera else FIELDS)
        for path in paths.values():
            for p in path:
                writer.writerow(track_row(p, fps))


def load_tracks(folder):
    paths = {}
    with (Path(folder)/"tracks.csv").open(encoding="utf-8-sig", newline="") as stream:
        data = csv.DictReader(stream)
        if not set(FIELDS).issubset(data.fieldnames or []):
            raise ValueError("轨迹表缺少必要列，请选择本程序生成的结果文件夹。")
        camera = "detection_frame" in data.fieldnames
        for row in data:
            frame, key = int(row["frame_id"]), int(row["track_id"].removeprefix("T"))
            x,y,w,h,fx,fy,conf = (float(row[k]) for k in ("x","y","w","h","foot_x","foot_y","confidence"))
            score = float(row["similarity"]) if row["similarity"] else None
            gap = int(row["gap_frames"])
            path = paths.setdefault(key, [])
            index = int(row["detection_frame"]) if camera else None
            camera_id = int(row["camera_id"]) if camera else None
            seconds = float(row["time_s"]) if camera else None
            missing = 0
            if path:
                missing = (index-path[-1].detection_frame if camera else frame-path[-1].frame)-1
            if (min(x,y,fx,fy,frame)<0 or min(w,h)<=0 or key<1 or not 0 <= conf <= 1
                    or not all(math.isfinite(v) and v<1.e7 for v in (x,y,w,h,fx,fy))
                    or (score is not None and not -1 <= score <= 1)
                    or (camera and (not math.isfinite(seconds) or min(index, camera_id, seconds)<0))
                    or (path and frame <= path[-1].frame) or gap < 0 or gap != missing):
                raise ValueError(f"轨迹表第 {data.line_num} 行数据无效。")
            path.append(Point(key,frame,(x,y,x+w,y+h),(fx,fy),conf,score,gap,
                              index,camera_id,seconds))
    return paths



# BGR. Use the same ID colour for the box, footpoint and path.
PALETTE = ((196,245,56), (55,186,255), (248,148,255), (255,208,78),
           (119,250,128), (104,109,255), (255,148,145), (90,244,255),
           (166,150,255), (241,240,50), (60,211,163), (189,128,255))
DARK = (34,24,13)


def _xy(point):
    return tuple(round(v) for v in point.foot)


def _trail(image, points, color, thick, full):
    if not points:
        return
    groups, part, gaps = [], [], []
    for p in points:
        xy = _xy(p)
        if p.gap and part:
            gaps.append((part[-1],xy))
            groups.append(np.asarray(part,np.int32))
            part = []
        part.append(xy)
    groups.append(np.asarray(part,np.int32))
    for a,b in gaps:
        # Dashes indicate missing detections. Never insert predicted points in the CSV.
        n = max(2,round(math.dist(a,b)/max(4,2*thick)))
        for i in range(0,n,2):
            pts = [[round(x+(y-x)*k/n) for x,y in zip(a,b)] for k in (i,i+1)]
            groups.append(np.array(pts,np.int32))
    cv2.polylines(image,groups,False,DARK,thick+2,cv2.LINE_AA)
    cv2.polylines(image,groups,False,color,thick,cv2.LINE_AA)
    if full:
        cv2.circle(image,_xy(points[0]),thick+3,DARK,-1,cv2.LINE_AA)
        cv2.circle(image,_xy(points[0]),thick+3,color,2,cv2.LINE_AA)
    cv2.circle(image,_xy(points[-1]),thick+2,DARK,-1,cv2.LINE_AA)
    cv2.circle(image,_xy(points[-1]),thick+1,color,-1,cv2.LINE_AA)


def _box(image, p, color, line, occupied):
    height,width = image.shape[:2]
    x,y,r,b = (round(v) for v in p.box)
    cv2.rectangle(image,(x,y),(r,b),color,line,cv2.LINE_AA)
    scale = max(.41, min(height,width)/1280)
    weight = max(1,round(scale*1.5))
    text = p.label
    (w,h),base = cv2.getTextSize(text,cv2.FONT_HERSHEY_SIMPLEX,scale,weight)
    tw,th = w+9,h+base+6
    loc = None
    for top in (y-th,y,b,b-th):
        for left in (x,r-tw):
            a = max(0,min(width-tw,left))
            c = max(0,min(height-th,top))
            if not any(a<u+sw and u<a+tw and c<v+sh and v<c+th for u,v,sw,sh in occupied):
                loc = a,c
                break
        if loc:
            break
    if loc is None:
        loc = max(0,min(width-tw,x)), max(0,y-th)
    a,c = loc
    occupied.append((a,c,tw,th))
    cv2.rectangle(image,(a,c),(a+tw,c+th),color,-1)
    cv2.putText(image,text,(a+4,c+h+3),cv2.FONT_HERSHEY_SIMPLEX,scale,DARK,weight,cv2.LINE_AA)


def render_track(image, path, frame):
    """Viewer: only the requested ID, complete history through the current frame."""
    points = [p for p in path if p.frame <= frame]
    if not points:
        return
    p = points[-1]
    color = PALETTE[(p.track_id-1)%len(PALETTE)]
    line = max(2, round(min(image.shape[:2])/340))
    _trail(image,points,color,line+1,True)
    if p.frame == frame:
        _box(image,p,color,line,[])


def render_frame(image, paths, observations, fps):
    """Overview video: only recent trails of currently observed people."""
    line = max(1,round(min(image.shape[:2])/350))
    visible = []
    for key,i in observations:
        path = paths[key]
        p = path[i]
        start = i
        while start and path[start-1].frame >= p.frame-round(3*fps):
            start -= 1
        color = PALETTE[(key-1)%len(PALETTE)]
        _trail(image,path[start:i+1],color,line,False)
        visible.append((p,color))
    occupied = []
    for p,color in visible:
        _box(image,p,color,line,occupied)
