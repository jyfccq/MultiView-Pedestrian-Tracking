"""Image-plane zone occupancy, confirmed crossings and relative footpoint density."""
from collections import defaultdict
from dataclasses import dataclass
import math
from numbers import Integral
from typing import Optional

import cv2
import numpy as np


DEFAULT_ZONE = ((.25, .20), (.75, .20), (.75, .80), (.25, .80))


def _sub(a, b):
    return a[0]-b[0], a[1]-b[1]


def _cross(a, b):
    return a[0]*b[1] - a[1]*b[0]


def _intersect(a, b, c, d):
    for i in (0, 1):
        if max(a[i], b[i]) < min(c[i], d[i]) or max(c[i], d[i]) < min(a[i], b[i]):
            return False
    ab, cd = _sub(b, a), _sub(d, c)
    return (_cross(ab, _sub(c, a))*_cross(ab, _sub(d, a)) <= 1.e-16 and
            _cross(cd, _sub(a, c))*_cross(cd, _sub(b, c)) <= 1.e-16)


def validate_zone(zone):
    """Return normalized vertices; a closing copy of the first point is not needed."""
    try:
        vertices = tuple((float(x), float(y)) for x, y in zone)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("区域顶点必须是归一化的横、纵坐标。") from exc
    if not 3 <= len(vertices) <= 32:
        raise ValueError("请绘制 3 到 32 个区域顶点。")
    if any(not 0 <= v <= 1 for p in vertices for v in p):
        raise ValueError("区域顶点必须位于画面内。")
    edges = tuple(zip(vertices, vertices[1:]+vertices[:1]))
    for i, (a, b) in enumerate(edges):
        if any(math.dist(a, c)<.001 for c in vertices[i+1:]):
            raise ValueError("区域顶点重合或太近，请重新绘制。")
        if abs(_cross(_sub(b, a), _sub(vertices[i-1], a))) < 1.e-9:
            raise ValueError("连续三个顶点不能共线，请去掉多余顶点。")
        for j in range(i+2, len(edges)):
            if i == 0 and j == len(edges)-1:
                continue
            if _intersect(a, b, *edges[j]):
                raise ValueError("区域边界不能相交，请按顺序绘制。")
    if abs(sum(_cross(a, b) for a, b in edges)) < .002-1.e-12:
        raise ValueError("区域过小，请至少覆盖画面的 0.1%。")
    return vertices


@dataclass(frozen=True)
class Sample:
    frame: int
    time_s: float
    ids: tuple
    count: int
    total: int
    entries: int
    exits: int
    peak: int


@dataclass(frozen=True)
class Crossing:
    frame: int
    time_s: float
    track_id: int
    direction: str
    x: float
    y: float
    confirmed_frame: int


@dataclass
class _State:
    inside: Optional[bool] = None
    previous: Optional[tuple] = None
    last_time: float = 0.
    pending: Optional[tuple] = None
    clear_hits: int = 0


class FlowCounter:
    """Process one real detector sample per call. Video padding is never a sample."""
    def __init__(self, width, height, fps, zone=DEFAULT_ZONE):
        if (not isinstance(width, Integral) or not isinstance(height, Integral)
                or min(width, height)<2 or not math.isfinite(fps) or fps<=0):
            raise ValueError("视频尺寸和帧率必须有效。")
        self.width, self.height, self.fps = int(width), int(height), float(fps)
        self.zone = validate_zone(zone)
        vertices = [(x*(width-1), y*(height-1)) for x, y in self.zone]
        self._polygon = np.asarray(vertices, np.float32)
        self._edges = [(a, _sub(b, a)) for a, b in zip(vertices, vertices[1:]+vertices[:1])]
        self.margin = max(1., .004*min(width, height))
        self.max_gap = max(.5, 1.5/self.fps)
        self.entries = self.exits = self.peak = 0
        self.events = []
        self._states = {}
        self._frame, self._time = -1, -1.
        # Accumulate on a small floating-point grid. One observation contributes
        # one unit, split between neighbouring bins to preserve subpixel motion.
        self._scale = max(1, math.ceil(min(width,height)/240))
        self._grid = np.zeros((math.ceil(height/self._scale), math.ceil(width/self._scale)),np.float32)

    def _boundary(self, a, b):
        """Last segment intersection entering the final side of a concave zone."""
        motion = _sub(b, a)
        fraction = -1.
        for edge_start, edge in self._edges:
            denom = _cross(motion, edge)
            if abs(denom) < 1.e-12:
                continue
            offset = _sub(edge_start, a)
            t, u = _cross(offset, edge)/denom, _cross(offset, motion)/denom
            if -1.e-5<=t<=1.00001 and -1.e-5<=u<=1.00001:
                fraction = max(fraction, min(1., max(0.,t)))
        if fraction < 0:
            return None
        return a[0]+fraction*motion[0], a[1]+fraction*motion[1]

    def _update(self, key, xy, distance, frame, time_s):
        state = self._states.setdefault(key, _State())
        state.last_time = time_s
        side = distance >= 0
        clear = abs(distance) >= self.margin
        if state.inside is None:
            if clear:
                state.inside = side
        elif side == state.inside:
            state.pending = None
            state.clear_hits = 0
        else:
            if state.pending is None:
                hit = self._boundary(state.previous, xy)
                if hit is not None:
                    state.pending = (frame, time_s, hit)
            state.clear_hits = state.clear_hits+1 if clear else 0
            if state.clear_hits >= 2:
                if state.pending is not None:
                    first, at, (x,y) = state.pending
                    self.events.append(Crossing(first,at,key,"in" if side else "out",x,y,frame))
                    self.entries += int(side)
                    self.exits += int(not side)
                state.inside = side
                state.pending = None
                state.clear_hits = 0
        state.previous = xy

    def _add(self, x, y):
        rows, cols = self._grid.shape
        gx = min(cols-1., max(0., (x+.5)*cols/self.width-.5))
        gy = min(rows-1., max(0., (y+.5)*rows/self.height-.5))
        col, row = int(gx), int(gy)
        dx, dy = gx-col, gy-row
        self._grid[row,col] += (1-dx)*(1-dy)
        if dx:
            self._grid[row,col+1] += dx*(1-dy)
        if dy:
            self._grid[row+1,col] += (1-dx)*dy
            if dx:
                self._grid[row+1,col+1] += dx*dy

    def step(self, frame, time_s, points):
        if (not isinstance(frame,Integral) or frame<=self._frame or not math.isfinite(time_s)
                or time_s<0 or time_s<self._time):
            raise ValueError("采样帧号必须递增，采集时间不能倒退。")
        frame, time_s = int(frame), float(time_s)
        seen = {}
        for p in points:
            key = int(p.track_id)
            if key<=0 or key in seen or p.frame != frame:
                raise ValueError("同一采样帧需要唯一的有效轨迹编号，点与帧号必须对应。")
            x,y = map(float, p.foot)
            # Detection boxes may touch width or height at their far edge.
            if not (0<=x<=self.width and 0<=y<=self.height):
                raise ValueError("轨迹脚点超出视频范围。")
            seen[key] = min(x,self.width-1.), min(y,self.height-1.)

        self._frame, self._time = frame, time_s
        for key,state in list(self._states.items()):
            if time_s-state.last_time > self.max_gap+1.e-6:
                del self._states[key]
            elif key not in seen:
                # A missed sample breaks a pending confirmation. Never confirm
                # with a pair of observations separated by a detector miss.
                state.clear_hits = 0
        inside = []
        for key in sorted(seen):
            xy = seen[key]
            distance = cv2.pointPolygonTest(self._polygon, xy, True)
            if distance>=0:
                inside.append(key)
            self._update(key, xy, distance, frame, time_s)
            self._add(*xy)
        self.peak = max(self.peak,len(inside))
        return Sample(frame,time_s,tuple(inside),len(inside),len(seen),
                      self.entries,self.exits,self.peak)

    def heatmap(self):
        """Full-frame relative observation intensity. Zero is cold; one is the peak."""
        sigma = max(1.25, .022*min(self._grid.shape))
        grid = cv2.GaussianBlur(self._grid,(0,0),sigma,borderType=cv2.BORDER_CONSTANT)
        image = cv2.resize(grid,(self.width,self.height),interpolation=cv2.INTER_LINEAR)
        peak = float(image.max())
        if peak>0:
            image /= peak
        return image


def analyze(paths, samples, width, height, fps, zone=DEFAULT_ZONE, check=None):
    """Return timeline, events ordered by first crossing, and full-frame heatmap."""
    counter = FlowCounter(width,height,fps,zone)
    frames = defaultdict(list)
    if check:
        check()
    for points in paths.values():
        for i,p in enumerate(points):
            if check and i%512==0:
                check()
            frames[p.frame].append(p)
    rows = []
    for i,(frame, seconds) in enumerate(samples):
        if check and i%32==0:
            check()
        rows.append(counter.step(frame,seconds,frames.pop(frame,())))
    if frames:
        raise ValueError("轨迹含有采样表中不存在的帧，请检查 frames.csv。")
    if check:
        check()
    events = sorted(counter.events,key=lambda event:(event.frame,event.track_id))
    return rows,events,counter.heatmap()
