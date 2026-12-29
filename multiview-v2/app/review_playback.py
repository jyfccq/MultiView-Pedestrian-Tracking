"""Render a synchronized pair from one decoded frame and the two track assignments."""
from bisect import bisect_right
import math
from .single_tracking import render_track


class Segment:
    def __init__(self, report, change, fps, length, shape, samples):
        self.change, self.samples = change, samples
        self.start = max(0, change.first-round(2.2*fps))
        self.end = min(length-1, change.last+round(2.2*fps))
        self.paths = []
        for tracks, ids in ((report.off,change.off), (report.on,change.on)):
            self.paths.append({key: self._clip(tracks[key]) for key in set(ids)})
        self.zoom = self._crop(shape)

    def _clip(self, points):
        # Do not scan the whole recording for every displayed video frame.
        lo = bisect_right(points,self.start-1,key=lambda p:p.frame)
        hi = bisect_right(points,self.end,key=lambda p:p.frame)
        return points[lo:hi]

    def _crop(self, shape):
        h,w = shape
        a,b = self.change.before[0],self.change.after[0]
        # Include the movement before and after the transition. Both panes
        # always show the same field of view, even at the image boundaries.
        points = [a,b]
        for side,keys in enumerate([self.change.off,self.change.on]):
            points += [p for p in self.paths[side][keys[0]] if p.frame < a.frame]
            points += [p for p in self.paths[side][keys[1]] if p.frame > b.frame]
        left,top = min(p.box[0] for p in points),min(p.box[1] for p in points)
        right,bottom = max(p.box[2] for p in points),max(p.box[3] for p in points)
        body = max(a.box[3]-a.box[1],b.box[3]-b.box[1],22)
        width = min(w, math.ceil(max(2.9*body, right-left+1.5*body, (bottom-top+body)*1.76, 190)))
        height = min(h, math.ceil(max(width/1.76,bottom-top+body)))
        x = max(0,min(w-width,round((left+right-width)/2)))
        y = max(0,min(h-height,round((top+bottom-height)/2-.08*body)))
        return (slice(y,y+height),slice(x,x+width))

    def frames(self, image, frame, zoom=True):
        slot = self.samples[bisect_right(self.samples,frame)-1] if self.samples else frame
        for side,keys in enumerate([self.change.off,self.change.on]):
            old,new = keys
            paths = self.paths[side]
            # The common detections determine the comparison endpoints. Where a
            # new ID starts inside the gap, show it from its first observation.
            key = old
            if new!=old and slot>self.change.first:
                if slot>=self.change.last or any(self.change.first<p.frame<=slot for p in paths[new]):
                    key = new
            path = paths[key]
            if old!=new:
                if key==old:
                    path = [p for p in path if p.frame<=self.change.first]
                else:
                    path = [p for p in path if p.frame>self.change.first]
            canvas = image.copy()
            render_track(canvas,path,slot)
            current = next((p for p in reversed(path) if p.frame==slot),None)
            yield (canvas[self.zoom].copy() if zoom else canvas),current
