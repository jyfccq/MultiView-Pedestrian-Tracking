"""Align two runs by common detections, independent of the arbitrary ID numbers."""
from collections import defaultdict
import csv
from dataclasses import dataclass


def number(key):
    return f"T{key:03d}"


def transition(ids):
    a,b = ids
    return number(a) if a == b else f"{number(a)} → {number(b)}"


@dataclass(frozen=True)
class Change:
    # Both pairs point to identical detections at the two anchors (before and after).
    before: tuple
    after: tuple
    support: int

    @property
    def off(self):
        return (self.before[0].track_id,self.after[0].track_id)

    @property
    def on(self):
        return (self.before[1].track_id,self.after[1].track_id)

    @property
    def first(self):
        return self.before[0].frame

    @property
    def last(self):
        return self.after[0].frame

    @property
    def priority(self):
        return (self.support, self.last-self.first, -self.first)


@dataclass(frozen=True)
class Event:
    changes: tuple

    @property
    def primary(self):
        return max(self.changes, key=lambda c:c.priority)

    @property
    def first(self):
        return min(c.first for c in self.changes)

    @property
    def last(self):
        return max(c.last for c in self.changes)

    @property
    def kind(self):
        if len(self.changes)>1:
            return "多次分歧"
        c = self.primary
        if c.off[0]!=c.off[1]:
            return "关闭时换号"
        if c.on[0]!=c.on[1]:
            return "开启时换号"
        return "共同缺口"

    def includes(self, key):
        return any(key in c.off or key in c.on for c in self.changes)


@dataclass
class Report:
    off: dict
    on: dict
    common: int
    events: list
    decisions: dict

    @property
    def splits(self):
        return sum(e.kind != "共同缺口" for e in self.events)


def _by_frame(paths):
    result = defaultdict(list)
    for path in paths.values():
        for p in path:
            result[p.frame].append(p)
    return result


def _pairs(left, right):
    """CSV rounding is 0.01 px per edge or width. Skip ambiguous duplicates."""
    matches = []
    used = defaultdict(int)
    for a in left:
        possible = [b for b in right
                    if abs(a.confidence-b.confidence) < .000002
                    and all(abs(x-y)<.03 for x,y in zip(a.box,b.box))]
        for b in possible:
            used[b.track_id] += 1
        if len(possible)==1:
            matches.append((a, possible[0]))
    return [(a,b) for a,b in matches if used[b.track_id] == 1]


def _merge(changes, fps):
    # Group rapid back-and-forth assignments at a crossing, but never merge
    # unrelated people merely because they moved at the same time.
    groups = []
    for c in sorted(changes, key=lambda x:x.first):
        tags = {(side,key) for side,ids in enumerate([c.off,c.on]) for key in ids}
        group = [c]
        latest = c.last
        for i in range(len(groups)-1,-1,-1):
            end,keys,items = groups[i]
            if end+fps < c.first:
                break
            if tags & keys and c.last-min(x.first for x in items) <= max(3*fps,c.last-c.first):
                tags.update(keys)
                group.extend(items)
                latest = max(latest,end)
                groups.pop(i)
        groups.append((latest,tags,group))
        # Only local groups need to stay sorted. Candidates are visited in start order.
        i = len(groups)-1
        while i and groups[i-1][0] > groups[i][0]:
            groups[i-1],groups[i] = groups[i],groups[i-1]
            i -= 1
    return [Event(tuple(sorted(group, key=lambda x:x.first))) for _,_,group in groups]


def compare(off, on, fps, check=lambda:None):
    """Two-way ID transitions plus interruptions visible on both sides."""
    left, right = _by_frame(off), _by_frame(on)
    grouped = [defaultdict(list),defaultdict(list)]
    common = 0
    for frame in sorted(left.keys() & right.keys()):
        check()
        for pair in _pairs(left[frame],right[frame]):
            common += 1
            for side,p in enumerate(pair):
                grouped[side][p.track_id].append(pair)
    changes, gaps = [], []
    for side, rows in enumerate(grouped):
        for matches in rows.values():
            check()
            # Support on either side of a transition counts consecutive common
            # detections in the same pairing. It is a ranking, not a confidence.
            ids = [p[1-side].track_id for p in matches]
            starts = [0] + [i for i in range(1,len(ids)) if ids[i-1]!=ids[i]] + [len(ids)]
            for prev,i,nxt in zip(starts,starts[1:],starts[2:]):
                changes.append(Change(matches[i-1],matches[i],min(i-prev,nxt-i)))
            if side:
                continue
            for a,b in zip(matches,matches[1:]):
                if a[1].track_id != b[1].track_id:
                    continue
                missing = (b[0].detection_frame-a[0].detection_frame-1
                           if b[0].detection_frame is not None else b[0].frame-a[0].frame-1)
                if missing>0 and b[0].gap==b[1].gap==missing:
                    gaps.append(Event((Change(a,b,missing),)))
    splits = _merge(changes,fps)
    for section in (splits,gaps):
        section.sort(key=lambda e:e.primary.priority, reverse=True)
    return Report(off,on,common,splits+gaps,{})


def export_review(path, report, fps):
    """Export every change within a segment, including the user's review, if any."""
    with open(path, "w", newline="",encoding="utf-8-sig") as output:
        writer = csv.writer(output)
        writer.writerow(["片段","类型","片段起始帧","片段结束帧","前帧","后帧","前时刻_秒","后时刻_秒",
                         "关闭_前编号","关闭_后编号","开启_前编号","开启_后编号",
                         "共同缺失观测数","开启_后帧外观相似度","人工复核"])
        for i,event in enumerate(report.events):
            for change in event.changes:
                a,b = change.first, change.last
                sim = change.after[1].similarity
                writer.writerow([i+1,event.kind,event.first,event.last,a,b,f"{a/fps:.3f}",f"{b/fps:.3f}",
                                 *map(number,change.off),*map(number,change.on),
                                 change.support if event.kind=="共同缺口" else "",
                                 "" if sim is None else f"{sim:.4f}",report.decisions.get(i,"待复核")])
