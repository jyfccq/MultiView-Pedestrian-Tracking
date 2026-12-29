"""Offline MultiviewX post-processing. Uses YOLO boxes and occupancy, never labels."""
from collections import defaultdict
from dataclasses import dataclass, replace
from math import dist
import numpy as np
from scipy.linalg import solveh_banded
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from app.ground_geometry import _project, box_feet
from app.ground_reid import pair_view, view_inputs
from app.ground_spec import MULTIVIEWX as SPEC
from app.ground_tracking import Peak, ReIDSample


@dataclass(frozen=True)
class Change:
    action: str
    reason: str
    cameras: str
    quality: float
    evidence: str = ""


@dataclass(frozen=True)
class Evidence:
    cameras: tuple
    quality: float
    close: int
    profile: object
    foot: object
    visible: int
    fitted: object = None

    def change(self, action, reason, evidence=""):
        return Change(action, reason, " ".join(f"C{c+1}" for c in self.cameras),
                      self.quality, evidence)


def _unit(items):
    if not items:
        return None
    v = sum(items)
    norm = np.linalg.norm(v)
    return v/norm if norm > 1.e-6 else None


def _requests(tracks):
    """Only bracketed short gaps. Never extrapolate before entry or after exit."""
    requests = defaultdict(list)
    for key,path in tracks.paths.items():
        for a,b in zip(path,path[1:]):
            dt = b.frame-a.frame
            if dt not in (2,3) or not 35. <= dist(a.position,b.position)/dt <= 73.:
                continue
            for f in range(a.frame+1, b.frame):
                t = (f-a.frame)/dt
                center = tuple((1.-t)*x+t*y for x,y in zip(a.position,b.position))
                if all(dist(p.position,center) >= 46. for p in tracks.by_frame[f]):
                    requests[f].append((key,center,a,b))
    return requests


def _pool(rows, xy, visible):
    # Back-projected raw feet become uncertain for distant and truncated boxes.
    # Only use those near the prediction. Preserve actual camera membership.
    profiles, feet = [], []
    for cam,quality,foot,vector,*_ in rows:
        if vector is not None:
            profiles.append(quality*vector)
        if dist(foot,xy) < 50.:
            feet.append((quality,foot))
    center = None
    if feet:
        total = sum(q for q,_ in feet)
        center = tuple(sum(q*p for q,p in feet)/total)
    fitted = None
    if len(rows) >= 2:
        # Linearized reprojection in native (distorted) pixels. Mid-body X is
        # usually more reliable than the lower edge of a partially hidden box.
        matrix = np.vstack([r[4] for r in rows])
        delta = np.concatenate([r[5] for r in rows])
        # Prior around the track prediction keeps near-parallel rays stable.
        offset = np.linalg.solve(matrix.T@matrix+.15*np.eye(2),matrix.T@delta)
        fitted = tuple(xy+offset)
    return Evidence(tuple(c for c,*_ in rows),sum(r[1] for r in rows),len(feet),
                    _unit(profiles),center,visible,fitted)


def _views(tracks, requests, cfg, cancelled, progress):
    boxes,vectors = view_inputs(cfg,tracks.frames,cancelled,progress)
    if vectors is None:
        return None
    feet = box_feet(cfg,boxes,tracks.frames)
    rows = {f: [(p.track_id,p.position) for p in tracks.by_frame[f]] +
               [(k,x) for k,x,_,_ in requests[f]] for f in tracks.frames}
    xy = np.asarray([x for row in rows.values() for _,x in row],float).reshape(-1,2)
    if not len(xy):
        return {}
    heights = np.asarray(SPEC.heights)
    uv = _project(cfg,xy,heights)
    dx = (_project(cfg,xy+[2.,0.],heights)-uv)/2.
    dy = (_project(cfg,xy+[0.,2.],heights)-uv)/2.
    evidence,offset = {},0
    for f,row in rows.items():
        if cancelled is not None and cancelled.is_set():
            return None
        if f % 50 == 0:
            progress(f"正在逐帧核对六路检测框  {f}/{len(rows)}")
        stop = offset+len(row)
        view = uv[:,:,offset:stop]
        visible = ((view[:,0,:,0]>=0) & (view[:,1,:,0]>=0)).sum(axis=0)
        weak = [i>=len(tracks.by_frame[f]) for i in range(len(row))]
        support = defaultdict(list)
        for cam in range(SPEC.cameras):
            # One projection per box in each camera. Existing tracks take priority.
            for i,j,q in pair_view(view[cam],boxes[f,cam],weak):
                v = vectors.get((f,cam,j+1))
                x1,y1,x2,y2,_ = boxes[f,cam][j]
                x = (x1+x2)*.5
                a = offset+i
                jac = np.array([[dx[cam,1,a,0],dy[cam,1,a,0]],
                                [.5*dx[cam,0,a,1],.5*dy[cam,0,a,1]]],float)
                residual = np.array([x-uv[cam,1,a,0],.5*(y2-uv[cam,0,a,1])])
                # A displaced projection left the sensor. Discard its derivative.
                jac[np.linalg.norm(jac,axis=1)>25.] = 0.
                support[i].append((cam,q,feet[f,cam][j],v,jac,residual))
        for i,(key,x) in enumerate(row):
            evidence[f,key] = _pool(support[i],x,int(visible[i]))
        offset = stop
    return evidence


def _speed(a,b):
    return dist(a.position,b.position)/(b.frame-a.frame)


def _reject(path, views):
    # A two-hit track cannot provide a reliable velocity estimate. Check
    # conflicts between camera support and appearance instead of speed alone.
    if len(path) != 2:
        return False
    if not any(v.cameras for v in views):
        return True
    # Require a second indication of poor identity or geometry.
    similarity = path[-1].similarity
    conflict = similarity is not None and similarity < .60
    return conflict and all(v.close < 2 and v.quality < .60 for v in views)


def _margin(xy):
    x,y = xy
    return min(x,y,2500.-x,1600.-y)


def _beyond_edge(p, v):
    """Only trim endpoints with independent evidence of crossing the region."""
    if _margin(p.position) >= 20. or v.fitted is None or v.quality < .5:
        return False
    return _margin(v.fitted) < -1.


def _smooth(path, views, movable):
    """Solve for displacements, keeping unsafe positions fixed in the fit.

    Penalize observation error, acceleration of the trajectory and rapid
    changes in the correction itself. All terms use cm per sample step.
    """
    n = len(path)
    if n < 3 or not np.any(movable):
        return [p.position for p in path]
    raw = np.array([p.world for p in path])
    old = np.array([p.position for p in path])
    dt = np.diff([p.frame for p in path])
    velocity = np.diff(raw,axis=0)/dt[:,None]
    bend = np.linalg.norm(np.diff(velocity,axis=0),axis=1)
    # Downweight a noisy isolated point, but do not cut across a supported turn.
    confidence = np.array([min(1.,v.quality/1.2) for v in views])
    weight = .5 + confidence + .5*np.array([p.group.score for p in path])
    left,right = 1./dt[:-1],1./dt[1:]
    middle = -(left+right)
    penalty = 10.*2./(dt[:-1]+dt[1:])/(1.+confidence[1:-1]*(bend/30.)**2)
    coeffs = (left,middle,right)
    original_bend = sum(c[:,None]*old[j:j+n-2] for j,c in enumerate(coeffs))
    rhs = weight[:,None]*(raw-old)
    band = np.zeros((3,n))
    band[0] = weight
    for j,c in enumerate(coeffs):
        band[0,j:j+n-2] += penalty*c*c
        rhs[j:j+n-2] -= (penalty*c)[:,None]*original_bend
    band[1,:-2] += penalty*left*middle
    band[1,1:-1] += penalty*middle*right
    band[2,:-2] += penalty*left*right
    # Couple adjacent corrections. Eliminate fixed variables before solving
    # rather than splicing unaltered points into a fitted curve afterwards.
    band[0,:-1] += 2.
    band[0,1:] += 2.
    band[1,:-1] -= 2.
    for j in (1,2):
        band[j,:-j] *= movable[j:] & movable[:-j]
    rhs[~movable] = 0.
    delta = solveh_banded(band,rhs,lower=True)
    shift = np.linalg.norm(delta,axis=1)
    safe = old+delta*(18./np.maximum(18.,shift))[:,None]
    return list(map(tuple,np.clip(safe,raw.min(axis=0),raw.max(axis=0))))


def _cosine(ev, a, b):
    if ev.profile is None:
        return None
    profile = _unit([v.profile for v in (a,b) if v.profile is not None])
    return float(np.clip(ev.profile@profile,-1.,1.)) if profile is not None else None


def _fill(frame, rows, tracks, evidence, store, changes):
    if not rows:
        return []
    # Peaks are extracted using the same NMS order as the original tracking.
    # A peak or camera box already used by a track cannot fill a second track.
    claimed = {p.group.label for p in tracks.by_frame[frame]}
    peaks = [Peak((float(x),float(y)),float(score),f"P{i:03d}")
             for i,(x,y,score) in enumerate(store.predict(frame,.005),1)
             if f"P{i:03d}" not in claimed]
    matches = {}
    if peaks:
        cost = cdist([xy for _,xy,_,_ in rows],[p.world for p in peaks])
        cost[cost > 30.] = 1.e6
        ii,jj = linear_sum_assignment(cost)
        matches = {i:peaks[j] for i,j in zip(ii,jj) if cost[i,j] < 1.e6}
    added = []
    for i,(key,xy,a,b) in enumerate(rows):
        ev = evidence[frame,key]
        if not 45. <= _speed(a,b) <= 70. or (b.similarity is not None and b.similarity < .5):
            continue
        sim = _cosine(ev,evidence[a.frame,key],evidence[b.frame,key])
        if not ev.cameras or (sim is not None and sim < .55):
            continue
        if i in matches:
            obs = matches[i]
            kind = "融合峰"
            if len(ev.cameras)==1 and (sim is None or sim < .65):
                continue
        elif ev.fitted is not None and ev.quality >= .5:
            # Respect a genuine multi-view observation even when NMS has no peak.
            if ev.close >= 2 and dist(xy,ev.foot) <= 30.:
                observation,kind = ev.foot,"多路脚点"
            elif dist(xy,ev.fitted) <= 25. and sim is not None and sim >= .65:
                observation,kind = ev.fitted,"多视角重投影"
            else:
                continue
            x,y = observation
            if not (0. <= x < 2500. and 0. <= y < 1600.):
                continue
            prob = float(store.probability(frame)[int(y//10),int(x//10)])
            obs = Peak(observation,prob,f"F{key}")
        else:
            continue
        estimate = tuple(.6*x+.4*y for x,y in zip(xy,obs.world))
        if any(dist(estimate,p.position)<45. for p in tracks.by_frame[frame]+added):
            continue
        added.append(ReIDSample(key,frame,obs,estimate=estimate,similarity=sim,recovered=True,
                                view_counts=(ev.visible,len(ev.cameras),0)))
        changes[frame,key] = ev.change("fill",f"{len(ev.cameras)} 路检测框支持，{kind}与运动预测相距 {dist(xy,obs.world):.1f} cm",kind)
    return added


def _safe_to_smooth(path, i, view, by_frame):
    """Leave endpoints, gaps and nearby crossings at the original coordinates.

    A competing walker can be missing at this instant but visible on either
    side. Examine the neighboring snapshots too, without using recovered
    positions generated by this refinement pass as independent support.
    """
    if not 0 < i < len(path)-1 or len(view.cameras)<2 or view.quality < .5:
        return False
    a,p,b = path[i-1:i+2]
    if p.gap or b.gap or any(s.recovered for s in (a,p,b)):
        return False
    return all(q.track_id == p.track_id or dist(p.position,q.position) >= 100.
               for t in (a.frame,p.frame,b.frame) for q in by_frame[t])


def _refine(tracks, requests, evidence, store):
    paths,changes = {},{}
    for key,path in tracks.paths.items():
        views = [evidence[p.frame,key] for p in path]
        if _reject(path,views):
            for p,v in zip(path,views):
                changes[p.frame,key] = v.change("remove","仅出现两次，外观或相机证据不足，缺少多路脚点支持")
            continue
        paths[key] = []
        movable = np.array([_safe_to_smooth(path,i,v,tracks.by_frame) for i,v in enumerate(views)])
        for i,(p,v,xy) in enumerate(zip(path,views,_smooth(path,views,movable))):
            if len(path)>=4 and (p is path[0] or p is path[-1]) and _beyond_edge(p,v):
                changes[p.frame,key] = v.change("remove","轨迹端点靠近场地边界，多视角反投影指向区域外")
                continue
            movement = dist(p.position,xy)
            if movement >= .2 and movable[i]:
                changes[p.frame,key] = v.change("smooth",f"{len(v.cameras)} 路支持，按观测质量与转弯幅度调整 {movement:.1f} cm")
                p = replace(p,estimate=xy)
            paths[key].append(p)
    removed = {k for k,d in changes.items() if d.action == "remove"}
    for f in tracks.frames:
        candidates = [row for row in requests[f] if row[0] in paths and
                      not any((s.frame,row[0]) in removed for s in row[2:])]
        for p in _fill(f,candidates,tracks,evidence,store,changes):
            paths[p.track_id].append(p)
    by_frame = {f:[] for f in tracks.frames}
    for key,path in paths.items():
        path.sort(key=lambda p:p.frame)
        for i,p in enumerate(path):
            gap = p.frame-path[i-1].frame-1 if i else 0
            if gap != p.gap:
                path[i] = p = replace(p,gap=gap)
            by_frame[p.frame].append(p)
    return replace(tracks,paths=paths,by_frame=by_frame,
                   source=tracks.source+" + 多视角校验"),changes


def refine_tracks(optimized, store, cfg, *, cancelled=None, progress=None):
    """Refine only the six-view offline result, leaving other modes intact."""
    if (cfg.get("name") != SPEC.dataset or optimized.dataset != SPEC.dataset or
            not optimized.reid or optimized.step != 1 or store.dataset != SPEC.dataset):
        raise ValueError("多视角校验需要 MultiviewX 的 ReID 优化版轨迹")
    if cancelled is not None and cancelled.is_set():
        return None
    progress = progress or (lambda _:None)
    requests = _requests(optimized)
    evidence = _views(optimized,requests,cfg,cancelled,progress)
    if evidence is None or cancelled is not None and cancelled.is_set():
        return None
    progress("正在按观测质量平滑轨迹并核对断点")
    return _refine(optimized,requests,evidence,store)
