"""Offline recovery gates. All inputs come from the tracker, never GT."""
from bisect import bisect_left
from dataclasses import dataclass
from math import dist
from app.ground_spec import spec_for


@dataclass(frozen=True)
class RecoveryDecision:
    keep: bool
    reason: str
    visible_views: int
    paired_views: int
    blocked_views: int
    neighbor_count: int
    margin_cm: float
    risk_band_cm: float
    speed_cm_step: float
    outward_cm_step: float
    residual_cm: float
    gap_steps: int
    local_support: float
    score_floor: float


def _decision(p, regular, times, result):
    k = bisect_left(times, p.frame)
    if k == 0 or k == len(times):
        raise ValueError("恢复点必须位于两个常规观测之间")
    a, b = regular[k-1], regular[k]
    span = (b.frame-a.frame) // result.step
    fraction = (p.frame-a.frame) / (b.frame-a.frame)
    predicted = tuple(x+(y-x)*fraction for x,y in zip(a.position, b.position))
    residual = dist(predicted, p.world)
    speed = dist(a.position, b.position)/span
    vx, vy = ((y-x)/span for x,y in zip(a.position, b.position))
    x, y = p.world
    # Half a sample of motion uncertainty plus one outward step. At a
    # corner consider both boundaries, taking the one at greater risk.
    x0,x1,y0,y1 = spec_for(result.dataset).bounds
    edges = ((x-x0, -vx), (x1-x, vx), (y-y0, -vy), (y1-y, vy))
    def band(v):
        return 100. + min(80., speed*.5 + max(0., v))
    margin, outward = min(edges, key=lambda e: e[0]-band(e[1]))
    width = band(outward)

    # Sum probability mass over a fixed +/- 5-step window. Missing slots
    # have zero mass. No other recovered samples vote for this one.
    support = sum(s.group.score for s in regular[max(0, k-5):k+5]
                  if abs(s.frame-p.frame) <= 5*result.step)/10.
    visible, paired, blocked = p.view_counts
    neighbors = sum(not q.recovered and q.track_id != p.track_id and
                    dist(q.position, p.world) <= 120. for q in result.by_frame[p.frame])
    obscured = blocked/max(1, visible-paired)
    # A longer gap or an inconsistent trajectory requires a stronger peak.
    # Independent cameras and evidence of occlusion protect true gaps.
    floor = (.25 + .50*(.50-support) + .04*min(2, span-2)
             + .04*residual/45. - .07*min(2, max(0, paired-1)) - .08*obscured)
    # In a crowd an isolated view with ambiguous appearance is less reliable.
    ambiguous = neighbors and paired < 2 and (p.similarity or 0.) < .75
    if ambiguous:
        floor += .04*min(2, neighbors)
    # Motion extends the prior 1 m boundary band. Outside that original
    # band, only very weak peaks may be rejected, even on fast exits.
    ceiling = .25 if margin >= 100. else .39
    floor = min(ceiling, max(.10, floor))
    keep = margin >= width or p.group.score >= floor
    if margin >= width:
        reason = "位置在动态边缘区域之外"
    else:
        reason = (f"距风险边界 {margin:.0f} cm，动态范围 {width:.0f} cm，"
                  f"概率 {p.group.score:.3f} {'≥' if keep else '<'} {floor:.3f}")
    reason += (f"。支持 {paired}/{visible} 路，疑似遮挡 {blocked} 路，附近 {neighbors} 人")
    return RecoveryDecision(keep, reason, visible, paired, blocked, neighbors, margin, width,
                            speed, outward, residual, span-1, support, floor)


def adaptive_decisions(optimized):
    """One auditable decision for each candidate left by the optimized filter."""
    decisions = {}
    if optimized.reid:
        for key, path in optimized.paths.items():
            regular = [s for s in path if not s.recovered]
            times = [s.frame for s in regular]
            for p in path:
                if p.recovered:
                    decisions[p.frame, key] = _decision(p, regular, times, optimized)
    return decisions
