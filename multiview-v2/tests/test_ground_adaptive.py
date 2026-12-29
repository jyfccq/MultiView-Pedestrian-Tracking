"""Controlled, synthetic measurements for the adaptive recovery gates."""
from dataclasses import replace
import unittest

import numpy as np

from app.ground_reid import _view_counts
from app.ground_tracking import (Peak, ReIDSample, adaptive_decisions, adaptive_recovery,
                                 optimized_recovery, without_recovery)
from app.tracking import TrackResult


def sample(t, x, *, key=1, score=.6, weak=False, y=0., views=(3, 1, 0), sim=.85):
    return ReIDSample(key, t, Peak((float(x), float(y)), score, f"P{key}"),
                      similarity=sim, recovered=weak, view_counts=views)


def case(x=-240, score=.31, velocity=0, views=(3, 1, 0), sim=.85, neighbor=None, support=.6):
    samples = [sample(t, x+(t-25)/5*velocity, score=support) for t in (10,15,20,30,35,40)]
    samples.insert(3, sample(25, x, score=score, weak=True, views=views, sim=sim))
    frames = tuple(s.frame for s in samples)
    r = TrackResult('ReID', 50., frames, 5, {s.frame:[s] for s in samples}, {1:samples}, True)
    if neighbor is not None:
        other = sample(25, x, key=2, y=neighbor)
        r.paths[2] = [other]
        r.by_frame[25].append(other)
    return r


def decision(**kwargs):
    return adaptive_decisions(case(**kwargs))[25, 1]


class TestAdaptiveGroundRecovery(unittest.TestCase):
    def test_risk_band_depends_on_direction_and_speed(self):
        self.assertTrue(decision(x=-160, score=.22).keep)
        self.assertTrue(decision(x=-160, score=.22, velocity=35).keep)
        fast = decision(x=-160, score=.22, velocity=-35)
        self.assertFalse(fast.keep)
        self.assertEqual(fast.outward_cm_step,35)
        self.assertEqual(fast.speed_cm_step,35)
        self.assertEqual(fast.score_floor,.25)
        self.assertTrue(decision(x=-160, score=.25, velocity=-35).keep)

    def test_protect_interior_and_dense_regular_support(self):
        self.assertTrue(decision(x=300, score=.12, sim=.6, neighbor=45).keep)
        self.assertFalse(decision().keep)
        self.assertTrue(decision(support=.92).keep)

    def test_blocked_or_multiple_views_protect_plausible_points(self):
        self.assertFalse(decision(views=(3,1,0)).keep)
        self.assertTrue(decision(views=(3,1,1)).keep)
        self.assertTrue(decision(views=(3,2,0)).keep)
        self.assertTrue(decision(views=(1,1,0), score=.35).keep)

    def test_close_competitor_raises_bar_for_ambiguous_appearance(self):
        self.assertFalse(decision(neighbor=80, sim=.65, score=.34).keep)
        self.assertTrue(decision(neighbor=80, sim=.85, score=.34).keep)
        self.assertTrue(decision(neighbor=180, sim=.65, score=.34).keep)

    def test_unpaired_occlusion_is_bounded_per_camera(self):
        uv = np.array([[[50,200],[50,110],[50,20]]] * 6, dtype=float)
        uv[5,0] = -10000.
        box = (20,60,80,260,.8)
        cameras = [[box],[box,box],[(20,60,80,260,.1)],[(20,60,80,202,.9)],[],[box]]
        self.assertEqual(_view_counts(uv, cameras, {0}), (5,1,1))

    def test_no_mutation_recompute_gaps_and_keep_regular_ids(self):
        previous = optimized_recovery(case(neighbor=100))
        decisions = adaptive_decisions(previous)
        self.assertEqual(list(decisions), [(25,1)])
        updated = adaptive_recovery(previous, decisions=decisions)
        self.assertEqual(updated, without_recovery(previous))
        self.assertEqual(previous.by_frame[30][0].gap,0)
        self.assertEqual(len(previous.by_frame[25]),2)
        self.assertEqual([s.track_id for s in updated.by_frame[25]],[2])
        self.assertEqual(updated.by_frame[30][0].gap,1)
        self.assertEqual(adaptive_recovery(updated),updated)
        off = replace(previous, reid=False)
        self.assertIs(adaptive_recovery(off),off)
        self.assertFalse(adaptive_decisions(off))

    def test_recovered_peaks_do_not_vote_for_each_other(self):
        r = case()
        extra = sample(30,-240,score=.35,weak=True)
        r.paths[1][4]=extra
        r.by_frame[30]=[extra]
        a,b = adaptive_decisions(r).values()
        self.assertAlmostEqual(a.local_support,.30)
        self.assertEqual(a.local_support,b.local_support)
        self.assertEqual(a.gap_steps,2)
        self.assertEqual(adaptive_recovery(r).by_frame[35][0].gap,2)

    def test_unbracketed_input_rejected(self):
        r = case()
        r.paths[1]=r.paths[1][3:]
        with self.assertRaises(ValueError):
            adaptive_decisions(r)
