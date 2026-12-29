"""Coverage for the conservative WILDTRACK post-association recovery check."""
import unittest
from types import SimpleNamespace

from app.ground_tracking import (Peak, ReIDSample, _supported, optimized_recovery,
                                 without_recovery, build_tracks)
from app.tracking import TrackResult


def point(frame, x=-245., y=480., score=.50, recovered=False, key=1):
    return ReIDSample(key, frame, Peak((x, y), score, f"P{key}"), recovered=recovered)


class TestRecovery(unittest.TestCase):
    def test_short_history_is_not_enough_to_veto_an_interior_point(self):
        regular = [point(0), point(10)]
        self.assertTrue(_supported(point(5, 0, 0, .11, True), regular, 5))
        self.assertTrue(_supported(point(5, -200, 800, .11, True), regular, 5))

    def test_all_four_margins_require_low_support(self):
        regular = [point(0), point(10)]
        for x,y in [(-260, 100), (850, 800), (20, -830), (100, 2695)]:
            self.assertFalse(_supported(point(5, x, y, .17, True), regular, 5))
            self.assertTrue(_supported(point(5, x, y, .25, True), regular, 5))

    def test_dense_or_confident_context_protects_weak_peaks(self):
        weak = point(30, score=.15, recovered=True)
        regular = [point(f) for f in (5,10,15,20,35,40,45,55)]
        self.assertTrue(_supported(weak, regular, 5))
        self.assertFalse(_supported(weak, regular[:-1]+[point(60)], 5))
        self.assertTrue(_supported(weak, [point(25,score=.80),point(35,score=.80)], 5))

    def test_rebuild_uses_only_regular_support_without_mutating_input(self):
        points = [point(f, score=.15 if f in (15,20,30) else .5,
                        recovered=f in (15,20,30)) for f in range(0,45,5)]
        result = TrackResult("original",50, tuple(p.frame for p in points), 5,
                             {p.frame:[p] for p in points}, {1:points}, reid=True)
        new = optimized_recovery(result)
        self.assertEqual(new, without_recovery(result))
        self.assertEqual(len(result.paths[1]), 9)
        self.assertEqual(len(new.paths[1]), 6)
        self.assertEqual(new.by_frame[25][0].gap, 2)
        self.assertEqual(new.by_frame[35][0].gap, 1)
        self.assertEqual(new.by_frame[30], [])
        self.assertEqual(new.by_frame[25][0].position,result.by_frame[25][0].position)
        self.assertEqual(result.by_frame[25][0].gap,0)
        self.assertEqual(new,optimized_recovery(new))

    def test_invalid_mode(self):
        with self.assertRaises(ValueError):
            build_tracks(SimpleNamespace(),recover='unexpected')
