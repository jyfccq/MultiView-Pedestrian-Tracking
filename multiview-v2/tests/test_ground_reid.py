from types import SimpleNamespace
from threading import Event
import unittest
import numpy as np

from app.ground_tracking import (Peak, associate_peaks, build_tracks, parse_id,
                                 without_recovery)
from app.ground_reid import adjust_costs, pair_view, recover_gaps


class GroundReIDTests(unittest.TestCase):
    def test_mode_scoped_search(self):
        self.assertEqual(parse_id("R005", reid=True), 5)
        self.assertEqual(parse_id(" 5 ", reid=True), 5)
        self.assertIsNone(parse_id("G005", reid=True))
        self.assertIsNone(parse_id("R005"))

    def test_view_assignment(self):
        uv = np.array([[[50, 200],[55, 200],[-10000,-10000]],
                       [[50, 110],[55, 110],[-10000,-10000]],
                       [[50, 30],[55, 30],[-10000,-10000]]], dtype=float)
        boxes = [(25,30,75,200,.8), (300,30,400,200,.9)]
        result = pair_view(uv, boxes, [False,False,False])
        self.assertEqual(len(result),1)
        self.assertEqual(result[0][:2],(0,0))
        self.assertFalse(pair_view(uv,[],[False]*3))
        self.assertFalse(pair_view(uv[:,:0],boxes,[]))

    def test_long_gap_requires_appearance(self):
        tracks = [SimpleNamespace(profile=np.array([1.,0.])), SimpleNamespace(profile=None)]
        peaks = [Peak((30,10),.7,"a"), Peak((33,13),.7,"b")]
        costs = np.zeros((2,2))
        allowed = np.ones((2,2),bool)
        adjust_costs(tracks,peaks,50,{(50,"a"):np.array([1.,0.])},costs,allowed,
                     np.array([[True],[False]]))
        self.assertEqual(allowed.tolist(),[[True,False],[True,True]])
        self.assertLess(costs[0,0],costs[0,1])
        self.assertEqual(costs[1,0],0.)

    def make_tracks(self, variant="good"):
        groups = {f:[Peak((float(f)*8,0.), .2 if f==10 else .8, "a")] for f in (0,5,10,15,20)}
        looks = {(f,"a"):np.array([1.,0.]) for f in groups}
        if variant == "mismatch":
            looks[10,"a"] = np.array([0.,1.])
        if variant == "missing":
            groups[10] = []
        if variant == "far":
            groups[10] = [Peak((120.,300.),.2,"a")]
        result = associate_peaks(groups, .39, looks)
        recover_gaps(result,groups,.39,looks)
        return result

    def test_recovery_is_reversible_and_observed(self):
        r = self.make_tracks()
        self.assertEqual(len(r.paths[1]),5)
        p = r.by_frame[10][0]
        self.assertTrue(p.recovered)
        self.assertEqual(p.world,(80.,0.))
        self.assertEqual(p.label,"R001")
        self.assertEqual(p.group.score,.2)
        self.assertAlmostEqual(p.similarity,1)
        strict = without_recovery(r)
        self.assertFalse(strict.by_frame[10])
        self.assertEqual(strict.by_frame[15][0].gap,1)
        self.assertEqual(r.by_frame[15][0].gap,0)

    def test_recovery_is_guarded(self):
        for variant in ("mismatch","missing","far"):
            r = self.make_tracks(variant)
            self.assertFalse(r.by_frame[10])
            self.assertEqual(r.by_frame[15][0].gap,1)

    def test_cancel_before_access_to_features(self):
        event = Event()
        event.set()
        store = SimpleNamespace(frames=(0,5),threshold=.39)
        self.assertIsNone(build_tracks(store, cancelled=event, reid_config={}))
