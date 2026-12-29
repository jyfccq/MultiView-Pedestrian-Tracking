"""Consistency checks use synthetic ground observations only."""
from dataclasses import replace
from types import SimpleNamespace
from threading import Event
import unittest

import numpy as np

from app.ground_consistency import (Evidence, _beyond_edge, _reject, _requests, _safe_to_smooth,
                                    _smooth, _refine, refine_tracks)
from app.ground_tracking import Peak, ReIDSample
from app.tracking import TrackResult


def point(f, x, y=500., key=1, gap=0):
    return ReIDSample(key,f,Peak((float(x),float(y)),.8,f"P{key:03d}"),gap=gap,similarity=.9)


def view(xy):
    return Evidence((0,2),1.2,2,np.array([1.,0.]),xy,4,xy)


def result(path):
    frames = tuple(range(path[0].frame,path[-1].frame+1))
    return TrackResult("ReID",50.,frames,1,{f:[p for p in path if p.frame==f] for f in frames},
                       {1:path},True,"MultiviewX")


class ConsistencyTests(unittest.TestCase):
    def setUp(self):
        self.path = [point(0,200), point(1,260), point(3,380,gap=1), point(4,440)]
        self.r = result(self.path)
        self.store = SimpleNamespace(dataset="MultiviewX", predict=lambda f,t: [],
                                     probability=lambda f: np.full((160,250),.07))
        self.evidence = {(f,1):view((202.+60*f,500.)) for f in self.r.frames}

    def check(self):
        return _refine(self.r, _requests(self.r), self.evidence, self.store)

    def test_two_cameras_support_one_gap_no_extrapolation(self):
        updated, changes = self.check()
        self.assertEqual(len(updated.paths[1]),5)
        p, = updated.by_frame[2]
        self.assertEqual(p.view_counts,(4,2,0))
        self.assertEqual(p.world,(322.,500.))
        self.assertAlmostEqual(p.position[0],320.8)
        self.assertEqual(changes[2,1].action,"fill")
        self.assertEqual(updated.by_frame[3][0].gap,0)
        self.assertFalse(self.r.by_frame[2])
        self.assertEqual(self.r.by_frame[3][0].gap,1)
        self.assertEqual(1, len(changes))

    def test_no_box_no_synthetic_gap(self):
        self.evidence[2,1] = Evidence((),0,0,None,None,4)
        self.store.predict = lambda f,t: [(320.,500.,.1)]
        self.assertFalse(self.check()[0].by_frame[2])

    def test_one_camera_requires_peak_and_identity(self):
        self.evidence[2,1] = replace(self.evidence[2,1],cameras=(0,),close=1,fitted=None)
        self.assertFalse(self.check()[0].by_frame[2])
        self.store.predict = lambda f,t: [(320.,500.,.15)]
        self.assertEqual(self.check()[0].by_frame[2][0].group.label,"P001")
        self.evidence[2,1] = replace(self.evidence[2,1],profile=np.array([0.,1.]))
        self.assertFalse(self.check()[0].by_frame[2])

    def test_no_competing_track_or_long_gap(self):
        self.r.by_frame[2].append(point(2,345,key=2))
        self.assertFalse(_requests(self.r))
        self.assertFalse(_requests(result([point(0,0),point(4,240,gap=3)])))

    def test_short_track_requires_evidence_of_conflict(self):
        pair = self.path[:2]
        strong = view((250.,500.))
        weak = replace(strong,cameras=(2,),quality=.3,close=1)
        self.assertFalse(_reject(pair, [weak,weak]))
        conflict = [pair[0],replace(pair[1],similarity=.3)]
        self.assertTrue(_reject(conflict, [weak,weak]))
        self.assertFalse(_reject(conflict,[weak,strong]))
        self.assertTrue(_beyond_edge(point(0,2498),view((2503.,500.))))
        self.assertFalse(_beyond_edge(point(0,2300),view((2503.,500.))))
        self.assertFalse(_beyond_edge(point(0,2498),weak))

    def test_anchors_at_crossings_endpoints_and_gaps(self):
        v = view((320.,500.))
        for i in range(4):
            self.assertFalse(_safe_to_smooth(self.path,i,v,self.r.by_frame))
        path = [point(f,200+60*f,520 if f==2 else 500) for f in range(5)]
        frames = result(path).by_frame
        self.assertTrue(_safe_to_smooth(path,2,v,frames))
        frames[1].append(point(1,340,key=2))
        self.assertFalse(_safe_to_smooth(path,2,v,frames))
        fixed = np.array([False,True,False,True,False])
        fitted = _smooth(path,[v]*5,fixed)
        for i in (0,2,4):
            self.assertEqual(fitted[i],path[i].position)
        self.assertLessEqual(np.linalg.norm(np.asarray(fitted[1])-path[1].position),18.00001)

    def test_cancel_and_dataset_isolation(self):
        event=Event()
        event.set()
        self.assertIsNone(refine_tracks(self.r,self.store,dict(name="MultiviewX"),cancelled=event))
        with self.assertRaises(ValueError):
            refine_tracks(self.r,self.store,dict(name="Wildtrack"))
