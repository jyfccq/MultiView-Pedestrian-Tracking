"""Synthetic trajectories isolate occupancy, crossing confirmation and heat sampling."""
from dataclasses import FrozenInstanceError
import unittest

import numpy as np

from app.flow import DEFAULT_ZONE, FlowCounter, analyze, validate_zone
from app.single_tracking import Point


def point(key, frame, x, y=50):
    return Point(key,frame,(x-4,y-20,x+4,y),(x,y),.85)


def walk(xs, *, zone=DEFAULT_ZONE):
    counter = FlowCounter(101,101,10,zone)
    rows = []
    for frame,x in enumerate(xs):
        rows.append(counter.step(frame,frame/10,[] if x is None else [point(1,frame,x)]))
    return counter,rows


class ZoneTests(unittest.TestCase):
    def test_validation_and_clockwise(self):
        self.assertEqual(validate_zone(np.array(DEFAULT_ZONE)),DEFAULT_ZONE)
        backwards = tuple(reversed(DEFAULT_ZONE))
        a,_ = walk([10,30,40,90,92])
        b,_ = walk([10,30,40,90,92],zone=backwards)
        self.assertEqual(a.events,b.events)
        for zone in [None,[],[(0,0),(1,1)],DEFAULT_ZONE+(DEFAULT_ZONE[0],),
                     [(0,0),(0.5,0),(1,0),(1,1)],[(0,0),(1,1),(1,0),(0,1)],
                     [(0,0),(.02,0),(.02,.02)],[(0,0),(1,0),(1,1.2)],
                     [(0,0),(float("nan"),0),(0,1)],[(i/33,.5) for i in range(33)]]:
            with self.subTest(zone=zone),self.assertRaises(ValueError):
                validate_zone(zone)

    def test_concave_zone_and_diagonal_boundary(self):
        # The missing top-right part of this L is outside the area.
        zone = ((0.,0.),(.5,0.),(.5,.5),(1.,.5),(1.,1.),(0.,1.))
        counter = FlowCounter(101,101,10,zone)
        for frame,y in enumerate([30,50,61,64]):
            row = counter.step(frame,frame/10,[point(13,frame,70,y)])
            self.assertEqual(row.count,int(y>=50))
        event, = counter.events
        self.assertEqual((event.x,event.y),(70.,50.))
        diag = FlowCounter(101,101,10,((0.,0.),(1.,0.),(0.,1.)))
        for i,x in enumerate([80,30,28]):
            diag.step(i,i/10,[point(5,i,x,60)])
        self.assertAlmostEqual(diag.events[0].x,40.)
        self.assertAlmostEqual(diag.events[0].y,60.)

    def test_limits_and_invalid_observations(self):
        for size in [(0,100,10),(10,1,10),(10,10,0),(10,10,float("nan"))]:
            with self.assertRaises(ValueError):
                FlowCounter(*size)
        counter = FlowCounter(101,101,10)
        for args in [(0,0,[point(2,0,12),point(2,0,44)]),
                     (0,0,[point(2,0,400)]),(0,0,[point(0,0,55)]),
                     (0,0,[point(3,1,34)]),(0,0,[point(1,0,float("nan"))])]:
            with self.assertRaises(ValueError):
                counter.step(*args)
        self.assertFalse(counter.heatmap().any())
        counter.step(0,.1,[])
        with self.assertRaises(ValueError):
            counter.step(0,.2,[])
        with self.assertRaises(ValueError):
            counter.step(1,.05,[])


class FlowTests(unittest.TestCase):
    def test_in_zone_birth_and_lost_ids_are_not_crossings(self):
        c = FlowCounter(101,101,10)
        a = c.step(0,0,[point(12,0,50),point(2,0,25),point(8,0,87)])
        self.assertEqual((a.ids,a.count,a.total,a.peak),((2,12),2,3,2))
        with self.assertRaises(FrozenInstanceError):
            a.count = 1
        b = c.step(1,.1,[])
        self.assertEqual((b.count,b.total,b.peak),(0,0,2))
        c.step(2,.2,[point(14,2,71)])
        self.assertFalse(c.events)

    def test_direction_timestamp_and_repeated_passage(self):
        c,rows = walk([15,22,24.9,25.2,27,31,45,78,82,72,71])
        self.assertEqual([(e.direction,e.frame,e.confirmed_frame) for e in c.events],
                         [("in",3,5),("out",7,8),("in",9,10)])
        self.assertEqual([e.x for e in c.events],[25.,75.,75.])
        self.assertEqual([e.time_s for e in c.events],[.3,.7,.9])
        self.assertEqual([r.entries for r in rows],[0,0,0,0,0,1,1,1,1,1,2])
        self.assertEqual(rows[-1].exits,1)

    def test_jitter_and_temporary_misses(self):
        c,rows = walk([18,24.8,25.2,25.4,25.7,24.8,29,24,29,None,31])
        self.assertEqual(rows[3].count,1)
        self.assertEqual(rows[-1].entries,0)
        self.assertFalse(c.events)
        c.step(11,1.1,[point(1,11,35)])
        self.assertEqual((c.entries,c.exits),(1,0))

    def test_long_occlusion_does_not_guess_a_passage(self):
        c,rows = walk([14,None,None,None,None,None,54,55,56])
        self.assertEqual(rows[-1].count,1)
        self.assertEqual(len(c.events),0)

    def test_heat_is_full_frame_and_uses_samples_not_slots(self):
        # ID 2 stays outside the region but has more observations, hence a warmer area.
        paths = {2:[point(2,i,9) for i in (0,3,5)],3:[point(3,0,50)]}
        samples = [(0,0.),(3,.105),(5,.204)]
        rows,events,heat = analyze(paths,samples,101,101,25)
        self.assertEqual(len(rows),3)
        self.assertEqual([r.count for r in rows],[1,0,0])
        self.assertEqual(rows[1].time_s,.105)
        self.assertFalse(events)
        self.assertEqual(heat.shape,(101,101))
        self.assertEqual(heat.dtype,np.float32)
        self.assertEqual(heat.max(),1.)
        self.assertTrue(np.all(heat>=0))
        self.assertAlmostEqual(float(heat[50,9]/heat[50,50]),3.,places=4)
        empty = analyze({},[],1280,720,25)[2]
        self.assertEqual(empty.shape,(720,1280))
        self.assertFalse(empty.any())

    def test_full_frame_edge_and_overflow_safe_updates(self):
        c = FlowCounter(1280,720,25,((0,0),(1,0),(1,1),(0,1)))
        for i in range(300):
            row = c.step(i,i/25,[point(2,i,1280,720)])
        self.assertEqual(row.count,1)
        heat=c.heatmap()
        self.assertEqual(heat.shape,(720,1280))
        self.assertGreater(float(heat[-1,-1]),.98)

    def test_offline_and_live_match_and_support_cancel(self):
        path = [point(4,i,x) for i,x in enumerate([9,30,35,78,88])]
        samples = [(p.frame,p.frame/10) for p in path]
        c = FlowCounter(101,101,10)
        expected = [c.step(i,t,[path[i]]) for i,t in samples]
        rows,events,heat = analyze({4:path},samples,101,101,10)
        self.assertEqual(rows,expected)
        self.assertEqual(events,c.events)
        np.testing.assert_allclose(heat,c.heatmap())
        with self.assertRaises(ValueError):
            analyze({4:path},samples[:-1],101,101,10)
        def stop():
            raise InterruptedError()
        with self.assertRaises(InterruptedError):
            analyze({4:path},samples,101,101,10,check=stop)
