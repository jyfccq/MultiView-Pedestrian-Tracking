"""No model or real input required. A numerical ID is local to one run."""
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from app.review import compare, export_review
from app.review_playback import Segment
from app.single_tracking import Point


def point(key, frame, x=50, gap=0, sample=None):
    return Point(key,frame,(x,30,x+14,90),(x+7,90),.93,None,gap,sample)


class ReviewTests(unittest.TestCase):
    def test_renumbered_tracks_and_unconfirmed_boxes_are_not_switches(self):
        off = {1:[point(1,n) for n in range(4)]}
        on = {17:[point(17,n,x=50.009) for n in range(3)]}
        r = compare(off,on,10)
        self.assertEqual(r.common,3)
        self.assertEqual(r.events,[])
        self.assertEqual(compare(off,{},10).common,0)

    def test_skip_ambiguous_coordinates_even_if_one_side_is_unique(self):
        a = {1:[point(1,0)],2:[point(2,0)]}
        b = {3:[point(3,0)]}
        self.assertEqual(compare(a,b,10).common,0)
        self.assertEqual(compare(b,a,10).common,0)

    def test_bidirectional_splits_and_independent_people(self):
        a = {1:[point(1,0)],2:[point(2,1)],7:[point(7,t,120) for t in range(2)]}
        b = {5:[point(5,t) for t in range(2)], 9:[point(9,0,120)],10:[point(10,1,120)]}
        r = compare(a,b,10)
        self.assertEqual(r.splits,2)
        self.assertEqual({e.kind for e in r.events},{"关闭时换号","开启时换号"})
        self.assertEqual(sum(e.includes(7) for e in r.events),1)

    def test_merge_related_changes_and_export_all_rows(self):
        a = {1:[point(1,0),point(1,2,gap=1)],2:[point(2,1)]}
        b = {10:[point(10,t) for t in range(3)]}
        r = compare(a,b,10)
        self.assertEqual(len(r.events),1)
        event = r.events[0]
        self.assertEqual((event.kind,event.first,event.last),("多次分歧",0,2))
        with TemporaryDirectory() as tmp:
            dst = Path(tmp)/"results.csv"
            r.decisions[0] = "难以判断"
            export_review(dst,r,10)
            with dst.open(encoding="utf-8-sig") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual([item["人工复核"] for item in rows],["难以判断"]*2)
            self.assertEqual([item["关闭_前编号"] for item in rows],["T001","T002"])

    def test_camera_slots_and_synchronous_views(self):
        paths = {8:[point(8,0,sample=0),point(8,3,sample=1),point(8,8,gap=1,sample=3)]}
        r = compare(paths,paths,25)
        self.assertEqual(r.splits,0)
        self.assertEqual(len(r.events),1)
        ev = r.events[0]
        self.assertEqual((ev.first,ev.last,ev.primary.support),(3,8,1))
        seg = Segment(r,ev.primary,25,9,(130,220),[0,3,6,8])
        image = np.zeros((130,220,3),np.uint8)
        for f, time in [(5,3),(6,None),(8,8)]:
            left,right = list(seg.frames(image,f))
            self.assertTrue(np.array_equal(left[0],right[0]))
            self.assertEqual(left[1].frame if left[1] else None,time)
        self.assertFalse(image.any())

    def test_one_sided_disappearance_is_not_a_common_gap(self):
        a = {3:[point(3,5),point(3,7,gap=1)]}
        b = {4:[point(4,t) for t in [5,6,7]]}
        self.assertEqual(compare(a,b,10).events,[])
        self.assertEqual(compare(b,a,10).events,[])
