import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from app.ground_tracking import build_tracks, export_tracks, parse_id, path_length


class PeaksOnly:
    threshold = .39

    def __init__(self, rows):
        self.frames = tuple(range(0, len(rows)*5, 5))
        self.rows = rows

    def predict(self, frame, threshold):
        assert threshold == self.threshold
        return np.asarray(self.rows[frame//5], dtype=float).reshape(-1, 3)


class GroundTrackingTests(unittest.TestCase):
    def test_reordered_and_crossing(self):
        rows = []
        for i in range(9):
            # The two pedestrians pass side by side and alternate peak order.
            a, b = (60*i, 0, .90), (480-60*i, 70, .85)
            rows.append([b, a] if i%2 else [a, b])
        result = build_tracks(PeaksOnly(rows))
        self.assertEqual(len(result.paths), 2)
        self.assertEqual(result.paths[1][-1].world, (480, 0))
        self.assertEqual(result.paths[2][-1].world, (0, 70))
        self.assertEqual(result.paths[2][0].label, "G002")
        self.assertTrue(all(len({p.track_id for p in samples}) == 2
                            for samples in result.by_frame.values()))

    def test_misses_are_not_observations(self):
        store = PeaksOnly([[(0,0,.9)], [(40,0,.8)], [], [], [(160,0,.9)], [(200,0,.8)]])
        result = build_tracks(store)
        path = result.paths[1]
        self.assertEqual([s.frame for s in path], [0,5,20,25])
        self.assertEqual([s.gap for s in path],[0,0,2,0])
        self.assertEqual(result.by_frame[10], [])
        self.assertAlmostEqual(path_length(path), .8)
        with TemporaryDirectory() as tmp:
            target = Path(tmp)/"G001.csv"
            export_tracks(target,result,1)
            with target.open(encoding="utf-8-sig") as file:
                rows = list(csv.reader(file))
            self.assertEqual(len(rows), 5)
            self.assertEqual(rows[3][0], 'G001')
            self.assertEqual(rows[3][8:10], ["2",""])
            self.assertRaises(ValueError, export_tracks, target, result, 500)

    def test_isolated_hit_and_expired_track(self):
        p = [(0,0,.75)]
        result = build_tracks(PeaksOnly([p,[],p,p,[],[],[],p,p]))
        self.assertEqual(len(result.paths),2)
        self.assertFalse(result.by_frame[0])
        self.assertEqual([s.frame for s in result.paths[2]], [35,40])

    def test_empty(self):
        result = build_tracks(PeaksOnly([[], [], []]))
        self.assertEqual(result.paths, {})
        self.assertEqual(result.by_frame, {0:[], 5:[], 10:[]})

    def test_search(self):
        for text in ("G359","359"," g359 ","G 0359"):
            self.assertEqual(parse_id(text),359)
        self.assertTrue(all(parse_id(value) is None for value in
                            ("", "T359", "G3.5", "G-1", "G", "123456789")))
