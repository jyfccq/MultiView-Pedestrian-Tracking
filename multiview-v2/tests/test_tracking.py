"""Synthetic motion checks. No annotations or camera hardware required."""
import csv
from math import dist
from pathlib import Path
from threading import Event
from tempfile import TemporaryDirectory
import unittest

from app.auto_location import Footpoint
from app.fusion import Group
from app.tracking import MAX_CORRECTION_CM, _positions, export_tracks, track_sequence


def hit(x, y=0., cameras=(0, 1)):
    points = tuple(Footpoint(i, 1, (10, 20), .6, (x, y), (452, 454)) for i in cameras)
    return Group(points, (x, y), 0., "G01" if len(cameras)>1 else "S01")


def sequence(*frames):
    data = {i*5: items for i, items in enumerate(frames)}
    return track_sequence(data, data, 5, "test", 100)


class TrackTests(unittest.TestCase):
    def test_two_hits_and_exclusive_assignment(self):
        data = sequence([hit(0), hit(50)], [hit(40)], [hit(70)])
        self.assertEqual(len(data.paths), 1)
        self.assertEqual([p.world for p in data.paths[1]], [(50, 0), (40, 0), (70, 0)])
        self.assertEqual(sequence([hit(0)], [], [hit(5)]).paths, {})
        self.assertEqual(sequence([], []).paths, {})

    def test_crossing_in_reversed_input_order(self):
        data = sequence(*[[hit(a), hit(b)] for a, b in
                          [(0, 300), (60, 240), (120, 180), (120, 180), (60, 240), (0, 300)]])
        self.assertEqual(len(data.paths), 2)
        self.assertEqual([p.world[0] for p in data.paths[1]], [0, 60, 120, 180, 240, 300])
        self.assertEqual([p.world[0] for p in data.paths[2]], [300, 240, 180, 120, 60, 0])
        self.assertEqual(len(data.trail(data.by_frame[15][0], 2)), 2)

    def test_short_and_long_disappearance(self):
        data = sequence([hit(0)], [hit(30)], [], [], [hit(113)], [], [], [], [hit(205)], [hit(235)])
        self.assertEqual(data.by_frame[10], [])
        self.assertEqual(data.by_frame[15], [])
        self.assertEqual(data.by_frame[20][0].track_id, 1)
        self.assertEqual(data.by_frame[20][0].gap, 2)
        self.assertEqual(data.by_frame[40][0].track_id, 2)
        self.assertEqual(len(data.trail(data.by_frame[20][0], 3)), 1)

    def test_no_blind_jump_or_single_only_birth(self):
        self.assertEqual(sequence([hit(0)], [hit(500)]).paths, {})
        self.assertEqual(sequence([hit(0, cameras=(0,))], [hit(10, cameras=(0,))]).paths, {})
        data = sequence([hit(0)], [hit(40)], [hit(75, cameras=(1,))], [hit(114, cameras=(4,))])
        self.assertEqual(data.by_frame[10][0].track_id, 1)
        self.assertEqual(data.by_frame[15], [])

    def test_confirmed_track_keeps_priority_over_one_sighting(self):
        data = sequence([hit(0)], [hit(0), hit(60)], [hit(48)])
        self.assertEqual(list(data.paths), [1])
        self.assertEqual([p.world[0] for p in data.paths[1]], [0, 0, 48])
        self.assertEqual(len(data.by_frame[10]), 1)

    def test_estimated_positions_preserve_constant_velocity_and_gaps(self):
        data = sequence([hit(0)], [hit(40)], [], [], [hit(160)], [hit(200)])
        self.assertEqual([p.frame for p in data.paths[1]], [0, 5, 20, 25])
        for p in data.paths[1]:
            self.assertAlmostEqual(p.world[0], p.position[0], places=7)
            self.assertAlmostEqual(p.world[1], p.position[1], places=7)

    def test_measurements_preserved_and_smoothing_bounded(self):
        data = sequence([hit(0)], [hit(40, 20)], [hit(80)], [hit(120)])
        mid = data.paths[1][1]
        self.assertEqual(mid.world, (40, 20))
        self.assertLess(mid.position[1], 20)
        hits = [(5*i, hit(x), 0) for i, x in enumerate([0, 0, 230, 0, 0])]
        for (_, g, _), pos in zip(hits, _positions(hits, 5)):
            self.assertLessEqual(dist(pos, g.world), MAX_CORRECTION_CM+1.e-7)
        with TemporaryDirectory() as folder:
            path = Path(folder)/"measured.csv"
            export_tracks(path, data)
            with path.open(encoding="utf-8-sig", newline="") as stream:
                row = list(csv.DictReader(stream))[1]
            self.assertEqual(row["地面Y_m"], "0.2000")
            self.assertAlmostEqual(float(row["跟踪Y_m"]), mid.position[1]/100, places=4)
            self.assertGreater(float(row["位置修正_cm"]), 0)

    def test_cancel_between_grouping_and_association(self):
        cancel = Event()
        cancel.set()
        self.assertIsNone(track_sequence([0, 5], {}, 5, "test", 100, cancel))

    def test_sequence_validation_and_csv(self):
        with self.assertRaises(ValueError):
            track_sequence([0, 5, 0], {}, 5, "test", 100)
        data = sequence([hit(0)], [hit(40)], [], [hit(120)], [hit(160), hit(500)], [hit(200), hit(520)])
        with TemporaryDirectory() as folder:
            path = Path(folder)/"sample.csv"
            export_tracks(path, data, 1)
            with path.open(encoding="utf-8-sig", newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual([r["原始帧号"] for r in rows], ["0", "5", "15", "20", "25"])
            self.assertEqual(rows[2]["相对时间_s"], "1.5")
            self.assertEqual(rows[2]["距上次观测缺失采样数"], "1")
            self.assertEqual(rows[2]["轨迹ID"], "T001")
