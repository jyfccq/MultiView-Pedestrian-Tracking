"""Geometry-only, frame-local association without cameras or dataset files."""
import csv
from pathlib import Path
import tempfile
import unittest

from app.auto_location import Footpoint
from app.fusion import export_groups, fuse_points


def foot(camera, x, y=0, n=1):
    return Footpoint(camera, n, (x, y), None, (x, y), (x, y))


class AssociationTests(unittest.TestCase):
    def test_no_input_or_invalid_intersection(self):
        self.assertEqual(fuse_points([]), [])
        self.assertEqual(fuse_points([Footpoint(0, 1, (0, 0), .5, None, None)]), [])
        with self.assertRaises(ValueError):
            fuse_points([], 0)

    def test_camera_exclusivity_and_nearest_choice(self):
        a, b, c = foot(0, 0), foot(0, 5, n=2), foot(1, 6)
        groups = fuse_points([a, b, c], 10)
        self.assertEqual([g.members for g in groups], [(b, c), (a,)])
        self.assertEqual(groups[0].world, (5.5, 0))
        self.assertEqual(groups[0].label, "G01")
        self.assertFalse(groups[1].multi)

    def test_chain_and_boundary(self):
        a, b, c = foot(0, 0), foot(1, 60, 80), foot(2, 130, 80)
        self.assertEqual(len(fuse_points([a, b], 100)), 1)
        self.assertEqual(len(fuse_points([a, b], 99)), 2)
        groups = fuse_points([a, b, c], 100)
        self.assertEqual(len(groups), 2)
        self.assertEqual(groups[0].members, (b, c))
        self.assertEqual(groups, fuse_points([c, a, b], 100))

    def test_coordinate_median_and_offmap(self):
        a = Footpoint(0, 1, (2, 3), None, (5, 3), None)
        b, c = foot(1, 8, 4), foot(2, 97, 8)
        group, = fuse_points([a, b, c], 100)
        self.assertEqual(group.world, (8, 4))
        self.assertEqual(group.cameras, "C1 C2 C3")

    def test_export_preserves_assignments_and_rejected(self):
        groups = fuse_points([foot(0, 1), foot(1, 3), foot(2, 208)])
        rejected = Footpoint(3, 1, (600, 50), .7, None, None)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sample.csv"
            export_groups(path, "Mock", 123, 100, groups, [rejected])
            with path.open(encoding="utf-8-sig", newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual([r["本帧组号"] for r in rows], ["G01", "G01", "S01", ""])
            self.assertEqual(rows[0]["融合X_m"], "0.0200")
            self.assertEqual(rows[0]["置信度"], "")
            self.assertEqual(rows[-1]["单路X_m"], "")
            self.assertEqual(rows[-1]["类型"], "无法投影")
