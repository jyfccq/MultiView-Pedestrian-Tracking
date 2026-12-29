"""Ground-plane geometry and export tests using small synthetic examples."""
import csv
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from app.auto_location import Footpoint, GroundProjector, export_frame, locate_frame
from app.mask_loader import DetectionResult


class GroundTests(unittest.TestCase):
    def test_projection_and_map(self):
        # Simple camera looking along +Z from a point 500 cm below the plane.
        k = np.array([[1200, 0, 960], [0, 1100, 540], [0, 0, 1]])
        h = k @ np.diag([1, 1, 500])
        projector = GroundProjector([np.linalg.inv(h)], 5, 450)
        xy = projector.project(0, 1200, 650)
        np.testing.assert_allclose(xy, (100, 50))
        np.testing.assert_allclose(projector.to_map(*xy), (470, 460))

    def test_ray_failures(self):
        horizon = np.array([[1, 0, 0], [0, 1, 0], [0, 1, -200]])
        projector = GroundProjector([horizon], 5, 450)
        for camera, x, y in [(0, 100, 200), (0, 100, 150), (0, np.nan, 500),
                             (0, -5, 600), (1, 140, 300), (-1, 140, 300)]:
            self.assertIsNone(projector.project(camera, x, y))
        self.assertIsNotNone(projector.project(0, 960, 1080))
        with self.assertRaises(ValueError):
            GroundProjector.from_config({"name": "Terrace"})

    def test_file_order_remap_precision_and_outside(self):
        projector = GroundProjector([np.eye(3), np.diag([2, 2, 1])], 5, 450)
        det = DetectionResult([0, 0, 10.11, 20.81, 15.52, 20.29, 23, -140, 15, 20])
        rows = locate_frame(projector, [det], lambda c: 2-c, (1000, 1000))
        self.assertEqual(rows[0].camera, 1)
        self.assertIsNone(rows[0].score)
        np.testing.assert_allclose(rows[0].pixel, (17.87, 41.1))
        np.testing.assert_allclose(rows[0].world, (35.74, 82.2))
        self.assertEqual(locate_frame(projector, [], lambda c: c+1, (1000, 1000)), [])
        outside = locate_frame(projector, [det], lambda c: c+1, (100, 100))[0]
        self.assertIsNone(outside.top)
        self.assertIsNotNone(outside.world)
        self.assertEqual(outside.status, "图外")

    def test_csv_keeps_rejected_rows(self):
        points = [Footpoint(0, 1, (40, 230), None, None, None),
                  Footpoint(1, 1, (920, 1080), .59, (200, -12), (490, 447.6))]
        with TemporaryDirectory() as folder:
            path = Path(folder) / "report.csv"
            export_frame(path, "Mock", 200, points)
            with path.open(encoding="utf-8-sig", newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0]["置信度"], "")
            self.assertEqual(rows[0]["地面X_m"], "")
            self.assertEqual(rows[0]["状态"], "无法投影")
            self.assertEqual(rows[1]["相机"], "C2")
            self.assertEqual(rows[1]["地面Y_m"], "-0.1200")
            self.assertEqual(rows[1]["状态"], "下沿截断")
