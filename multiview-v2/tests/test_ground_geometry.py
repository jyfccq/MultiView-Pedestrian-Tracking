"""Synthetic seven-camera calibration. No images or annotations needed."""
import unittest
from unittest.mock import patch
from xml.etree import ElementTree

import numpy as np

from app.ground_geometry import project_points, projection


class GroundGeometryTests(unittest.TestCase):
    def setUp(self):
        self.cfg = dict(name="Wildtrack", cameras=7, intrinsic_dir="intrinsic_zero",
                        extrinsic_dir="extrinsic")
        self.distortion = 0
        reader = patch("app.ground_geometry.ElementTree.parse", side_effect=self.camera)
        reader.start()
        self.addCleanup(reader.stop)

    def camera(self, path):
        # A level image plane 100 cm from the grid. The first camera sees (x,y)
        # at pixel (960+x,540+y), and each successive view shifts right by 1 px.
        names = ["CVLab1", "CVLab2", "CVLab3", "CVLab4", "IDIAP1", "IDIAP2", "IDIAP3"]
        kind, camera = path.stem.split("_")
        index = names.index(camera)
        if kind == "intr":
            return ElementTree.fromstring(f"""
              <opencv_storage>
                <camera_matrix><data>100 0 960 0 100 540 0 0 1</data></camera_matrix>
                <distortion_coefficients><data>{self.distortion} 0 0 0 0</data></distortion_coefficients>
              </opencv_storage>""")
        return ElementTree.fromstring(f"""
          <opencv_storage>
            <rvec>0 0 0</rvec><tvec>{index} 0 100</tvec>
          </opencv_storage>""")

    def test_axes_camera_order_and_heights(self):
        grid = projection(self.cfg)
        self.assertEqual(grid.shape, (7, 3, 360, 120, 2))
        self.assertEqual(grid.dtype, np.float32)
        np.testing.assert_array_equal(grid[:, 0, 90, 30, 0], np.arange(965, 972))
        np.testing.assert_array_equal(grid[0, 0, 91, 30], (965, 555))
        np.testing.assert_array_equal(grid[0, 0, 90, 31], (975, 545))
        np.testing.assert_allclose(grid[0, 2, 90, 30], (960 + 500/270, 540 + 500/270))
        np.testing.assert_array_equal(grid[:, 1, 90, 30], project_points(self.cfg, [[5, 5]], 90)[:, 0])

    def test_image_limits_and_negative_depth(self):
        points = [[-960, -540], [959, 539], [960, 0], [0, 540], [-961, 0], [0, -541]]
        uv = project_points(self.cfg, points)
        self.assertEqual(uv.shape, (7, 6, 2))
        self.assertEqual(uv.dtype, np.float32)
        np.testing.assert_array_equal(uv[0, :2], [[0, 0], [1919, 1079]])
        np.testing.assert_array_equal(uv[0, 2:], -10000)
        for height in (-100, -200):
            np.testing.assert_array_equal(project_points(self.cfg, [[0, 0]], height), -10000)
        self.assertEqual(project_points(self.cfg, []).shape, (7, 0, 2))

    def test_invalid_input(self):
        with self.assertRaises(ValueError):
            projection(dict(self.cfg, cameras=6))
        with self.assertRaises(ValueError):
            project_points(self.cfg, [[0, np.nan]])
        self.distortion = 0.15
        with self.assertRaisesRegex(ValueError, "CVLab1.*intrinsic_zero"):
            project_points(self.cfg, [[0, 0]])


if __name__ == "__main__":
    unittest.main()
