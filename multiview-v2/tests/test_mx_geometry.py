"""MultiviewX's metre units, negative depth and lens model, without dataset files."""
import unittest
from unittest.mock import patch
from xml.etree import ElementTree

import numpy as np

from app.ground_geometry import inverse_ground, project_points, projection


class MultiviewXGeometryTests(unittest.TestCase):
    def setUp(self):
        self.cfg = dict(name="MultiviewX", cameras=6, intrinsic_dir="intrinsic",
                        extrinsic_dir="extrinsic")
        self.coeffs = [0, 0, 0, 0, 0]
        reader = patch("app.ground_geometry.ElementTree.parse", side_effect=self.camera)
        reader.start()
        self.addCleanup(reader.stop)

    def camera(self, path):
        kind, name = path.stem.split("_")
        self.assertIn(name, [f"Camera{i}" for i in range(1, 7)])
        if kind == "intr":
            return ElementTree.fromstring(f"""
              <opencv_storage>
                <camera_matrix><data>900 0 960 0 900 540 0 0 1</data></camera_matrix>
                <distortion_coefficients><data>{' '.join(map(str, self.coeffs))}</data></distortion_coefficients>
              </opencv_storage>""")
        # Surface at depth -10 m. Successive cameras shift 10 cm along X.
        x = (int(name[-1])-1)*.1
        return ElementTree.fromstring(f"""
          <opencv_storage>
            <rvec><data>0 0 0</data></rvec>
            <tvec><data>{-x} 0 -10</data></tvec>
          </opencv_storage>""")

    def test_grid_orientation_scale_and_default_heights(self):
        grid = projection(self.cfg)
        self.assertEqual(grid.shape, (6, 3, 160, 250, 2))
        self.assertEqual(grid.dtype, np.float32)
        np.testing.assert_allclose(grid[:, 0, 0, 0, 0], 955.5 + 9*np.arange(6))
        np.testing.assert_allclose(grid[0, 0, 1, 0], (955.5, 526.5))
        np.testing.assert_allclose(grid[0, 0, 0, 1], (946.5, 535.5))
        np.testing.assert_allclose(grid[0, 2, 0, 0], (960-45/8.2, 540-45/8.2))
        np.testing.assert_array_equal(grid[:, 1, 0, 0], project_points(self.cfg, [[5, 5]], 90)[:, 0])

    def test_distorted_forward_and_reverse(self):
        # Tangential shift in C4 cannot be recovered from a homography alone.
        self.coeffs = [.02, -.015, .001, -.034, .011]
        world = np.array([[800., 300.], [400., 550.], [150., 0.]])
        uv = project_points(self.cfg, world)
        x, y = -.8, -.3
        r2 = x*x + y*y
        radial = 1 + .02*r2 - .015*r2**2 + .011*r2**3
        xd = x*radial + .002*x*y - .034*(r2+2*x*x)
        yd = y*radial + .001*(r2+2*y*y) - .068*x*y
        np.testing.assert_allclose(uv[0, 0], (960+900*xd, 540+900*yd), atol=.001)
        for cam in range(6):
            np.testing.assert_allclose(inverse_ground(self.cfg, cam, uv[cam]), world, atol=.001)

    def test_invalid_depth_camera_and_empty_inputs(self):
        for height in (1000, 1100):
            np.testing.assert_array_equal(project_points(self.cfg, [[1., 2.]], height), -10000.)
        self.assertEqual(project_points(self.cfg, []).shape, (6, 0, 2))
        self.assertEqual(inverse_ground(self.cfg, 0, []).shape, (0, 2))
        with self.assertRaises(ValueError):
            inverse_ground(self.cfg, 6, [[100., 50.]])
        with self.assertRaises(ValueError):
            inverse_ground(self.cfg, 0, [[10., np.nan]])
        with self.assertRaises(ValueError):
            projection(dict(self.cfg, cameras=7))
