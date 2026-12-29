"""Toy WILDTRACK ground maps and assignments. No model, GUI or data needed."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from app.ground_eval import FRAMES, baseline, ground_truth, match, metrics, peaks


class GroundEvalTests(unittest.TestCase):
    def test_all_person_rows_preserved(self):
        self.assertEqual(list(FRAMES), list(range(0, 2000, 5)))
        with tempfile.TemporaryDirectory() as directory:
            cfg = dict(name="Wildtrack", annotation_dir=directory, frame_digits=8)
            file = Path(directory) / "00001995.json"
            people = [dict(positionID=i, views=[]) for i in (0, 0, 480 * 1440 - 1)]
            file.write_text(json.dumps(people), encoding="utf-8")
            np.testing.assert_equal(ground_truth(cfg, np.int64(1995)),
                                    [[-300, -900], [-300, -900], [897.5, 2697.5]])
            with self.assertRaises(FileNotFoundError):
                ground_truth(cfg, 5)
            for frame in (1, -5, 2000, 5.5):
                with self.assertRaises(ValueError):
                    ground_truth(cfg, frame)
            for invalid in ({}, [{}], [dict(positionID=-1)]):
                file.write_text(json.dumps(invalid), encoding="utf-8")
                with self.assertRaises(ValueError):
                    ground_truth(cfg, 1995)

    @patch("app.ground_eval.read_predictions")
    @patch("app.ground_eval.GroundProjector.from_config")
    def test_baseline_uses_only_detections_and_calibration(self, factory, read):
        cfg = dict(name="Wildtrack", cameras=2)  # No annotation path.
        factory.return_value.project.side_effect = lambda cam, x, y: (x - 400, y * 4 - 1000)

        def box(x, y):
            return (x - 5, y - 10, x + 5, y, .15)

        shared = [box(100, 25), box(1300, 500), box(600, 925)]
        read.return_value = {(0, 0): shared + [box(500, 500), box(800, 500)],
                             (0, 1): shared + [box(600, 500), box(901, 500)],
                             (5, 0): [box(500, 500), box(501, 500)], (5, 1): []}
        result = baseline(cfg, iter([0, 5]))
        read.assert_called_once_with(cfg, 640, [0, 5], model="YOLO11s")
        # Lower bounds included, upper bounds excluded. Merge at 100 cm, not 101.
        np.testing.assert_equal(result[0], [[-300, -900], [150, 1000]])
        self.assertEqual(result[5].shape, (0, 2))

    def test_cell_centres_edges_nms_and_threshold(self):
        p = np.zeros((360, 120))
        self.assertEqual(peaks(p, 0).shape, (0, 3))
        p[0, 0], p[-1, -1] = .5, .9
        p[3, 4], p[0, 6], p[120, 20] = .49, .45, .39
        np.testing.assert_allclose(peaks(p, .4),
                                   [[895, 2695, .9], [-295, -895, .5], [-235, -895, .45]])
        self.assertEqual(len(peaks(p, .5, nms_cm=0)), 2)
        with self.assertRaises(ValueError):
            peaks(p.T, .5)
        p[3, 3] = np.nan
        with self.assertRaises(ValueError):
            peaks(p, .5)

    def test_local_quadratic_and_flat_plateau(self):
        rows, cols = np.indices((360, 120))
        p = np.maximum(0., .9 - .1 * ((cols - 31.25)**2 + (rows - 103.75)**2))
        p[200:211, 50:61] = .75
        np.testing.assert_allclose(peaks(p, .6),
                                   [[17.5, 142.5, .8875], [255, 1155, .75]])

    def test_maximum_cardinality_before_minimum_distance(self):
        # Choosing the 2 cm edge first would leave only one match.
        pred = [[0, 0, .9], [45, 0, .1]]
        truth = [[2, 0], [-40, 0], [400, 300]]
        self.assertEqual(match(pred, truth), [(0, 1, 40.), (1, 0, 43.)])
        self.assertEqual(match(pred, [[1, 0], [41, 0]]), [(0, 0, 1.), (1, 1, 4.)])
        self.assertEqual(match([[30, 40]], [[0, 0]]), [(0, 0, 50.)])
        self.assertEqual(match([[30, 40]], [[0, 0]], 49), [])
        self.assertEqual(match([], []), [])

    def test_micro_metrics_and_absolute_count_error(self):
        preds = [[[3, 4, .75], [1000, 1000, .8]], [], [[1, 1]]]
        truths = [[[0, 0]], [[1000, 1000]], [[1, 1]]]
        result = metrics(preds, truths)
        self.assertEqual((result["tp"], result["fp"], result["fn"]), (2, 1, 1))
        for key in ("precision", "recall", "f1", "mae"):
            self.assertAlmostEqual(result[key], 2/3)
        self.assertAlmostEqual(result["moda"], 1/3)
        self.assertAlmostEqual(result["mean_cm"], 2.5)
        self.assertEqual(metrics([[]], [[]])["f1"], 0.)
        with self.assertRaises(ValueError):
            metrics(preds, truths[:-1])


if __name__ == "__main__":
    unittest.main()
