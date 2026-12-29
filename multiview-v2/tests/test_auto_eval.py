"""Wildtrack localization statistics without opening any camera or UI."""
import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from app.auto_eval import evaluate_locations, position_cm, write_csv
from app.detection_eval import MASK, Evaluation, match_image


class AutoEvalTests(unittest.TestCase):
    def test_ground_grid(self):
        self.assertEqual(position_cm(0), (-300, -900))
        self.assertEqual(position_cm(479), (897.5, -900))
        self.assertEqual(position_cm(480), (-300, -897.5))
        self.assertEqual(position_cm(480 * 1440 - 1), (897.5, 2697.5))
        for value in (-1, 480 * 1440, 3.14, None):
            with self.assertRaises(ValueError):
                position_cm(value)

    def test_reject_other_datasets_and_unsupported_score(self):
        with self.assertRaises(ValueError):
            evaluate_locations({"name": "MultiviewX"})
        with self.assertRaises(ValueError):
            evaluate_locations({"name": "Wildtrack"}, .1)

    @patch("app.auto_eval.evaluate")
    def test_project_real_boxes_pool_and_export(self, evaluate):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = dict(name="Wildtrack", cameras=2, annotation_dir=tmp)
            file = Path(tmp) / "00000000.json"
            file.write_text(json.dumps([
                dict(positionID=0, views=[
                    dict(viewNum=1, xmin=-1, ymin=-1, xmax=-1, ymax=-1),
                    dict(viewNum=0, xmin=-4, ymin=0, xmax=10, ymax=10)]),
                dict(positionID=480, views=[
                    dict(viewNum=0, xmin=20, ymin=0, xmax=30, ymax=10),
                    dict(viewNum=1, xmin=10, ymin=1050, xmax=20, ymax=1090)])
            ]))
            gt0 = [[0, 0, 10, 10], [20, 0, 30, 10]]
            gt1 = [[10, 1050, 20, 1080]]
            yolo = {(0, 0): match_image(gt0, [[20, 0, 28, 9, .8], [1, 0, 9, 10, .5],
                                              [40, 0, 45, 10, .9]]),
                    (0, 1): match_image(gt1, [[11, 1050, 19, 1080, .6]])}
            mask = {(0, 0): match_image(gt0, [[1, 0, 9, 10]], scored=False),
                    (0, 1): match_image(gt1, [], scored=False)}
            evaluate.return_value = Evaluation(cfg, [0], {640: yolo, MASK: mask})
            # Valid errors 0, 50 and 100 cm. The first point falls outside the GT grid.
            points = {(0, 24, 9): (-400, -897.5), (0, 5, 10): (-300, -900),
                      (1, 15, 1080): (-270, -857.5)}
            projector = Mock()
            projector.project.side_effect = lambda *key: points[key]
            rows = evaluate_locations(cfg, projector=projector)
            self.assertEqual(len(rows), 6)
            all_yolo, c1, c2, all_mask, _, empty = rows
            self.assertEqual((all_yolo.matched, all_yolo.valid, all_yolo.excluded), (3, 3, 0))
            self.assertEqual((all_yolo.median_cm, all_yolo.mean_cm, all_yolo.p90_cm), (50, 50, 90))
            self.assertAlmostEqual(all_yolo.within_50cm, 2 / 3)
            self.assertEqual((c1.valid, c2.valid), (2, 1))
            self.assertEqual(all_mask.median_cm, 0)
            self.assertIsNone(empty.median_cm)
            path = Path(tmp) / "results.csv"
            write_csv(path, rows)
            with path.open(encoding="utf-8-sig", newline="") as stream:
                csv_rows = list(csv.DictReader(stream))
            self.assertEqual(csv_rows[3]["检测源"], MASK)
            self.assertEqual(csv_rows[3]["最低置信度"], "")
            self.assertEqual(csv_rows[-1]["中位误差cm"], "")
            points[0, 24, 9] = None
            points[1, 15, 1080] = (float("nan"), 0)
            rows = evaluate_locations(cfg, .6, projector=projector)
            self.assertEqual((rows[0].matched, rows[0].valid, rows[0].excluded), (2, 0, 2))
            self.assertIsNone(rows[0].within_50cm)
            self.assertEqual(rows[3], all_mask)
            yolo[0, 0].gt[0, 3] += 1
            with self.assertRaises(ValueError):
                evaluate_locations(cfg, projector=projector)
