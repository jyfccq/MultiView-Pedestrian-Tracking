"""Run with python -m unittest discover -s tests from multiview-v2."""
import csv
import json
import tempfile
import unittest
from pathlib import Path

from app.detection_eval import (MASK, Counts, Evaluation, has_mask, match_image,
                                read_gt, read_mask_predictions, read_predictions)


class DetectionTests(unittest.TestCase):
    def test_unscored_preserves_file_order_and_ignores_cutoff(self):
        row = match_image([[0, 0, 10, 10]], [[0, 0, 5, 10], [0, 0, 10, 10]], scored=False)
        self.assertEqual(row.assigned.tolist(), [0, -1])
        self.assertEqual(row.counts(.15), Counts(1, 1, 0))
        self.assertEqual(row.counts(.75), row.counts(.15))
        self.assertEqual([len(a) for a in row.visible(.75)], [1, 1, 0])
        self.assertEqual(match_image([], [], scored=False).counts(None), Counts(0, 0, 0))

    def test_mask_remap_geometry_and_coverage(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "legacy.txt"
            cfg = dict(detection_file=str(path), cameras=2, detection_remap=[1, 0],
                       detection_format="terrace", detection_sources=[dict(kind="mask", label=MASK)])
            self.assertTrue(has_mask(cfg))
            self.assertFalse(has_mask(dict(cfg, detection_format="multiviewx_json")))
            self.assertFalse(has_mask(dict(cfg, detection_sources=[dict(kind="mask", label="GT")])))
            lines = ["5 0 3 5 10 20 6 -240 8 5", "0 1 8 7 6 5 -2 100 11 7",
                     "0 0 3 4 5 6 125 -89 5 4"]
            path.write_text("\n".join(lines))
            groups = read_mask_predictions(cfg, [0])
            self.assertEqual(groups, {(0, 0): [(8, 7, 14, 12)], (0, 1): [(3, 4, 8, 10)]})
            with self.assertRaises(ValueError):
                read_mask_predictions(cfg, [0, 5])
            with self.assertRaises(ValueError):
                read_mask_predictions(dict(cfg, detection_remap=[0, 0]), [0])
            path.write_text("\n".join(lines + ["0 2 3 4 5 6 1 1 1 1"]))
            with self.assertRaises(ValueError):
                read_mask_predictions(cfg, [0])

    def test_export_mask_has_no_invented_score_or_input_size(self):
        row = match_image([[1, 2, 3, 4]], [[1, 2, 3, 4]], scored=False)
        result = Evaluation(dict(name="Mock", cameras=1), [0], {MASK: {(0, 0): row}})
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "test.csv"
            for details in (False, True):
                result.write_csv(path, details=details)
                with path.open(encoding="utf-8-sig", newline="") as stream:
                    rows = list(csv.DictReader(stream))
                self.assertEqual(len(rows), 1 if details else 2)
                for r in rows:
                    self.assertEqual(r["检测源"], MASK)
                    self.assertEqual((r["最低置信度"], r["输入尺寸"]), ("", ""))
                    self.assertEqual(r["TP"], "1")

    def test_threshold_and_duplicates(self):
        row = match_image([[0, 0, 10, 10]],
                          [[0, 0, 10, 10, .15], [0, 0, 5, 10, .5]])
        self.assertEqual(row.assigned.tolist(), [0, -1])  # exactly .50 IoU is sufficient
        self.assertEqual(row.counts(.15), Counts(1, 1, 0))
        self.assertEqual(row.counts(.5), Counts(1, 0, 0))
        self.assertEqual(row.counts(.65), Counts(0, 0, 1))
        self.assertEqual([len(a) for a in row.visible(.65)], [0, 0, 1])
        self.assertEqual(match_image([[0,0,10,10]], [[0,0,4.99,10,.8]]).counts(.15),
                         Counts(0, 1, 1))

    def test_second_best_unoccupied(self):
        row = match_image([[0,0,10,10], [2,0,12,10]],
                          [[0,0,10,10,.8],[.5,0,10.5,10,.8]])
        self.assertEqual(row.assigned.tolist(), [0,1])
        self.assertEqual(row.counts(.15).metrics, (1.,1.,1.))

    def test_empty(self):
        self.assertEqual(match_image([], []).counts(.15).metrics, (None,None,None))
        self.assertEqual(match_image([], [[0,0,1,1,.5]]).counts(.15), Counts(0,1,0))
        self.assertEqual(match_image([[0,0,1,1]], []).counts(.15), Counts(0,0,1))

    def test_gt_clipping_and_visibility(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"00000.json"
            path.write_text(json.dumps([{"views":[
                dict(viewNum=1,xmin=-1,ymin=-1,xmax=-1,ymax=-1),
                dict(viewNum=0,xmin=-1,ymin=50,xmax=100,ymax=1200)]}]))
            gt = read_gt(path,2)
            self.assertEqual(gt[0].tolist(), [[0,50,100,1080]])
            self.assertEqual(len(gt[1]), 0)

    def test_prediction_integrity(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"x.txt"
            path.write_text("0 0 1.25 10 10 10 .15 0 6.25 10\n")
            cfg = dict(name="Mock",cameras=1, detection_sources=[
                dict(label="YOLO 640",kind="yolo",file=str(path))])
            meta = dict(dataset="mock",imgsz=640,conf=.15,model="yolo11s.pt",boxes=1,
                        frames=[0,5],counts_by_camera={"C1":[1,0]})
            path.with_suffix(".json").write_text(json.dumps(meta))
            groups = read_predictions(cfg,640,[0,5])
            self.assertEqual(groups[0,0][0], (1.25,10.,11.25,20.,.15))
            self.assertEqual(groups[5,0], [])
            with self.assertRaises(ValueError):
                read_predictions(cfg,640,[0,5,10])
            meta['counts_by_camera']['C1'] = [0,1]
            path.with_suffix(".json").write_text(json.dumps(meta))
            with self.assertRaises(ValueError):
                read_predictions(cfg,640,[0,5])
