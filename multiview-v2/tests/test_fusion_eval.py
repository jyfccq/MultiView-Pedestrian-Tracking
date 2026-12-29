"""Synthetic per-frame association checks. No GUI, camera or dataset required."""
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from app.auto_location import GroundProjector
from app.detection_eval import Evaluation, MASK, match_image
from app.fusion_eval import evaluate_fusion, write_csv


def box(x):
    return [x-2, 80, x+2, 100]


def person(xs):
    views = []
    for cam, x in enumerate(xs):
        rect = [-1] * 4 if x is None else box(x)
        views.append(dict(viewNum=cam, xmin=rect[0], ymin=rect[1], xmax=rect[2], ymax=rect[3]))
    # Both people share one ground cell. Their JSON rows must still be distinct.
    return dict(positionID=400*480+160, views=views)


class FusionEvaluationTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name)
        self.cfg = dict(name="Wildtrack", cameras=4, annotation_dir=folder.name)
        persons = [person([8, 9, 100, 103]), person([None, None, 10, None])]
        (self.path / "00000.json").write_text(json.dumps(persons))
        gt = [[8], [9], [100, 10], [103]]
        pred = [[8], [9], [100, 10], [103, 12]]
        rows = {(0, cam): match_image([box(x) for x in truth], [box(x) for x in detections],
                                      scored=False)
                for cam, (truth, detections) in enumerate(zip(gt, pred))}
        self.data = Evaluation(self.cfg, [0], {MASK: rows})
        self.projector = GroundProjector([np.eye(3)] * 4, 5, 450)

    def run_eval(self, radius):
        with patch("app.fusion_eval.evaluate", return_value=self.data), \
                patch.object(GroundProjector, "from_config", return_value=self.projector):
            return evaluate_fusion(self.cfg, radius)[0]

    def test_unknown_merge_split_and_pure_groups(self):
        # A0,A1,B2,unknown3 share one cluster. A2,A3 form a pure pair.
        row = self.run_eval(5)
        self.assertEqual((row.matched, row.total_pairs, row.unknown_pairs), (5, 7, 3))
        self.assertEqual((row.tp, row.fp, row.fn), (2, 2, 4))
        self.assertEqual((row.precision, row.recall, row.f1), (.5, 1/3, .4))
        self.assertEqual((row.pure_groups, row.median_cm, row.within_50cm), (1, 1.5, 1))
        dest = self.path / "out.csv"
        write_csv(dest, [row])
        with dest.open(encoding="utf-8-sig", newline="") as stream:
            item, = csv.DictReader(stream)
        self.assertEqual(item["最低置信度"], "")
        self.assertEqual(item["可评估预测点对"], "4")
        self.assertEqual(item["真实同人点对"], "6")

    def test_no_pairs(self):
        row = self.run_eval(.5)
        self.assertEqual((row.tp, row.fp, row.fn), (0, 0, 6))
        self.assertEqual((row.precision, row.recall, row.f1), (None, 0., 0.))
        self.assertEqual((row.pure_groups, row.median_cm), (0, None))

    def test_bad_gt_and_invalid_scope(self):
        with self.assertRaises(ValueError):
            evaluate_fusion({"name": "Terrace"})
        with self.assertRaises(ValueError):
            evaluate_fusion(self.cfg, float("nan"))
        self.data.matches[MASK][0, 0].gt[0, 0] += 1
        with self.assertRaisesRegex(ValueError, "标注框顺序"):
            self.run_eval(5)
