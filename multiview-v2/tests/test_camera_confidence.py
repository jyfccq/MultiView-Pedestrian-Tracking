"""Temporal holdout, confidence filtering, and paired export for multi-camera replay."""
import csv
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from app.camera_confidence import adaptive_sources, filter_detections, fit_plans, write_report
from app.detection_eval import Counts, Evaluation, MASK, match_image


def fixture():
    frames = [0, 5, 10, 15]
    images = {}
    gt = [[0, 0, 10, 10]]
    for f in frames:
        images[f, 0] = match_image(gt, [[0, 0, 10, 10, .15]])
        images[f, 1] = match_image(gt, [[0, 0, 10, 10, .8], [20, 0, 30, 10, .3]])
    return Evaluation({"name": "Toy", "cameras": 2}, frames, {640: images, MASK: {}})


class CalibrationTest(unittest.TestCase):
    def test_pairs_and_no_mask(self):
        plans = fit_plans(fixture())
        self.assertEqual(list(plans), [640])
        p = plans[640]
        self.assertEqual((p.uniform, p.thresholds), (.15, (.15, .35)))
        self.assertEqual(p.summary(False), Counts(4, 2, 0))
        self.assertEqual(p.summary(True), Counts(4, 0, 0))
        self.assertEqual(p.summary(True, 1), Counts(2, 0, 0))

    def test_late_frames_do_not_influence_fit_or_source_order(self):
        data = fixture()
        rows = data.matches[640]
        data.matches[1280] = dict(rows)
        original = fit_plans(data)
        for f in [10, 15]:
            rows[f, 1] = match_image([[0, 0, 10, 10]], [[0, 0, 10, 10, .15]])
        changed = fit_plans(data)
        self.assertEqual(list(original), list(changed))
        self.assertEqual(original[640].uniform, changed[640].uniform)
        self.assertEqual(original[640].thresholds, changed[640].thresholds)
        self.assertEqual(changed[640].summary(True, 1), Counts(0, 0, 2))
        self.assertEqual(changed[640].summary(False, 1), Counts(2, 0, 0))

    def test_no_calibration_gt_uses_common_threshold(self):
        data = fixture()
        for f in [0, 5]:
            data.matches[640][f, 0] = match_image([], [])
        p = fit_plans(data)[640]
        self.assertEqual((p.uniform, p.thresholds), (.35, (.35, .35)))
        data.frames = [0]
        self.assertFalse(fit_plans(data))

    def test_export_includes_held_out_range_and_counts(self):
        data = fixture()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"scores.csv"
            write_report(path, data, fit_plans(data))
            with path.open(encoding="utf-8-sig") as inp:
                all_rows, c1, c2 = list(csv.DictReader(inp))
            self.assertEqual(all_rows["验证图片数"], "4")
            self.assertEqual(all_rows["校准结束帧"], "5")
            self.assertEqual(c1["验证起始帧"], "10")
            self.assertEqual(c2["相机阈值"], "0.35")
            self.assertEqual(c2["统一FP"], "2")
            self.assertEqual(c2["自适应FP"], "0")
            self.assertAlmostEqual(float(all_rows["F1变化(百分点)"]), 20.0)


class ReplayTest(unittest.TestCase):
    def test_inclusive_per_camera_filter_and_changed_source(self):
        data = np.zeros((5, 10))
        data[:, 1] = [1, 0, 1, 0, 1]
        data[:, 6] = [.34, .15, .35, .8, .7]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"boxes.txt"
            np.savetxt(path, data)
            p = {"thresholds": [.15, .35], "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
            filtered = filter_detections(path, data, p)
            np.testing.assert_array_equal(filtered, data[1:])
            broken = data.copy()
            broken[0, 1] = -1
            with self.assertRaises(ValueError):
                filter_detections(path, broken, p)
            path.write_text("different source")
            with self.assertRaisesRegex(ValueError, "重新校准"):
                filter_detections(path, data, p)

    def test_only_known_cameras_and_configured_models(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            cfg = dict(name="Toy", cameras=2, evaluation_frames=4, frame_step=5, yolo26_eval={640:"a.txt"})
            example = dict(thresholds=[.15,.35], uniform=.25, sha256="a"*64)
            models = {"YOLO26s 640": example,"YOLO26s 1280": example}
            (folder/"profiles.json").write_text(json.dumps({"Toy":dict(cameras=2,fit_frames=[0,5],models=models)}))
            self.assertEqual(len(adaptive_sources(cfg, folder)), 1)
            self.assertFalse(adaptive_sources(dict(cfg, frame_step=1), folder))
            self.assertFalse(adaptive_sources(dict(cfg, cameras=3), folder))
            self.assertFalse(adaptive_sources(dict(cfg, name="Other"), folder))
            self.assertFalse(adaptive_sources({}, folder))
