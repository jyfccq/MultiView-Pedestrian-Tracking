"""Regression tests for the optional YOLO26s detection comparison."""
import csv
import json
import tempfile
import unittest
from pathlib import Path

from app.detection_eval import (SCORES, SIZES, YOLO26, Counts, comparison_pairs,
                                evaluate, read_predictions)


class ModelComparisonTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root / "C1").mkdir()
        (self.root / "C1/0.png").touch()
        gt = [{"views": [dict(viewNum=0, xmin=0, ymin=0, xmax=10, ymax=10)]}]
        (self.root / "0.json").write_text(json.dumps(gt))
        self.cfg = dict(name="Mock", cameras=1, frame_step=1, evaluation_frames=1,
                        annotation_dir=str(self.root), image_dir=str(self.root), frame_digits=1,
                        image_ext=".png", detection_sources=[], yolo26_eval={})
        for size in SIZES:
            for model in ("yolo11s", "yolo26s"):
                path = self.root / f"{model}_{size}.txt"
                meta = dict(dataset="mock", frames=[0], counts_by_camera={"C1": [1]},
                            boxes=1, model=model+".pt", imgsz=size, conf=.15)
                path.with_suffix(".json").write_text(json.dumps(meta))
                x = 20 if model == "yolo11s" else 0
                path.write_text(f"0 0 {x} 0 10 10 .45 0 0 0\n")
                if model == "yolo11s":
                    self.cfg["detection_sources"].append(
                        dict(kind="yolo", label=f"YOLO {size}", file=str(path)))
                else:
                    self.cfg["yolo26_eval"][size] = str(path)

    def test_detection_only_and_equal_thresholds(self):
        self.assertEqual(tuple(evaluate(self.cfg).matches), SIZES)
        result = evaluate(self.cfg, include_yolo26=True)
        self.assertFalse(result.warning)
        self.assertEqual(len(comparison_pairs(result.matches)), 4)
        for size in SIZES:
            self.assertEqual(result.summary(size, .15), Counts(0, 1, 1))
            self.assertEqual(result.summary(YOLO26[size], .15), Counts(1, 0, 0))
            self.assertEqual(result.summary(YOLO26[size], .50), Counts(0, 0, 1))

    def test_bad_metadata_cannot_relabel_11s_as_26s(self):
        self.cfg["yolo26_eval"][640] = self.cfg["detection_sources"][0]["file"]
        with self.assertRaises(ValueError):
            read_predictions(self.cfg, 640, [0], model="YOLO26s")
        result = evaluate(self.cfg, include_yolo26=True)
        self.assertIn("YOLO26s 640", result.warning)
        self.assertNotIn(YOLO26[640], result.matches)
        self.assertEqual(list(comparison_pairs(result.matches).values()), [(1280, YOLO26[1280]), SIZES])

    def test_missing_files_keep_original_size_comparison(self):
        for path in self.cfg["yolo26_eval"].values():
            Path(path).unlink()
        result = evaluate(self.cfg, include_yolo26=True)
        self.assertEqual(tuple(result.matches), SIZES)
        self.assertEqual(list(comparison_pairs(result.matches).values()), [SIZES])
        self.assertIn("YOLO26s 1280", result.warning)

    def test_csv_preserves_model_and_numeric_size(self):
        result = evaluate(self.cfg, include_yolo26=True)
        report = self.root / "comparison.csv"
        for details in (True, False):
            result.write_csv(report, details=details)
            with report.open(encoding="utf-8-sig") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 4 if details else 4 * 2 * len(SCORES))
            self.assertEqual({(r["检测源"], r["输入尺寸"]) for r in rows},
                             {(f"{model} {size}", str(size))
                              for model in ("YOLO11s", "YOLO26s") for size in SIZES})
