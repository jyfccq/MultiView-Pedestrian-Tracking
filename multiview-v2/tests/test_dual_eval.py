"""Synthetic checks for dual-model gap recovery evaluation."""
import csv
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from app.ground_consistency import Change
from app.ground_tracking import Peak, ReIDSample
from app.tracking import TrackResult
from ground_dual_eval import _goal_met, _verify, evaluate


def point(frame, key=1, x=1100., gap=0, recovered=False):
    return ReIDSample(key, frame, Peak((x, 300.), .6, f"P{key}"), gap, recovered=recovered)


def tracks(*points):
    by_frame = {f: [] for f in range(400)}
    paths = {}
    for p in points:
        by_frame[p.frame].append(p)
        paths.setdefault(p.track_id, []).append(p)
    return TrackResult("synthetic", 50., tuple(by_frame), 1, by_frame, paths, True, "MultiviewX")


class DualEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.old = tracks(point(320), point(322, gap=1))
        self.new = tracks(point(320), point(321, recovered=True), point(322))
        self.added = {(321, 1): Change("fill", "synthetic", "C4 C6", .85, "test")}
        self.cfg = {"name": "MultiviewX", "frame_step": 1}
        self.truth = {f: {0: (1100., 300.)} if 320 <= f <= 322 else {} for f in range(400)}

    def test_goal_requires_both_strict_reductions_and_no_extra_errors(self):
        delta = dict(fn=-2, fragments=-1, fp=0, switches=0, relink_switches=0)
        self.assertTrue(_goal_met(delta))
        for key in delta:
            self.assertFalse(_goal_met({**delta, key: 0 if delta[key] < 0 else 1}))

    def test_only_additions_inside_existing_gaps_are_permitted(self):
        a, b, c = self.new.paths[1]
        for after in (tracks(a, c), tracks(a, b), tracks(replace(a, similarity=.9), b, c),
                      tracks(a, replace(b, recovered=False), c), tracks(a, b, c, point(323, key=2))):
            with self.assertRaises(ValueError):
                _verify(self.old, after, self.added)
        with self.assertRaises(ValueError):
            _verify(self.old, self.new, {})
        with self.assertRaises(ValueError):
            _verify(tracks(a), tracks(a, b), self.added)

    def test_zero_id_and_archive_verification(self):
        with TemporaryDirectory() as tmp, patch("ground_dual_eval.load_track_truth", return_value=self.truth):
            root = Path(tmp)
            report = evaluate(self.cfg, self.old, self.new, self.added, root, .64)
            self.assertEqual(report["preferred_mode"], "dual")
            self.assertEqual(report["test"]["added_matched"], 1)
            self.assertEqual(report["test"]["reassigned"], 0)
            self.assertEqual(report["test"]["delta"]["fn"], -1)
            self.assertEqual(report["test"]["delta"]["fragments"], -1)
            with (root/"dual_changes.csv").open(encoding="utf-8-sig") as fp:
                row, = csv.DictReader(fp)
            self.assertEqual((row["dual_person_id"], row["dual_matched"], row["cameras"]),
                             ("0", "1", "C4 C6"))
            (root/"consistency_metrics.json").write_text(json.dumps(report), encoding="utf-8")
            with self.assertRaises(ValueError):
                evaluate(self.cfg, self.old, self.new, self.added, root, .64, archive=root)
            out = root/"run"
            check = evaluate(self.cfg, self.old, self.new, self.added, out, .64, archive=root)
            self.assertTrue(check["archive"]["consistent_csv_byte_identical"])
            with self.assertRaisesRegex(ValueError, "评估条件"):
                evaluate(self.cfg, self.old, self.new, self.added, out, .65, archive=root)
            (root/"consistent.csv").write_bytes(b"different")
            with self.assertRaisesRegex(ValueError, "CSV"):
                evaluate(self.cfg, self.old, self.new, self.added, out, .64, archive=root)

    def test_test_only_success_does_not_hide_a_training_false_positive(self):
        old = tracks(point(2), point(4, gap=1), point(320, gap=315), point(322, gap=1))
        new = tracks(point(2), point(3, recovered=True), point(4), point(320, gap=315),
                     point(321, recovered=True), point(322))
        additions = {**self.added, (3, 1): self.added[321, 1]}
        with TemporaryDirectory() as tmp, patch("ground_dual_eval.load_track_truth", return_value=self.truth):
            report = evaluate(self.cfg, old, new, additions, Path(tmp), .64)
            self.assertTrue(report["test"]["goal_met"])
            self.assertEqual(report["all"]["added_unmatched"], 1)
            self.assertFalse(report["all"]["goal_met"])
            self.assertEqual(report["preferred_mode"], "consistent")
