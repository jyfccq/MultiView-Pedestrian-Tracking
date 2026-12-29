"""Synthetic regression checks for the MultiviewX consistency comparison."""
import csv
from dataclasses import dataclass, replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from app.ground_tracking import Peak, ReIDSample
from app.tracking import TrackResult
from ground_consistency_eval import _goal_met, _index, _verify, evaluate


@dataclass
class Change:
    action: str
    reason: str = "synthetic"
    support: int = 2


def point(k, frame, x=2000., gap=0):
    return ReIDSample(k, frame, Peak((x, 800.), .67, f"P{k}"), gap)


def tracks(*items):
    by_frame = {f: [] for f in range(400)}
    paths = {}
    for p in items:
        by_frame[p.frame].append(p)
        paths.setdefault(p.track_id, []).append(p)
    return TrackResult("test", 50., tuple(by_frame), 1, by_frame, paths, True, "MultiviewX")


class ConsistencyEvaluationTests(unittest.TestCase):
    def test_goal_requires_both_reductions_and_protects_all_other_counts(self):
        delta = dict(fp=-2, fragments=-1, switches=0, relink_switches=0, fn=0)
        self.assertTrue(_goal_met(delta))
        for key in delta:
            self.assertFalse(_goal_met({**delta, key: 0 if delta[key] < 0 else 1}))

    def test_audit_filled_gap_and_removed_false_track_including_label_zero(self):
        old = tracks(point(1, 320), point(2, 321, 1700.), point(1, 322, gap=1))
        new = tracks(point(1, 320), replace(point(1, 321), recovered=True), point(1, 322))
        edits = {(321, 2): Change("remove"), (321, 1): Change("fill")}
        truth = {f: {0: (2000., 800.)} if 320 <= f <= 322 else {} for f in range(400)}
        cfg = {"name": "MultiviewX", "frame_step": 1}
        with TemporaryDirectory() as tmp, patch("ground_consistency_eval.load_track_truth", return_value=truth):
            out = Path(tmp)
            report = evaluate(cfg, old, new, edits, out, .64)
            self.assertEqual(report["preferred_mode"], "consistent")
            self.assertFalse(report["validation"]["goal_met"])
            for field in ("fp", "fn", "fragments"):
                self.assertEqual(report["test"]["delta"][field], -1)
            with (out/"consistency_changes.csv").open(encoding="utf-8-sig") as fp:
                fill, removed = csv.DictReader(fp)
            self.assertEqual((fill["consistent_person_id"], fill["consistent_matched"]), ("0", "1"))
            self.assertEqual((removed["action"], removed["consistent_x_cm"]), ("remove", ""))
            self.assertEqual(fill["support"], "2")
            (out/"adaptive_metrics.json").write_text(json.dumps(report), encoding="utf-8")
            check = evaluate(cfg, old, new, edits, out/"copy", .64, archive=out)
            self.assertTrue(check["archive"]["optimized_csv_byte_identical"])
            (out/"optimized.csv").write_bytes(b"different")
            with self.assertRaisesRegex(ValueError, "CSV"):
                evaluate(cfg, old, new, edits, out/"copy", .64, archive=out)

    def test_unreported_edits_and_new_id(self):
        a = point(1, 2)
        old = tracks(a)
        for new in (tracks(), tracks(point(2, 2)), tracks(replace(a, estimate=(2010., 800.)))):
            with self.assertRaises(ValueError):
                _verify(old, new, {})

    def test_invalid_indexes_gaps_duplicates_and_upper_edge(self):
        p = point(1, 1)
        cases = [tracks(p, point(1, 3)), tracks(p, p), tracks(p, replace(p, track_id=2)),
                 tracks(point(1, 1, 2500.)), tracks(p, point(1, 0)), tracks(p)]
        cases[-1].by_frame[1] = []
        for case in cases:
            with self.assertRaises(ValueError):
                _index(case)
