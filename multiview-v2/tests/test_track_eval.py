"""Small labeled sequences for testing the post-hoc tracking metrics."""
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from app.track_eval import evaluate_tracks


class TrackEvaluationTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name)
        self.cfg = dict(name="Wildtrack", annotation_dir=folder.name, frame_step=5)

    def score(self, truth, predictions):
        for frame, rows in truth.items():
            # Use x values in centimetres, Y = 0 for all the fixtures.
            people = [dict(personID=pid, positionID=360*480+120+int(x/2.5)) for pid, x in rows]
            (self.path/f"{frame:08d}.json").write_text(json.dumps(people), encoding="utf-8")
        by_frame = {f: [SimpleNamespace(track_id=tid, world=(x, 0)) for tid, x in rows]
                    for f, rows in predictions.items()}
        result = SimpleNamespace(frames=list(by_frame), by_frame=by_frame)
        return evaluate_tracks(self.cfg, result)

    def test_switch_gap_unmatched_and_unlabeled(self):
        truth = {f: [(11, 0)] for f in range(0, 25, 5)}
        predictions = {0: [(1, 0)], 5: [(1, 10)], 10: [(2, 20)], 15: [(2, 51)],
                       20: [(3, 50), (4, 500)], 2000: [(7, 0)]}
        r = self.score(truth, predictions)
        self.assertEqual((r.frames, r.gt, r.predicted, r.matched), (5, 5, 6, 4))
        self.assertEqual((r.missed, r.unmatched, r.coverage, r.median_cm), (1, 2, .8, 15))
        self.assertEqual((r.adjacent, r.paired, r.consistent, r.switches), (4, 2, 1, 1))
        self.assertEqual(r.continuity, .5)
        self.assertEqual((r.fragments, r.relink_switches), (1, 1))

    def test_each_recovered_gap_counts_once_and_keeps_last_known_id(self):
        truth = {f: [(11, 0), (12, 300)] for f in range(0, 40, 5)}
        # First person's first and last samples are missed. Two middle
        # gaps end with one ID change. The second person never drops out.
        ids = [None, 0, None, None, 2, None, 2, None]
        predictions = {5*i: [(3, 300)] + ([] if tid is None else [(tid, 0)])
                       for i, tid in enumerate(ids)}
        r = self.score(truth, predictions)
        self.assertEqual((r.fragments, r.relink_switches), (2, 1))
        self.assertEqual((r.adjacent, r.paired, r.consistent, r.switches), (14, 7, 7, 0))

    def test_annotation_breaks_reset_only_affected_people(self):
        truth = {f: [(11, 0), (12, 300)] for f in range(0, 25, 5)}
        truth[10] = [(12, 300)]
        predictions = {0: [(1, 0), (2, 300)], 5: [], 10: [], 15: [], 20: [(3, 0), (4, 300)]}
        r = self.score(truth, predictions)
        self.assertEqual((r.fragments, r.relink_switches), (1, 1))

    def test_missing_sample_resets_pending_gap(self):
        truth = {f: [(11, 0)] for f in (0, 5, 15, 20)}
        r = self.score(truth, {0: [(1, 0)], 5: [], 15: [], 20: [(2, 0)]})
        self.assertEqual((r.fragments, r.relink_switches), (0, 0))

    def test_csv_reports_recovery_separately_from_adjacent_switch(self):
        from app.track_report import write_stats
        r = self.score({f: [(1, 0)] for f in (0, 5, 10)}, {0: [(3, 0)], 5: [], 10: [(4, 0)]})
        path = self.path/"stats.csv"
        write_stats(path, [("YOLO 640", 100, r)])
        with path.open("r", encoding="utf-8-sig", newline="") as stream:
            row = next(csv.DictReader(stream))
        self.assertEqual((row["编号切换"], row["断轨次数"], row["断轨后换号次数"]), ("0", "1", "1"))

    def test_assignment_is_one_to_one_and_prioritizes_coverage(self):
        # The nearest pair alone (40 vs 50) would lose the second valid match.
        r = self.score({0: [(10, 0), (20, 50)]}, {0: [(1, 40), (2, 100)]})
        self.assertEqual((r.matched, r.median_cm), (2, 45))
        self.assertIsNone(r.continuity)

    def test_jump_and_missing_frame(self):
        r = self.score({0: [(1, 0)], 5: [(1, 300)], 15: [(1, 0)]},
                       {0: [(3, 0)], 5: [(3, 300)], 15: [(4, 0)]})
        self.assertEqual((r.jumps, r.adjacent, r.paired, r.continuity), (1, 1, 1, 1.))

    def test_empty_ground_and_duplicates(self):
        r = self.score({0: []}, {0: [(0, 0)]})
        self.assertIsNone(r.coverage)
        self.assertIsNone(r.median_cm)
        self.assertEqual(r.unmatched, 1)
        with self.assertRaises(ValueError):
            self.score({0: [(2, 0), (2, 1)]}, {0: []})
        with self.assertRaises(ValueError):
            self.score({0: [(2, 0)]}, {0: [(1, 50), (1, 100)]})

    def test_missing_labels(self):
        self.cfg["evaluation_frames"] = 2
        with self.assertRaises(ValueError):
            self.score({0: []}, {0: [], 5: []})
