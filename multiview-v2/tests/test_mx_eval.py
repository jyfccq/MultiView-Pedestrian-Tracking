"""MultiviewX evaluation must use its own grid, frame spacing and annotation names."""
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from app.ground_spec import spec_for
from app.ground_tracking import Peak, ReIDSample, adaptive_decisions, adaptive_recovery, without_recovery
from app.track_eval import load_track_truth
from app.tracking import TrackResult
from ground_adaptive_eval import _measure, evaluate
from ground_recovery_eval import split_frames
from ground_track_eval import _inside


class MultiviewXEvaluationTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.base = Path(folder.name)
        self.cfg = dict(name="MultiviewX", annotation_dir=folder.name, frame_step=1,
                        frame_digits=4)  # Images use four digits. Annotations use five.

    def write(self, frame, ids):
        people = [dict(personID=i, positionID=200800) for i in ids]
        (self.base/f"{frame:05d}.json").write_text(json.dumps(people), encoding="utf-8")

    def test_annotation_padding_and_duplicate_detection(self):
        self.write(0, [17])
        self.assertEqual(tuple(load_track_truth(self.cfg, [0])[0][17]), (2000., 500.))
        self.write(0, [17, 17])
        with self.assertRaisesRegex(ValueError, "personID"):
            load_track_truth(self.cfg, [0])
        self.write(0, [17])
        self.cfg["evaluation_frames"] = 2
        with self.assertRaisesRegex(ValueError, "缺少"):
            load_track_truth(self.cfg, [0, 1])

    def test_id_metrics_after_a_gap_and_absence(self):
        ids = [1, 2, None, 3, 3, None, 1]
        frames = range(320, 327)
        observed = {}
        for f, k in zip(frames, ids):
            self.write(f, [17] if f != 325 else [])
            observed[f] = [] if k is None else [
                ReIDSample(k, f, Peak((2000.,500.), .2 if f == 323 else .8, "P1"),
                           recovered=f == 323)]
        observed[320].append(ReIDSample(9, 320, Peak((-10.,100.), .8, "P2")))
        truth = load_track_truth(self.cfg, frames)
        metrics, events = _measure(self.cfg, frames, truth, SimpleNamespace(by_frame=observed))
        self.assertEqual((metrics["gt"],metrics["predicted"],metrics["matched"]), (6,5,5))
        self.assertEqual((metrics["switches"],metrics["fragments"],metrics["relink_switches"]),
                         (1,1,1))
        self.assertEqual((metrics["recovered"], metrics["recovered_matched"]), (1,1))
        self.assertEqual(events[321,17][-1], "switch")
        self.assertEqual(events[323,17][-1], "relink_switch")
        self.assertEqual(events[326,17][-1], "start")
        self.assertEqual(metrics["idtp"], 2)
        self.assertAlmostEqual(metrics["idf1"], 4/11)

    def test_split_ranges_and_half_open_bounds(self):
        spec = spec_for("MultiviewX")
        parts = split_frames(spec.frames)
        self.assertEqual(parts["train"], range(280))
        self.assertEqual(parts["validation"], range(280,320))
        self.assertEqual(parts["test"], range(320,400))
        self.assertEqual(split_frames(spec_for("Wildtrack").frames)["test"], range(1600,2000,5))
        for xy in [(0.,0.), (2499.,1599.)]:
            self.assertTrue(_inside(SimpleNamespace(position=xy), spec.bounds))
        for xy in [(-1.,3.), (0.,-1.), (2500.,0.), (0.,1600.)]:
            self.assertFalse(_inside(SimpleNamespace(position=xy), spec.bounds))

    def test_four_way_evaluation_uses_the_correct_sampling_step(self):
        frames = tuple(range(400))
        labels = {f:{} for f in frames}
        by_frame = {f:[] for f in frames}
        path = []
        for f in range(319,322):
            item = ReIDSample(1, f, Peak((500.,500.), .3 if f == 320 else .9, "P1"),
                              recovered=f == 320)
            path.append(item)
            by_frame[f].append(item)
            labels[f][10] = item.world
        result = TrackResult("MultiviewX", 50., frames, 1, by_frame, {1:path}, True, "MultiviewX")
        decisions = adaptive_decisions(result)
        adaptive = adaptive_recovery(result, decisions=decisions)
        with patch("ground_adaptive_eval.load_track_truth", return_value=labels):
            report = evaluate(self.cfg, result, without_recovery(result), result, adaptive,
                              decisions, self.base, .39)
        self.assertEqual(report["settings"]["frame_step"], 1)
        self.assertEqual(report["all"]["strict_reid"]["fragments"], 1)
        self.assertEqual(report["test"]["strict_reid"]["fragments"], 0)
        self.assertEqual(report["test"]["adaptive"]["recovered_matched"], 1)
        self.assertFalse(report["test"]["goal_met"])  # Ties are not improvements.
        self.assertFalse(report["archive"]["available"])
        with (self.base/"adaptive_points.csv").open(encoding="utf-8-sig") as fp:
            row, = csv.DictReader(fp)
        self.assertEqual((row["split"], row["frame"], row["track"]), ("test","320","R001"))
