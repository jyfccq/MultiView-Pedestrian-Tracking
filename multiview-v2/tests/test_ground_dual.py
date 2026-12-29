"""Synthetic tests of the dual-camera evidence and immutable anchor contracts."""
from collections import defaultdict
from dataclasses import replace
from threading import Event
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from app import ground_dual as d
from app.ground_tracking import Peak, ReIDSample
from app.tracking import TrackResult


def point(frame, key=1, y=500.):
    return ReIDSample(key, frame, Peak((200.+60*frame, y), .9, f"P{key}"),
                      gap=max(0, frame-1))


def sequence(end=2):
    path = [point(0), point(end)]
    frames = tuple(range(end+1))
    return TrackResult("ReID", 50., frames, 1,
                       {f: [p for p in path if p.frame == f] for f in frames},
                       {1: path}, True, "MultiviewX")


class DualRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.cfg = {"name": "MultiviewX"}
        self.tracks = sequence()
        self.gap, = d._gaps(self.tracks)
        self.store = SimpleNamespace(dataset="MultiviewX",
                                     probability=lambda f: np.full((160, 250), .017))
        self.uv = np.array([[100., 200.], [100., 110.], [100., 20.]])
        self.box = (80., 20., 120., 200.)
        self.hits = defaultdict(list)
        self.geometry = {}
        self.visible = {}
        for frame in range(4):
            for cam, model in enumerate((d.PRIMARY, "YOLO26s 1280")):
                crop = d._Crop(cam, self.box, model, .7)
                self.hits[frame, 1].append((crop, np.array([1., 0.])))
                self.geometry[frame, 1, cam] = (self.uv, np.tile([1., 0.], (3, 1)),
                                               np.tile([0., 1.], (3, 1)))
            self.visible[frame, 1] = 3
        self.obs = self.hits, self.geometry, self.visible

    def test_production_uses_real_measurement_but_preserves_old_positions(self):
        with patch.object(d, "_observations", return_value=self.obs):
            dual, changes = d.dual_tracks(self.tracks, self.store, self.cfg)
        self.assertEqual(set(changes), {(1, 1)})
        self.assertIn("YOLO26s 1280", changes[1, 1].evidence)
        self.assertIn("YOLO11s 640", changes[1, 1].evidence)
        self.assertEqual(dual.by_frame[1][0].view_counts, (3, 2, 0))
        self.assertAlmostEqual(dual.by_frame[1][0].group.score, .017)
        self.assertEqual([p.gap for p in dual.paths[1]], [0, 0, 0])
        self.assertEqual(self.tracks.paths[1][1].gap, 1)
        self.assertEqual(self.tracks.by_frame[1], [])
        self.assertEqual(dual.paths[1][-1], replace(self.tracks.paths[1][-1], gap=0))

    def test_same_camera_two_models_is_one_vote(self):
        c, v = self.hits[1, 1][1]
        self.hits[1, 1][1] = replace(c, camera=0), v
        self.assertFalse(d._proposal(self.gap, self.obs, self.store))
        hits = d._camera_hits(self.uv[:, None], [(*self.box, .75)], [(*self.box, .88)], 0)
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0][0], "YOLO26s 1280")

    def test_observed_track_has_priority_over_new_candidate(self):
        uv = np.repeat(self.uv[:, None], 2, axis=1)
        hits = d._camera_hits(uv, [(*self.box, .8)], [(82., 20., 122., 200., .9)], 1)
        self.assertEqual(set(hits), {0})

    def test_requires_helper_in_production(self):
        c, v = self.hits[1, 1][1]
        self.hits[1, 1][1] = replace(c, model=d.PRIMARY), v
        self.assertFalse(d._proposal(self.gap, self.obs, self.store))
        self.assertTrue(d._proposal(self.gap, self.obs, self.store, require_helper=False))

    def test_rejects_incompatible_appearance_and_missing_reference(self):
        for _, v in self.hits[1, 1]:
            v[:] = [0., 1.]
        self.assertFalse(d._proposal(self.gap, self.obs, self.store))
        self.hits[1, 1] = self.hits[0, 1]
        del self.hits[2, 1]
        self.assertFalse(d._proposal(self.gap, self.obs, self.store))

    def test_incomplete_two_frame_gap_is_not_partially_filled(self):
        gap, = d._gaps(sequence(3))
        self.assertEqual(len(d._proposal(gap, self.obs, self.store)), 2)
        self.hits[2, 1] = []
        self.assertFalse(d._proposal(gap, self.obs, self.store))

    def test_high_resolution_backup_needs_cross_model_confirmation(self):
        helper = defaultdict(list)
        c, v = self.hits[1, 1][1]
        self.hits[1, 1][1] = replace(c, model="YOLO11s 1280"), v
        helper[1, 1] = [(replace(c, camera=2), v)]
        self.assertFalse(d._confirmed_backup(self.gap, (helper,), self.obs, self.store))
        helper[1, 1] = [(replace(c, pixel_box=(5., 20., 45., 200.)), v)]
        self.assertFalse(d._confirmed_backup(self.gap, (helper,), self.obs, self.store))
        helper[1, 1] = [(c, v)]
        (p, change), = d._confirmed_backup(self.gap, (helper,), self.obs, self.store)
        self.assertEqual(p.view_counts[1], 2)
        self.assertIn("YOLO26s 1280", change.evidence)
        self.assertIn("YOLO11s 1280", change.evidence)

    def test_reprojection_and_nearby_pedestrian_veto(self):
        with patch.object(d, "_fit", return_value=(300., 500.)):
            self.assertFalse(d._proposal(self.gap, self.obs, self.store))
        self.tracks.by_frame[1].append(point(1, 2, 525.))
        self.assertFalse(list(d._gaps(self.tracks)))
        self.assertFalse(list(d._gaps(sequence(4))))

    def test_collision_between_proposals_resolved_once(self):
        proposal = d._proposal(self.gap, self.obs, self.store)
        p, evidence = proposal[0]
        weak = [(replace(p, track_id=2), replace(evidence, quality=.2))]
        self.tracks.paths[2] = [point(0, 2), point(2, 2)]
        dual, changes = d._merge(self.tracks, [weak, proposal], "test")
        self.assertEqual(list(changes), [(1, 1)])
        self.assertEqual(len(dual.by_frame[1]), 1)

    def test_cancellation_and_wrong_dataset_stop_before_cropping(self):
        stop = Event()
        stop.set()
        with patch.object(d, "_observations") as observations:
            self.assertIsNone(d.dual_tracks(self.tracks, self.store, self.cfg, cancelled=stop))
            with self.assertRaises(ValueError):
                d.dual_tracks(self.tracks, self.store, {"name": "Wildtrack"})
            observations.assert_not_called()
