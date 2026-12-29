"""Appearance-assisted tracking, no real weights, labels or cameras required."""
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from app import reid
from app.auto_location import Footpoint
from app.fusion import Group
from app.tracking import export_tracks, track_sequence


def hit(x, label="G1"):
    points = tuple(Footpoint(i, 1, (0, 0), .9, (x, 0), None) for i in (0, 1))
    return Group(points, (x, 0), 0., label)


def run(frames, looks=None):
    grouped = {i*5: groups for i, groups in enumerate(frames)}
    return track_sequence(grouped, grouped, 5, "test", 100, looks=looks)


RED = np.array([1., 0.])
BLUE = np.array([0., 1.])


class ReIDTests(unittest.TestCase):
    def test_appearance_breaks_ambiguous_crossing_but_never_teleports(self):
        frames = [[hit(0, "left"), hit(50, "right")], [hit(5, "left"), hit(45, "right")]]
        looks = {(0, "left"): RED, (0, "right"): BLUE, (5, "left"): BLUE, (5, "right"): RED}
        plain, aided = run(frames), run(frames, looks)
        self.assertFalse(plain.reid)
        self.assertTrue(aided.reid)
        self.assertEqual(plain.paths[1][-1].world, (5, 0))
        self.assertEqual(aided.paths[1][-1].world, (45, 0))
        self.assertEqual(aided.paths[2][-1].world, (5, 0))
        self.assertEqual(run([[hit(0)], [hit(500)]], {(0, "G1"): RED, (5, "G1"): RED}).paths, {})

    def test_recovery_requires_compatible_history_and_nearby_observation(self):
        frames = [[hit(0)], [hit(0)], [], [], [], [hit(0)], [hit(0)]]
        looks = {(5*i, "G1"): RED for i, f in enumerate(frames) if f}
        self.assertEqual(len(run(frames).paths), 2)
        result = run(frames, looks)
        self.assertEqual(len(result.paths), 1)
        self.assertEqual([p.gap for p in result.paths[1]], [0, 0, 3, 0])
        self.assertFalse(result.by_frame[10])
        self.assertIsNone(result.paths[1][0].similarity)
        self.assertAlmostEqual(result.paths[1][2].similarity, 1.)
        for value in (BLUE, None):
            changed = dict(looks)
            for f in (25, 30):
                if value is None:
                    changed.pop((f, "G1"))
                else:
                    changed[f, "G1"] = value
            self.assertEqual(len(run(frames, changed).paths), 2)
        long = frames[:2] + [[]]*6 + frames[-2:]
        self.assertEqual(len(run(long, {(5*i,"G1"): RED for i in range(len(long))}).paths), 2)

    def test_score_precedes_profile_update_and_is_exported(self):
        looks = {(0, "G1"): RED, (5, "G1"): np.array([.8,.6])}
        result = run([[hit(0)], [hit(5)]], looks)
        self.assertAlmostEqual(result.paths[1][1].similarity, .8)
        with TemporaryDirectory() as tmp:
            dst = Path(tmp)/"test.csv"
            export_tracks(dst, result)
            with dst.open(encoding="utf-8-sig",newline="") as stream:
                rows = list(csv.DictReader(stream))
        self.assertEqual([r["历史外观余弦相似度"] for r in rows], ["", "0.80000"])
        self.assertTrue(all(r["跟踪模式"] == "ReID" for r in rows))

    def test_mapped_camera_indices_cache_and_stale_detection(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for i in (1,2):
                (root/f"C{i}").mkdir()
                (root/f"C{i}"/"00000000.png").write_bytes(b"stub")
            cfg = {"image_dir": str(root)}
            det = SimpleNamespace(camera=0, pixel_box=(0, 0, 30, 70))
            obs = {0:[det,det]}
            a = reid._jobs(cfg, obs, (2,1), [0], "test")
            self.assertEqual(a[0], [(0,1,1),(0,1,2)])
            self.assertNotEqual(a[-1], reid._jobs(cfg,obs,(1,2),[0],"test")[-1])
            det.pixel_box = (0,0,40,70)
            self.assertNotEqual(a[-1], reid._jobs(cfg,obs,(2,1),[0],"test")[-1])
            cache = root/"cached.npz"
            vectors = np.zeros((2,reid.DIM), dtype=np.float16)
            reid._write(cache, vectors)
            np.testing.assert_array_equal(reid._read(cache, 2), vectors)
            self.assertIsNone(reid._read(cache, 3))
            cache.write_bytes(b"bad cache")
            self.assertIsNone(reid._read(cache,2))

    def test_fused_normalized_features_and_short_gap_fallback(self):
        groups = {0:[hit(1)], 5:[hit(12)]}
        v = reid.group_features(groups, {(0,0,1): RED,(0,1,1): BLUE})
        np.testing.assert_allclose(v[0,"G1"], [2**-.5]*2)
        self.assertNotIn((5,"G1"),v)
        self.assertIsNone(run(list(groups.values()),v).paths[1][-1].similarity)

    def test_input_color_order_tiny_crops_and_padding(self):
        fake = np.full((60,30,3), (12, 90, 205), np.uint8)
        jobs = [("stub.png", [(0,(-2,-3,30,60)),(1,(2,2,4,6))])]
        def model(inputs):
            self.assertEqual(inputs[0].shape, (32,3,256,128))
            np.testing.assert_array_equal(inputs[0][0,:,10,10], [12,90,205])
            return [np.ones((32,256),np.float32)]
        with patch.object(np,"fromfile",return_value=None), patch.object(reid.cv2,"imdecode",return_value=fake):
            result = reid._extract(jobs,2,model,None,lambda _:None)
        self.assertAlmostEqual(np.linalg.norm(result[0]),1.)
        self.assertFalse(result[1].any())
