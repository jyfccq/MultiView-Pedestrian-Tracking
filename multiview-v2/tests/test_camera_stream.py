"""Hardware-free checks for busy cameras, disconnects and slow inference."""
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
import time
from unittest.mock import patch

import cv2
import numpy as np

from app import video_worker


class CameraTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        out = Path(directory.name)
        self.args = SimpleNamespace(camera=3, backend="dshow", watch_dialog=False,
                                    folder=out, cancel=out/".stop", size=640, conf=.25,
                                    weights=None, packages=None, cpu=True, target="person")
        self.info = dict(frames=0, boxes=0)
        self.released = False

    def run_fake(self, busy=False, disconnect=False):
        case = self
        real = cv2.VideoCapture

        class Camera:
            reads = 0

            def isOpened(self):
                return not busy

            def set(self, *unused):
                return False

            def read(self):
                if disconnect and self.reads >= 1:
                    return False, None
                time.sleep(.016)
                self.reads += 1
                return True, np.zeros((180, 320, 3), np.uint8)

            def release(self):
                case.released = True

        def fake(source, *args):
            if isinstance(source, int):
                self.assertEqual(source, 3)
                return Camera()
            if not isinstance(source, str) or not Path(source).is_file():
                raise AssertionError("Only generated video files may be decoded")
            return real(source)

        class Model:
            calls = 0

            def predict(self, frame, **options):
                self.calls += 1
                if self.calls > 1:
                    time.sleep(.12)
                if self.calls == 4:
                    case.args.cancel.touch()
                return [SimpleNamespace(boxes=SimpleNamespace(
                    data=SimpleNamespace(cpu=lambda: np.empty((0, 6)))))]

        with patch.object(cv2, "VideoCapture", fake), patch.object(video_worker, "send"), \
                patch.object(video_worker, "load_model", return_value=(Model(), "cpu", "test")):
            return video_worker.run(self.args, self.info)

    def test_busy(self):
        with self.assertRaisesRegex(RuntimeError, "无法打开摄像头 3"):
            self.run_fake(busy=True)
        self.assertTrue(self.released)
        self.assertFalse((self.args.folder/"annotated.mp4").exists())

    def test_disconnect(self):
        self.assertEqual(self.run_fake(disconnect=True), "partial")
        self.assertTrue(self.released)
        self.assertEqual(self.info["frames"], 1)
        self.assertIn("断开", self.info["warning"])

    def test_slow_inference(self):
        self.assertEqual(self.run_fake(), "completed")
        self.assertTrue(self.released)
        self.assertGreater(self.info["video_frames"], self.info["frames"])
        with (self.args.folder/"frames.csv").open(encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 3)
        self.assertTrue(all(r["count"] == "0" and r["camera_id"] == "3" for r in rows))
        self.assertEqual(int(rows[-1]["video_frame"]), self.info["video_frames"]-1)
        for r in rows:
            self.assertAlmostEqual(float(r["time_s"]), int(r["video_frame"])/25, delta=.021)

    def test_cancel_before_start(self):
        self.args.cancel.touch()
        self.assertEqual(self.run_fake(), "cancelled")
        self.assertFalse(self.released)
