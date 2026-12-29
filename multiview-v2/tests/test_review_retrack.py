"""Read-only comparison tests. No physical camera, GPU or model is required."""
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np

from app import reid
from app.review_retrack import retrack


class RetrackTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.source = self.folder / "capture.mp4"
        self.source.touch()
        self.slots = [0, 2, 5, 8, 10]
        self.meta = dict(source_type="camera", camera_id=2, fps=25, width=81, height=101,
                         frames=5, video_frames=11, boxes=4, reid=True)
        self.progress = []
        with (self.folder/"frames.csv").open("w", newline="") as frames, \
                (self.folder/"detections.csv").open("w", newline="") as boxes:
            f, b = csv.writer(frames), csv.writer(boxes)
            f.writerow(["frame_id","camera_id","time_s","count","video_frame"])
            b.writerow(["frame_id","class_id","x","y","w","h","confidence","video_frame"])
            for i, slot in enumerate(self.slots):
                f.writerow([i,2,slot/25,int(i!=2),slot])
                if i != 2:
                    b.writerow([i,0,10,10,24,56,.95,slot])

    def replay(self, check=lambda: None, **changes):
        return retrack(self.folder, self.source, dict(self.meta, **changes),
                       lambda i,n: self.progress.append((i,n)), check)

    def test_motion_only_does_not_open_video_or_modify_data(self):
        before = {p:p.read_bytes() for p in self.folder.iterdir()}
        with patch("cv2.VideoCapture", side_effect=AssertionError), \
                patch("app.single_worker.send", side_effect=AssertionError):
            path = self.replay()[1]
        self.assertEqual([(p.frame,p.detection_frame,p.gap) for p in path],
                         [(0,0,0),(2,1,0),(8,3,1),(10,4,0)])
        self.assertTrue(all(p.similarity is None and p.camera_id == 2 for p in path))
        self.assertEqual(self.progress, [(i,5) for i in range(6)])
        self.assertEqual(before, {p:p.read_bytes() for p in self.folder.iterdir()})

    def test_motion_file_uses_source_frame_ids(self):
        path = self.replay(source_type="file")[1]
        self.assertEqual([p.frame for p in path], [0,1,3,4])
        self.assertTrue(all(p.detection_frame is None for p in path))

    def test_reid_consumes_one_image_per_real_detection(self):
        # Simulate an odd-size camera. Padding is present only in the saved MP4.
        for source, shape, skips in [("camera",(102,82,3),6),("file",(101,81,3),0)]:
            player = Mock()
            player.read.return_value = True, np.zeros(shape, np.uint8)
            features = np.zeros((4, reid.DIM), np.float32)
            features[:,0] = 1
            with patch("cv2.VideoCapture", return_value=player), \
                    patch.object(reid, "verify_model"), patch.object(reid, "_compile"), \
                    patch.object(reid, "infer_batch", return_value=features) as infer, \
                    patch("app.single_worker.send", side_effect=AssertionError):
                path = self.replay(source_type=source, reid=False)[1]
            self.assertEqual([p.similarity for p in path], [None,1.,1.,1.])
            self.assertEqual(player.read.call_count, 5)
            self.assertEqual(player.grab.call_count, skips)
            self.assertEqual(infer.call_args.args[2], 4)
            player.release.assert_called_once()

    def test_cancel_releases_decoder(self):
        player = Mock()
        player.read.return_value = True, np.zeros((102,82,3), np.uint8)
        def check():
            if player.read.called:
                raise InterruptedError("stop")
        with patch("cv2.VideoCapture", return_value=player), \
                patch.object(reid, "verify_model"), patch.object(reid, "_compile"):
            with self.assertRaises(InterruptedError):
                self.replay(check=check, reid=False)
        player.release.assert_called_once()
        self.assertEqual(player.read.call_count, 1)

    def test_reject_bad_metadata_and_mixed_run(self):
        for change in [dict(video_frames=9),dict(boxes=1),dict(reid_interrupted=True)]:
            with self.assertRaises(ValueError):
                self.replay(**change)
