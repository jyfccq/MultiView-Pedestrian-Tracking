"""No camera access. Exercise live ID assignment, held slots, files and interruption."""
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from app import video_worker
from app.live_tracking import LiveTracks
from app.single_tracking import _stream_assignment, export_tracks, load_tracks


class LiveTrackingTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)
        self.info = dict(frames=0, boxes=0, video_frames=0)

    def test_stream_assignment_matches_reference(self):
        from scipy.optimize import linear_sum_assignment
        rng = np.random.default_rng(1003)
        for n in [1, 3, 9, 30]:
            for m in [1, 3, 12, 25]:
                a = rng.uniform(-.5, 2, (n,m)).round(2)
                a[a > 1.6] = 1e6
                cost = np.column_stack((a, np.full((n,n),1.05)))
                i,j = _stream_assignment(cost)
                r,c = linear_sum_assignment(cost)
                self.assertEqual(len(set(j)),n)
                self.assertAlmostEqual(float(cost[i,j].sum()),float(cost[r,c].sum()))

    def test_focus_and_bounded_history(self):
        live = LiveTracks(self.out, 2, self.info)
        live.start(160,100)
        self.addCleanup(live.close)
        source = np.zeros((100,160,3),np.uint8)
        rows = [(6,12,32,80,.8,0),(92,12,127,80,.8,0)]
        for f in range(150):
            live.process(source,rows,f,f,f/25)
            self.info["video_frames"] += 1
        self.assertFalse(live.tracker.history)
        self.assertTrue(all(len(p)<=76 for p in live.visible.values()))
        original = source.copy()
        live.overlay(original)
        self.assertTrue(original[:,80:].any())
        (self.out/"focus.txt").write_text("1")
        focus = live.preview(original)
        self.assertFalse(focus[:,80:].any())
        self.assertTrue(focus[:,:50].any())
        (self.out/"focus.txt").write_text("999")
        self.assertFalse(live.preview(original).any())
        self.assertTrue(original[:,80:].any())
        (self.out/"focus.txt").write_text("0")
        self.assertIs(live.preview(original),original)
        self.assertFalse(source.any())

    def simulate(self, disconnect=False, fail_reid=False):
        # Slots 1,3,4,... are duplicated in the recording. Only sample 2 misses a person.
        slots = iter([0,2,5,8,10])
        out = self.out
        class Camera:
            def read(self, expected):
                slot = next(slots, None)
                if slot is None:
                    if disconnect:
                        raise RuntimeError("模拟设备断开")
                    return None
                return np.zeros((99,161,3), np.uint8), slot/25, slot
            def close(self):
                (out/"closed").touch()
        class Model:
            calls = -1
            def predict(self, frame, **options):
                rows = [[120,20,145,60,.92,2]]
                if self.calls != 2:
                    rows.append([10,10,35,86,.91,0])
                self.calls += 1
                return [SimpleNamespace(names={0:"person",2:"car"}, boxes=SimpleNamespace(
                    data=SimpleNamespace(cpu=lambda: np.array(rows))))]
        args = SimpleNamespace(camera=4, backend="auto", watch_dialog=False, folder=out,
                               cancel=out/".stop",size=640,conf=.25,weights=None,packages=None,
                               cpu=True,target="all",tracking=True,reid_python="test" if fail_reid else None)
        with patch.object(video_worker, "CameraStream", return_value=Camera()), \
                patch.object(video_worker,"send"), patch("app.live_reid.LiveReID") as model, \
                patch.object(video_worker,"load_model",return_value=(Model(),"cpu","test")):
            model.return_value.describe.side_effect = RuntimeError("模拟推理中断")
            result = video_worker.run(args,self.info)
        self.assertTrue((out/"closed").exists())
        return result

    def test_camera_csv_round_trip_and_clean_recording(self):
        self.assertEqual(self.simulate(),"completed")
        self.assertEqual(self.info["frames"],5)
        self.assertEqual(self.info["video_frames"],11)
        self.assertEqual(self.info["tracks"],1)
        paths = load_tracks(self.out)
        points = paths[1]
        self.assertEqual([p.frame for p in points],[0,2,8,10])
        self.assertEqual([p.detection_frame for p in points],[0,1,3,4])
        self.assertEqual([p.gap for p in points],[0,0,1,0])
        export_tracks(self.out/"one.csv",paths,25)
        self.assertEqual((self.out/"one.csv").read_bytes(), (self.out/"tracks.csv").read_bytes())
        with (self.out/"track_index.csv").open(encoding="utf-8-sig") as stream:
            self.assertEqual(next(csv.DictReader(stream))["missing_frames"],"1")
        for name in ("capture.mp4","annotated.mp4"):
            cap=cv2.VideoCapture(str(self.out/name))
            try:
                for _ in range(11):
                    ok,frame=cap.read()
                    self.assertTrue(ok)
                    self.assertEqual(frame.shape,(100,162,3))
                    self.assertEqual(frame.max()>50,name=="annotated.mp4")
                self.assertFalse(cap.read()[0])
            finally:
                cap.release()

    def test_disconnect_is_replayable(self):
        self.assertEqual(self.simulate(disconnect=True),"partial")
        self.assertEqual(self.info["tracking_status"],"partial")
        self.assertIn("断开",self.info["warning"])
        self.assertEqual(len(load_tracks(self.out)[1]),4)

    def test_reid_fault_preserves_motion_tracks(self):
        self.assertEqual(self.simulate(fail_reid=True),"partial")
        self.assertTrue(self.info["reid_interrupted"])
        self.assertIn("运动跟踪",self.info["warning"])
        self.assertEqual(len(load_tracks(self.out)[1]),4)
