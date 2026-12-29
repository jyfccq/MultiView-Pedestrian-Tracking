"""Synthetic single-camera tracking checks. No webcam or model is needed."""
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import cv2
import numpy as np

from app.single_tracking import Detection, Tracker, export_tracks, load_tracks, render_track
from app.single_worker import run, Cancelled

A = np.array([1.,0.])
B = np.array([0.,1.])


def det(x, feature=None):
    return Detection((x,20,x+25,100),.9,feature)


class SequenceTests(unittest.TestCase):
    def test_short_gap_and_exclusive_matches(self):
        t = Tracker(10,False)
        for i, group in enumerate([[det(10),det(100)],[det(90),det(20)],[],[det(40)], [det(50)]]):
            t.step(i,group)
        paths = t.paths()
        self.assertEqual([p.box[0] for p in paths[1]], [10,20,40,50])
        self.assertEqual([p.frame for p in paths[2]], [0,1])
        self.assertEqual(paths[1][2].gap,1)
        self.assertTrue(all(p.similarity is None for path in paths.values() for p in path))
        with self.assertRaises(ValueError):
            t.step(4,[])

    def test_appearance_resolves_similar_positions(self):
        seq = [[det(12,A),det(19,B)],[det(13,B),det(18,A)]]
        for flag in (False,True):
            t = Tracker(10,flag)
            for i, group in enumerate(seq):
                t.step(i,group)
            last = t.paths()[1][-1]
            self.assertEqual(last.box[0],18 if flag else 13)
            self.assertEqual(last.similarity,1. if flag else None)

    def test_recovery_evidence_and_motion_gate(self):
        for enabled,feature,x,expected in [(False,A,20,2),(True,A,20,1),(True,B,20,2),
                                            (True,None,20,2),(True,A,800,2)]:
            t = Tracker(10,enabled)
            t.step(0,[det(10,A)])
            t.step(1,[det(10,A)])
            t.step(10,[det(x,feature)])
            t.step(11,[det(x,feature)])
            self.assertEqual(len(t.paths()),expected)
            if expected==1:
                self.assertEqual([p.gap for p in t.paths()[1]], [0,0,8,0])

    def test_singletons_csv_and_no_future_points(self):
        t = Tracker(10,True)
        t.step(0,[det(5,A)])
        self.assertFalse(t.paths())
        t.step(1,[det(15,A)])
        t.step(2,[det(25,A)])
        with TemporaryDirectory() as tmp:
            export_tracks(Path(tmp)/"tracks.csv",t.paths(),10)
            result = load_tracks(tmp)
            self.assertEqual(result,t.paths())
            frame = np.zeros((144,140,3),np.uint8)
            render_track(frame,result[1],0)
            self.assertTrue(frame.any())
            self.assertFalse(frame[:,70:].any())

    def test_worker_clean_empty_and_cancelled_runs(self):
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            source = base/"input.avi"
            out = cv2.VideoWriter(str(source),cv2.VideoWriter_fourcc(*"MJPG"),10,(160,120))
            self.assertTrue(out.isOpened())
            for _ in range(5):
                out.write(np.zeros((120,160,3),np.uint8))
            out.release()
            summary = dict(frames=5,width=160,height=120,source_type="file",source=source.name,
                           boxes=0,status="completed",fps=10)
            (base/"summary.json").write_text(json.dumps(summary),encoding="utf-8")
            with (base/"detections.csv").open("w",newline="") as stream:
                csv.writer(stream).writerow(["frame_id","class_id","x","y","w","h","confidence"])
            stop = base/".stop"
            stop.touch()
            with self.assertRaises(Cancelled):
                run(source,base,stop,False)
            self.assertFalse((base/"tracked.mp4").exists())
            self.assertEqual(json.loads((base/"summary.json").read_text()),summary)
            from unittest.mock import patch
            with patch("app.single_worker.send"):
                got = run(source,base,base/"unused",True)
            self.assertEqual(got["tracks"],0)
            self.assertEqual(load_tracks(base),{})
            self.assertTrue((base/"tracked.mp4").is_file())
