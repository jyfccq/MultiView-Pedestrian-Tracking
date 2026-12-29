"""Flow analysis with synthetic track tables only. No video, Qt or camera needed."""
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from app.flow_results import FlowData, FlowReport, check_source, density_map, export_flow
from app.single_tracking import Point, export_tracks


def point(key, frame, x, y=50, index=None, seconds=None):
    return Point(key,frame,(max(x-1,0),max(y-10,0),x+1,y+1),(x,y),.93,
                 detection_frame=index,camera_id=0 if index is not None else None,time_s=seconds)


def stop():
    raise InterruptedError("cancelled")


class DensityTests(unittest.TestCase):
    def test_unit_mass_at_corners_edges_and_subpixels(self):
        for x,y in [(0,0),(100,100),(101,101),(50,0),(0,50),(50,101),(101,50),(53.4,52.1)]:
            with self.subTest(x=x,y=y):
                a = density_map([point(1,0,x,y)],101,101)
                self.assertEqual(a.shape,(101,101))
                self.assertEqual(a.dtype,np.float32)
                self.assertTrue(np.isfinite(a).all() and np.all(a>=0))
                self.assertAlmostEqual(float(a.sum()),1.,places=5)
                self.assertEqual(np.unravel_index(a.argmax(),a.shape),
                                 (min(round(y),100),min(round(x),100)))

    def test_multiple_and_coincident_observations_add(self):
        left,center = point(1,0,0,30),point(2,0,41,31)
        both = density_map([left,center,point(3,0,41,31)],80,63)
        self.assertEqual(both.shape,(63,80))
        self.assertAlmostEqual(float(both.sum()),3.,places=5)
        np.testing.assert_allclose(both,density_map([left],80,63)+2*density_map([center],80,63))
        self.assertFalse(density_map([],80,63).any())


class ReportTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)

    def write_run(self, camera=False):
        # ID 1 walks across the zone, ID 2 stays inside and ID 3 stays outside.
        # ID 2 disappearing on the final sample does not constitute an exit.
        self.slots = [0,2,5,8,10,13] if camera else list(range(6))
        self.fps = 25 if camera else 10
        self.times = [0.,.08,.203,.320,.401,.52] if camera else [f/10 for f in self.slots]
        self.meta = dict(source_type="camera" if camera else "file",fps=self.fps,
                         source="capture.mp4" if camera else "fixture.avi",width=101,height=101,
                         frames=6,video_frames=self.slots[-1]+1,imgsz=640,reid=True)
        self.write_meta()
        if camera:
            self.write_samples()
        paths = {}
        for key,coords in [(1,[10,36,50,80,95]),(2,[50]*5),(3,[2]*5)]:
            paths[key] = [point(key,self.slots[i],x,index=i if camera else None,
                                seconds=self.times[i] if camera else None) for i,x in enumerate(coords)]
        export_tracks(self.folder/"tracks.csv",paths,self.fps)

    def write_samples(self):
        with (self.folder/"frames.csv").open("w",encoding="utf-8-sig",newline="") as f:
            out = csv.writer(f)
            out.writerow(["frame_id","video_frame","time_s"])
            for i,(slot,t) in enumerate(zip(self.slots,self.times)):
                out.writerow([i,slot,t])

    def write_meta(self):
        (self.folder/"summary.json").write_text(json.dumps(self.meta),encoding="utf-8")

    def test_zone_changes_counts_but_not_full_image_density(self):
        self.write_run()
        data = FlowData(self.folder)
        self.assertEqual(data.track_count,3)
        report = FlowReport(data)
        self.assertEqual([r.count for r in report.rows],[1,2,2,1,1,0])
        self.assertEqual([r.total for r in report.rows],[3]*5+[0])
        self.assertEqual(report.peak.frame,1)  # earliest tied peak
        self.assertEqual(report.peak.ids,(1,2))
        self.assertAlmostEqual(report.mean,7/6)
        self.assertEqual(report.vertices,[(25.,20.),(75.,20.),(75.,80.),(25.,80.)])
        self.assertEqual(report.event_frames,[1,3])
        self.assertEqual([e.direction for e in report.events],["in","out"])
        self.assertEqual([e.confirmed_frame for e in report.events],[2,4])
        self.assertFalse(report.recent_events(0))
        self.assertEqual(len(report.recent_events(2)),1)
        self.assertEqual(len(report.recent_events(3)),2)
        self.assertFalse(report.recent_events(20))
        alternate = FlowReport(data,((.85,.1),(.99,.1),(.99,.9),(.85,.9)))
        self.assertEqual([r.count for r in alternate.rows],[0,0,0,0,1,0])
        self.assertFalse(alternate.events)
        np.testing.assert_array_equal(report.heat,alternate.heat)
        self.assertFalse(report.current_heat(report.rows[-1]).any())

    def test_held_frames_do_not_duplicate_observations(self):
        self.write_run()
        file_report = FlowReport(FlowData(self.folder))
        self.write_run(camera=True)
        data = FlowData(self.folder)
        self.assertEqual(data.length,14)
        self.assertEqual(data.samples,list(zip(self.slots,self.times)))
        self.assertEqual([data.index(f) for f in range(14)],[0,0,1,1,1,2,2,2,3,3,4,4,4,5])
        report = FlowReport(data)
        self.assertEqual([r.frame for r in report.rows],self.slots)
        self.assertEqual(report.event_frames,[2,8])
        self.assertEqual([e.confirmed_frame for e in report.events],[5,10])
        self.assertEqual(report.peak.time_s,.08)
        self.assertAlmostEqual(report.mean,file_report.mean)
        np.testing.assert_array_equal(report.heat,file_report.heat)

    def test_csv_json_and_numeric_exports(self):
        self.write_run(camera=True)
        originals = {f:f.read_bytes() for f in self.folder.iterdir()}
        out = self.folder/"独立报告"
        out.mkdir()
        report = FlowReport(FlowData(self.folder))
        report.save_tables(out)
        meta = json.loads((out/"flow_summary.json").read_text(encoding="utf-8"))
        self.assertEqual((meta["samples"],meta["video_frames"]),(6,14))
        self.assertEqual((meta["entries"],meta["exits"]),(1,1))
        self.assertEqual((meta["peak"],meta["peak_frame"],meta["peak_s"]),(2,2,.08))
        self.assertEqual((meta["initial"],meta["final"]),(1,0))
        self.assertAlmostEqual(meta["mean_per_sample"],7/6,places=4)
        self.assertEqual(meta["zone"],[list(p) for p in report.zone])
        heat = np.load(out/"heatmap.npy",allow_pickle=False)
        np.testing.assert_array_equal(heat,report.heat)
        x,y = meta["heat_peak_xy"]
        self.assertAlmostEqual(float(heat[y,x]),1.)
        peak = np.load(out/"peak_density.npy",allow_pickle=False)
        self.assertAlmostEqual(float(peak.sum()),3.,places=5)  # all tracks, not only two in region
        with (out/"occupancy.csv").open(encoding="utf-8-sig",newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual([int(r["录像帧"]) for r in rows],self.slots)
        self.assertEqual([float(r["时间_秒"]) for r in rows],self.times)
        self.assertEqual(rows[1]["区域内编号"],"T001 T002")
        self.assertEqual([int(r["已确认进入次数"]) for r in rows],[0,0,1,1,1,1])
        with (out/"events.csv").open(encoding="utf-8-sig",newline="") as f:
            events = list(csv.DictReader(f))
        self.assertEqual([(r["方向"],r["编号"],r["越界帧"],r["确认帧"]) for r in events],
                         [("进入","T001","2","5"),("离开","T001","8","10")])
        self.assertTrue(all(f.read_bytes()==before for f,before in originals.items()))

    def test_source_and_padded_frame_validation(self):
        self.write_run(camera=True)
        data = FlowData(self.folder)
        props = {cv2.CAP_PROP_FPS:25.,cv2.CAP_PROP_FRAME_COUNT:14}
        cap = SimpleNamespace(isOpened=lambda:True,get=props.get,
                              read=lambda:(True,np.zeros((102,102,3),np.uint8)))
        check_source(cap,data)
        self.assertEqual(data.decode(cap).shape,(101,101,3))
        cap.read = lambda:(False,None)
        with self.assertRaises(ValueError):
            data.decode(cap)
        cap.read = lambda:(True,np.zeros((101,103,3),np.uint8))
        with self.assertRaises(ValueError):
            data.decode(cap)
        props[cv2.CAP_PROP_FRAME_COUNT] = 13
        with self.assertRaises(ValueError):
            check_source(cap,data)
        props.update({cv2.CAP_PROP_FRAME_COUNT:14,cv2.CAP_PROP_FPS:30.})
        with self.assertRaises(ValueError):
            check_source(cap,data)
        cap.isOpened = lambda:False
        with self.assertRaises(ValueError):
            check_source(cap,data)

    def test_reject_bad_timeline_missing_tracks_and_bad_metadata(self):
        self.write_run(camera=True)
        self.times[2] = .8
        self.write_samples()
        with self.assertRaises(ValueError):
            FlowData(self.folder)
        self.times[2] = .24
        self.slots[2] = 6   # Valid time, but this conflicts with the saved trajectory.
        self.write_samples()
        with self.assertRaises(ValueError):
            FlowData(self.folder)
        self.write_run(camera=True)
        self.meta["video_frames"] = 17
        self.write_meta()
        with self.assertRaises(ValueError):
            FlowData(self.folder)
        self.write_run()
        export_tracks(self.folder/"tracks.csv",{},10)
        with self.assertRaises(ValueError):
            FlowData(self.folder)
        self.write_run()
        self.meta["fps"] = 0
        self.write_meta()
        with self.assertRaises(ValueError):
            FlowData(self.folder)

    def test_cancellation_does_not_publish_staging_files(self):
        self.write_run(camera=True)
        with self.assertRaises(InterruptedError):
            FlowData(self.folder,check=stop)
        data = FlowData(self.folder)
        with self.assertRaises(InterruptedError):
            FlowReport(data,check=stop)
        report = FlowReport(data)
        source = self.folder/"capture.mp4"
        source.write_bytes(b"synthetic")
        before = set(self.folder.iterdir())
        fake = SimpleNamespace(paint_frame=None,bgr=None)
        with patch.dict("sys.modules",{"app.flow_visual":fake}), patch.object(cv2,"VideoCapture") as capture:
            with self.assertRaises(InterruptedError):
                export_flow(report,source,self.folder,check=stop)
            capture.assert_not_called()
        self.assertEqual(set(self.folder.iterdir()),before)
