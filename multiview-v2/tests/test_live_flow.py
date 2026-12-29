"""Synthetic records only. Live confirmation must agree with replay of tracks.csv."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from app.flow import analyze, DEFAULT_ZONE
from app.live_tracking import LiveTracks
from app.single_tracking import load_tracks


class LiveFlowTests(unittest.TestCase):
    def test_backfill_focus_and_replay_agree(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            info = {"video_frames":0}
            live = LiveTracks(folder, 0, info)
            live.start(200,120)
            source = np.zeros((120,200,3),np.uint8)
            # Confirm a track first seen outside. Another appears inside and
            # disappears without crossing. Held recording slots are not samples.
            samples, preview = [], []
            try:
                for i,x in enumerate([40,45,51,56,62,64,61,56,50,45,40]):
                    slot = 2*i
                    time = slot/25
                    samples.append((slot,time))
                    boxes = [(x-12,16,x+12,78,.9,0)]
                    if i<6:
                        boxes.append((93,14,118,86,.85,0))
                    if i==3:
                        (folder/"focus.txt").write_text("1", encoding="ascii")
                    live.process(source,boxes,slot,i,time)
                    info["video_frames"] = slot+1
                    live.preview(source)
                    preview.append(live.progress()["zone_counts"])
                    self.assertLessEqual(len(live.flow_points),1)
                    self.assertEqual(len(live.flow.events),0)
                self.assertEqual(live.focus,1)
            finally:
                live.close()
            self.assertIsNone(preview[0])
            self.assertEqual(preview[1]["count"],1)
            self.assertFalse(source.any())
            self.assertFalse(live.flow_points)
            self.assertEqual(DEFAULT_ZONE,info["default_zone"])
            rows,events,_ = analyze(load_tracks(folder),samples,200,120,25)
            self.assertEqual([e.direction for e in events],["in","out"])
            expected = [dict(frame=r.frame,count=r.count,entries=r.entries,
                             exits=r.exits,peak=r.peak) for r in rows]
            self.assertEqual(preview[1:]+[info["default_zone_counts"]],expected)
            self.assertEqual(info["default_zone_counts"]["peak"],2)
            self.assertEqual(info["default_zone_counts"]["exits"],1)
            json.dumps(info)

    def test_unconfirmed_person_does_not_count(self):
        with TemporaryDirectory() as tmp:
            info = {"video_frames":0}
            live = LiveTracks(tmp,1,info)
            live.start(200,120)
            source = np.zeros((120,200,3),np.uint8)
            try:
                live.process(source,[(82,18,112,80,.9,0)],0,0,0.)
                info["video_frames"] = 1
                live.process(source,[],3,1,.12)
            finally:
                live.close()
            self.assertEqual(info["default_zone_counts"],dict(frame=3,count=0,entries=0,exits=0,peak=0))
