"""Read an existing run and export a separate, replayable area analysis."""
from bisect import bisect_right
from collections import defaultdict
import csv
from datetime import datetime
import json
from math import isfinite
from pathlib import Path
import tempfile
from uuid import uuid4

import cv2
import numpy as np

from .flow import DEFAULT_ZONE, FlowCounter, validate_zone
from .single_tracking import load_tracks


class FlowData:
    def __init__(self, folder, check=lambda:None):
        self.folder = Path(folder)
        meta = json.loads((self.folder/"summary.json").read_text(encoding="utf-8-sig"))
        self.camera = meta.get("source_type") == "camera"
        self.fps = float(meta["fps"])
        self.width, self.height = int(meta["width"]), int(meta["height"])
        self.length = int(meta["video_frames"] if self.camera else meta["frames"])
        if not isfinite(self.fps) or self.fps <= 0 or min(self.width,self.height,self.length)<1:
            raise ValueError("录像尺寸、时长或帧率无效。")
        self.meta = meta
        self.samples = []
        if self.camera:
            with (self.folder/"frames.csv").open(encoding="utf-8-sig",newline="") as stream:
                for i,r in enumerate(csv.DictReader(stream)):
                    if i%500 == 0:
                        check()
                    slot, t = int(r["video_frame"]),float(r["time_s"])
                    if (int(r["frame_id"])!=i or not isfinite(t) or abs(t*self.fps-slot)>.501 or
                            (i and slot<=self.samples[-1][0])):
                        raise ValueError("录像和检测帧号不一致。")
                    self.samples.append((slot,t))
            if (not self.samples or len(self.samples)!=int(meta["frames"]) or
                    self.samples[0][0]!=0 or self.samples[-1][0]!=self.length-1):
                raise ValueError("请检查摄像头录像的 frames.csv。")
        else:
            self.samples = [(n,n/self.fps) for n in range(self.length)]
        self.slots = [f for f,_ in self.samples]
        self.points = defaultdict(list)
        check()
        paths = load_tracks(self.folder)
        if not paths:
            raise ValueError("当前结果没有确认的行人轨迹。")
        for pts in paths.values():
            check()
            for p in pts:
                if p.frame>=self.length or (self.camera and (p.detection_frame is None or
                        p.detection_frame>=len(self.slots) or self.slots[p.detection_frame]!=p.frame)):
                    raise ValueError("录像帧号和轨迹表不一致。")
                self.points[p.frame].append(p)
        self.track_count = len(paths)

    def index(self, frame):
        return max(0,bisect_right(self.slots,frame)-1)

    def decode(self, cap):
        ok,image = cap.read()
        expected = (self.height+self.height%2,self.width+self.width%2) if self.camera else (self.height,self.width)
        if not ok or image.shape[:2]!=expected:
            raise ValueError("原片无法解码，或与轨迹表的画面尺寸不同。")
        return image[:self.height,:self.width]


def density_map(points, width, height):
    """Each foot contributes unit mass, including crops cut by an image edge."""
    image = np.zeros((height,width),np.float32)
    sigma = max(2.,.028*min(width,height))
    radius = int(np.ceil(3*sigma))
    for p in points:
        x,y = p.foot
        left,right = max(0,int(x)-radius),min(width,int(x)+radius+1)
        top,bottom = max(0,int(y)-radius),min(height,int(y)+radius+1)
        xx = np.arange(left,right,dtype=np.float32)-x
        yy = np.arange(top,bottom,dtype=np.float32)-y
        kernel = np.exp(-.5*(xx[None,:]**2+yy[:,None]**2)/(sigma*sigma))
        image[top:bottom,left:right] += kernel/kernel.sum()
    return image


class FlowReport:
    def __init__(self, data, zone=DEFAULT_ZONE, check=lambda:None):
        self.data = data
        self.zone = validate_zone(zone)
        counter = FlowCounter(data.width,data.height,data.fps,self.zone)
        self.rows = []
        for i,(slot,t) in enumerate(data.samples):
            if i%40==0:
                check()
            self.rows.append(counter.step(slot,t,data.points.get(slot,())))
        check()
        self.events = sorted(counter.events,key=lambda e:(e.frame,e.track_id))
        self.event_frames = [e.frame for e in self.events]
        self.heat = counter.heatmap()
        self.peak = max(self.rows,key=lambda r:r.count)
        self.mean = sum(r.count for r in self.rows)/len(self.rows)
        self.vertices = [(x*(data.width-1),y*(data.height-1)) for x,y in self.zone]

    def current_heat(self,row):
        data = self.data
        return density_map(data.points.get(row.frame,()),data.width,data.height)

    def recent_events(self, frame):
        a = bisect_right(self.event_frames,frame-round(.85*self.data.fps))
        return self.events[a:bisect_right(self.event_frames,frame)]

    def save_tables(self, folder):
        data = self.data
        last = self.rows[-1]
        y,x = np.unravel_index(self.heat.argmax(),self.heat.shape)
        summary = dict(source=data.meta.get("source"),imgsz=data.meta.get("imgsz"),reid=data.meta.get("reid"),
                       width=data.width,height=data.height,fps=data.fps,video_frames=data.length,
                       samples=len(self.rows),peak=self.peak.count,peak_frame=self.peak.frame,
                       peak_s=self.peak.time_s,mean_per_sample=round(self.mean,4),initial=self.rows[0].count,
                       final=last.count,entries=last.entries,exits=last.exits,
                       zone=self.zone,coordinates="normalized_image_xy",
                       heat_peak_xy=[int(x),int(y)] if self.heat.max()>0 else None,
                       heat_scope="full image, confirmed foot observations, relative scale")
        (folder/"flow_summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding="utf-8")
        np.save(folder/"peak_density.npy",self.current_heat(self.peak),allow_pickle=False)
        np.save(folder/"heatmap.npy",self.heat,allow_pickle=False)
        with (folder/"occupancy.csv").open("x",newline="",encoding="utf-8-sig") as f:
            out = csv.writer(f)
            out.writerow(["录像帧","时间_秒","区域人数","画面跟踪人数","已确认进入次数","已确认离开次数","区域内编号"])
            for r in self.rows:
                out.writerow([r.frame,f"{r.time_s:.6f}",r.count,r.total,r.entries,r.exits,
                              " ".join(f"T{k:03d}" for k in r.ids)])
        with (folder/"events.csv").open("x",newline="",encoding="utf-8-sig") as f:
            out = csv.writer(f)
            out.writerow(["事件","越界帧","时间_秒","编号","方向","边界交点_x","边界交点_y","确认帧"])
            for i,e in enumerate(self.events):
                out.writerow([i+1,e.frame,f"{e.time_s:.6f}",f"T{e.track_id:03d}",
                              "进入" if e.direction=="in" else "离开",f"{e.x:.2f}",f"{e.y:.2f}",e.confirmed_frame])


def check_source(cap, data):
    if not cap.isOpened():
        raise ValueError("无法打开跟踪用的原片。")
    fps = cap.get(cv2.CAP_PROP_FPS)
    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if (fps>0 and abs(fps-data.fps)>.1) or (count>0 and count<data.length):
        raise ValueError("录像时长或帧率与跟踪结果不一致。")


def export_flow(report, source, parent, video=False, check=lambda:None, progress=lambda _:None):
    """Publish only complete exports. The detection run and the original stay untouched."""
    from .flow_visual import paint_frame, bgr
    data = report.data
    suffix = datetime.now().strftime("%Y%m%d_%H%M%S_")+uuid4().hex[:6]
    out = Path(parent)/("人流统计_"+suffix)
    if not Path(source).is_file():
        raise ValueError("请先找到跟踪用的原片。")
    with tempfile.TemporaryDirectory(prefix=".flow_",dir=parent) as work:
        stage = Path(work)/"export"
        stage.mkdir()
        report.save_tables(stage)
        check()
        cap = cv2.VideoCapture(str(source))
        writer = None
        try:
            check_source(cap,data)
            if video:
                file = stage/"flow.mp4"
                size = (data.width+data.width%2,data.height+data.height%2)
                writer = cv2.VideoWriter(str(file),cv2.VideoWriter_fourcc(*"mp4v"),data.fps,size)
                if not writer.isOpened():
                    raise OSError("无法创建统计视频，请检查编码器和目录。")
            frames = range(data.length) if video else [report.peak.frame]
            last = -1
            for frame in frames:
                check()
                if not video and frame and not cap.set(cv2.CAP_PROP_POS_FRAMES,frame):
                    raise ValueError("视频无法跳转到峰值帧。")
                image = data.decode(cap)
                painted = paint_frame(image,report,frame,"tracks",hud=True)
                if frame==report.peak.frame:
                    for mode,name in [("tracks","peak"),("current","peak_heat"),("all","heatmap")]:
                        picture = painted if mode=="tracks" else paint_frame(image,report,frame,mode,hud=True)
                        if not picture.save(str(stage/(name+".png"))):
                            raise OSError("图片保存失败，请检查磁盘空间。")
                if writer is not None:
                    output = bgr(painted)
                    if data.width%2 or data.height%2:
                        output = cv2.copyMakeBorder(output,0,data.height%2,0,data.width%2,cv2.BORDER_REPLICATE)
                    writer.write(output)
                    percent = int((frame+1)*100/data.length)
                    if last!=percent:
                        progress(percent)
                        last = percent
        finally:
            cap.release()
            if writer is not None:
                writer.release()
        check()
        if video:
            test = cv2.VideoCapture(str(file))
            try:
                if not test.read()[0] or int(test.get(cv2.CAP_PROP_FRAME_COUNT))!=data.length:
                    raise OSError("统计录像不完整，请检查保存目录和磁盘空间。")
            finally:
                test.release()
        check()
        stage.rename(out)
    return out
