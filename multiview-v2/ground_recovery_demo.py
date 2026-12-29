"""Compare the archived recovery runs using two audited local ground views."""
import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from app.config_loader import load_config_file
from app.ground_store import GroundStore
from ground_demo import CORAL, INK, LUT, MINT, MUTED, PAPER, RULE, SIZE, label

BLUE = "#82acff"
W, H, SCALE = 544, 246, 2


def disc(d, x, y, radius, color, ring=0):
    box = (x-radius, y-radius, x+radius, y+radius)
    if ring:
        d.ellipse(box, outline=color, width=ring)
    else:
        d.ellipse(box, fill=color)


def mark(d, x, y, kind, scale=1):
    if kind == "truth":
        disc(d, x, y, 11*scale, INK, 2*scale)
    elif kind == "matched":
        disc(d, x, y, 8*scale, PAPER)
        disc(d, x, y, 6*scale, MINT)
    elif kind == "false":
        for k in (1,-1):
            d.line((x-7*scale,y-k*7*scale,x+7*scale,y+k*7*scale),fill=CORAL,width=4*scale)
    else:
        x1 = x - 8*scale
        y1 = y - 8*scale
        d.rectangle((x1, y1, x+8*scale, y+8*scale), outline=MUTED, width=2*scale)


def local_map(prob, truth, origin, history, frame, kind, pixels_per_meter):
    """Rows are world X, columns Y, with the old recovery at the crop centre."""
    w, h = W*SCALE, H*SCALE
    unit = pixels_per_meter*SCALE
    x0, y0 = origin
    xx, yy = np.meshgrid(np.arange(w, dtype='f'), np.arange(h, dtype='f'))
    # Sample the original grid of cell centres without wrapping across map edges.
    col = (((xx-w/2)/unit + y0) * 100 + 895)/10
    row = (((yy-h/2)/unit + x0) * 100 + 295)/10
    heat = cv2.remap(prob.T.copy(), col, row, cv2.INTER_LINEAR)
    rgb = LUT[np.rint(heat*255).astype(np.uint8)] * .68 + np.array([11,20,35])
    rgb[(col < -.5) | (col >= 359.5) | (row < -.5) | (row >= 119.5)] = [8,14,23]
    chart = Image.fromarray(rgb.astype('uint8'))
    draw = ImageDraw.Draw(chart)
    for i in range(-7, 8):
        px = w//2+i*unit//2
        py = h//2+i*unit//2
        draw.line((px,0,px,h), fill="#273e59", width=1)
        draw.line((0,py,w,py), fill="#273e59", width=1)

    def coords(x, y):
        return round(w/2+(y-y0)*unit), round(h/2+(x-x0)*unit)

    # A true gap must also look disconnected after zooming.
    selected = {f: coords(*history[f]) for f in range(frame-20,frame+21,5) if f in history}
    for f, point in selected.items():
        if f-5 in selected:
            draw.line((*selected[f-5],*point), fill=PAPER, width=7*SCALE)
            draw.line((*selected[f-5],*point), fill=BLUE, width=3*SCALE)
    for f, point in selected.items():
        if f != frame:
            disc(draw, *point, 4*SCALE, BLUE)
    for x, y in truth:
        mark(draw, *coords(x/100, y/100), "truth", SCALE)
    mark(draw, w//2, h//2, kind, SCALE)
    return chart.resize((W,H), Image.Resampling.LANCZOS)


def summary(draw, test):
    old, new = test["legacy"], test["optimized"]
    label(draw, 50, 165, "测试段表现", 27, INK, True)
    label(draw, 612, 165, "80 个同步时刻", 19, MUTED, align="r")
    label(draw, 50, 232, "指标", 21, MUTED)
    for x, t, c in [(323,"原版",INK), (472,"优化版",MINT), (612,"变化",MUTED)]:
        label(draw,x,232,t,21,c,True,"r")
    draw.line((50,266,612,266), fill=RULE)
    rows = [("fp","误检"), ("fn","漏检"), ("fragments","断轨"),
            ("switches","相邻换号"), ("relink_switches","重连换号"), ("idf1","身份 F1")]
    for i,(key,title) in enumerate(rows):
        y = 308 + i*67
        a,b = old[key], new[key]
        delta = b-a
        rate = key == "idf1"
        if rate:
            a,b = f"{a:.2%}",f"{b:.2%}"
            change = f"{100*delta:+.2f} pp" if delta else "持平"
        else:
            change = f"{delta:+d}" if delta else "持平"
        color = MUTED if not delta else MINT if ((delta > 0) == rate) else CORAL
        label(draw,50,y,title,22,INK)
        label(draw,323,y,a,25,INK,True,"r")
        label(draw,472,y,b,25,MINT,True,"r")
        label(draw,612,y,change,21,color,True,"r")
        draw.line((50,y+34,612,y+34),fill=RULE)
    label(draw,50,737,"恢复点复核",24,INK,True)
    for x, t, c in [(333,"已匹配标注",MINT),(490,"未匹配",CORAL)]:
        draw.rounded_rectangle((x,729,x+15,744),3,fill=c)
        label(draw,x+24,737,t,18,MUTED)
    maximum = max(old["recovered"], new["recovered"], 1)
    for y, t, method in [(815,"原版",old),(903,"优化版",new)]:
        n,m = method["recovered"], method["recovered_matched"]
        label(draw,50,y,t,20,INK,True)
        draw.rectangle((147,y-11,470,y+11), fill="#223751")
        if m:
            draw.rectangle((147,y-11,147+round(323*m/maximum)-1,y+11),fill=MINT)
        if n>m:
            draw.rectangle((147+round(323*m/maximum),y-11,147+round(323*n/maximum)-1,y+11),fill=CORAL)
        label(draw,612,y,f"{m} / {n}",22,INK,True,"r")
    label(draw,50,970,"数字为匹配数 / 恢复总数。pp 表示百分点。",18,MUTED)


def read_tracks(file):
    tracks = {}
    with file.open(encoding="utf-8-sig") as stream:
        for r in csv.DictReader(stream):
            coords = float(r["跟踪X_m"]),float(r["跟踪Y_m"])
            tracks.setdefault(r["跟踪编号"], {})[int(r["原始帧号"])] = coords
    return tracks


def examples(rows, before):
    """Prefer examples with visible movement immediately on both sides."""
    def rank(r):
        f = int(r["frame"])
        path = before[r["track"]]
        x,y = path[f]
        offsets = [np.hypot(u-x,v-y) for i,(u,v) in path.items()
                   if 0<abs(i-f)<=20 and abs(u-x)<1.4 and abs(v-y)<3.3]
        return (f-5 in path and f+5 in path, sum(min(d,.8) for d in offsets))
    removed = [r for r in rows if r["kept"]=="0"]
    kept = [r for r in rows if r["kept"]=="1"]
    filtered = [r for r in removed if r["legacy_matched"]=="0"]
    correct = [r for r in kept if r["legacy_matched"]==r["optimized_matched"]=="1"]
    # Match the UI walkthrough only when the points meet the stated conditions.
    def choose(group, key, frame):
        return next((r for r in group if r["track"] == key and int(r["frame"]) == frame),
                    max(group, key=rank, default=None))
    return choose(filtered or removed, "R353", 1860), choose(correct or kept, "R363", 1910)


def example(canvas, top, r, store, before, after, removed):
    draw = ImageDraw.Draw(canvas)
    if r is None:
        text = "没有过滤的恢复点" if removed else "没有保留的恢复点"
        label(draw,717,top+185,text,24,MUTED)
        return
    f, track = int(r["frame"]), r["track"]
    old = "matched" if int(r["legacy_matched"]) else "false"
    new = "removed" if removed else ("matched" if int(r["optimized_matched"]) else "false")
    assert (f not in after.get(track, {})) == removed
    if removed:
        title = "过滤了未匹配点" if old == "false" else "过滤了已匹配点"
        accent = MINT if old == "false" else CORAL
    else:
        title = "保留了已匹配点" if new=="matched" else "保留了未匹配点"
        accent = MINT if new=="matched" else CORAL
    label(draw,717,top,title,26,accent,True)
    label(draw,991,top,f"{track}    /    第 {f} 帧",23,INK,True)
    label(draw,1869,top,f"占据概率 {float(r['probability']):.2f}    ·    外观余弦 {float(r['cosine']):.2f}",
          19,MUTED,align="r")
    prob, truth, origin = store.probability(f), store.truth(f), before[track][f]
    # Fit each pair to a common scale, even when the optimized route has holes.
    scale = 260 if all(abs(origin[0]-a)<.42 and abs(origin[1]-b)<.96
                       for t,(a,b) in before[track].items() if abs(t-f)<=20) else 80
    for x, name, kind, data in [(717,"原版",old,before),(1325,"优化版",new,after)]:
        color,text = {"matched":(MINT,"匹配到标注"),"false":(CORAL,"未匹配标注"),
                      "removed":(MUTED,"此点不再输出")}[kind]
        label(draw,x,top+54,name,20,INK,True)
        label(draw,x+W,top+54,text,19,color,align="r")
        chart = local_map(prob,truth,origin,data.get(track,{}),f,kind,scale)
        canvas.paste(chart,(x,top+83))
        draw.rectangle((x,top+83,x+W,top+83+H),outline=RULE)
    label(draw,1293,top+205,"→",32,MUTED,True,"m")
    x,y = origin
    label(draw,717,top+359,f"地面坐标    X {x:.2f} m    Y {y:.2f} m",18,MUTED)
    label(draw,1869,top+359,f"轨迹观测点数    {r['legacy_track_points']}   →   {r['optimized_track_points']}",
          18,MUTED,align="r")


def render(test, rows, store, before, after):
    canvas = Image.new('RGB', SIZE, PAPER)
    d = ImageDraw.Draw(canvas)
    label(d,50,49,"WILDTRACK",31,MINT,True)
    label(d,282,49,"断点恢复对比",31,INK,True)
    label(d,50,96,"同一测试段复测    /    第 1600–1995 帧    /    ReID 已开启",19,MUTED)
    for x,kind,title in [(732,"truth","当帧标注"),(910,"matched","匹配的恢复点"),
                         (1142,"false","误检恢复点"),(1346,"removed","已过滤位置")]:
        mark(d,x,49,kind)
        label(d,x+22,49,title,19,INK)
    d.line((1558,49,1591,49),fill=BLUE,width=4)
    label(d,1607,49,"同编号轨迹",19,INK)
    label(d,717,96,"局部地面图    /    横轴 Y，纵轴 X    ·    网格间距 0.5 m    ·    背景显示当帧占据概率",18,MUTED)
    d.line((50,123,1869,123), fill=RULE)
    d.line((664,145,664,1000),fill=RULE)
    summary(d,test)
    a,b = examples(rows,before)
    example(canvas,176,a,store,before,after,True)
    d.line((717,575,1869,575),fill=RULE)
    example(canvas,619,b,store,before,after,False)
    d.line((50,1013,1869,1013),fill=RULE)
    label(d,50,1045,"每帧在 50 cm 内一对一匹配。误检与漏检统计全部跟踪点，恢复点复核只统计断点处补回的观测。",18,MUTED)
    label(d,1869,1045,"对照图展示前后各 2 秒的轨迹，缺测处断开。",18,MUTED,align="r")
    return canvas


def export(cfg, output):
    test = json.loads((output/"recovery_metrics.json").read_text(encoding="utf-8-sig"))["test"]
    with (output/"recovery_points.csv").open(encoding="utf-8-sig") as stream:
        rows = [r for r in csv.DictReader(stream) if r["split"]=="test"]
    if (len(rows)!=test["legacy"]["recovered"] or
            sum(int(r["kept"]) for r in rows)!=test["optimized"]["recovered"]):
        raise ValueError("恢复点表与汇总不一致")
    before, after = (read_tracks(output/f"{tag}.csv") for tag in ("legacy","optimized"))
    store = GroundStore(cfg)
    render(test,rows,store,before,after).save(output/"recovery_preview.png")
    print(output/"recovery_preview.png", [(r["track"], r["frame"]) if r else None
                                          for r in examples(rows,before)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("datasets.yaml"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config = load_config_file(args.config)["datasets"]["Wildtrack"]
    config.setdefault("ground_dir", str(args.config.resolve().parents[1]/"Wildtrack地面占据"))
    export(config, args.output)
