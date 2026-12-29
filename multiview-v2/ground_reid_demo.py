"""Compare two trackers on the same WILDTRACK occupancy observations."""
import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from app.config_loader import load_config_file
from app.ground_geometry import project_points
from app.ground_store import GroundStore
from app.ground_tracking import build_tracks
from ground_demo import AMBER, CORAL, INK, MINT, MUTED, PAPER, RULE, SIZE, label
from ground_track_demo import LEFT, WIDTH, SCALE, camera_panel, dot, grid, highlight, point, put_grid, tag


G_COLORS = ("#8fb6ff", "#ff9084", "#e5a1fa", "#ffe093", "#a1e2ae")
MISSING = "#3c5068"
RECOVERED = "#dfa0ff"


def align(motion, reid, key, event, half=12):
    """Compare by original peak coordinates, never by smoothed positions or truth."""
    if key not in reid.paths:
        raise ValueError(f"没有轨迹 R{key:03d}")
    path = reid.paths[key]
    if event not in reid.frames or not path[0].frame <= event <= path[-1].frame:
        raise ValueError("事件帧必须位于选定轨迹首末帧之间")
    index = reid.frames.index(event)
    frames = [f for f in reid.frames[max(0, index-half):index+half+1]
              if path[0].frame <= f <= path[-1].frame]
    observations = {s.frame: s for s in path}
    former, selected = {}, {}
    for f in frames:
        r = observations.get(f)
        selected[f] = r
        former[f] = (next((s for s in motion.by_frame[f] if s.world == r.world), None)
                     if r else None)
    return frames, former, selected


def sequence(series):
    names = []
    for sample in series.values():
        if sample is not None and (not names or names[-1] != sample.label):
            names.append(sample.label)
    return names


def band(draw, series, colors, frame, event, top):
    left = LEFT + 75
    width = (WIDTH-150)/len(series)
    label(draw, LEFT, top+8, min(series), 17, MUTED)
    label(draw, LEFT+WIDTH, top+8, max(series), 17, MUTED, align="r")
    for i, (f, sample) in enumerate(series.items()):
        x1, x2 = round(left+i*width), round(left+(i+1)*width)-3
        color = colors[sample.label] if sample else MISSING
        if getattr(sample, "recovered", False):
            color = RECOVERED
        draw.rounded_rectangle((x1, top, x2, top+15), 3, fill=color)
        if f == frame:
            draw.rounded_rectangle((x1-1, top-3, x2+1, top+18), 3, outline=INK, width=2)
        if f == event:
            mid = (x1+x2)//2
            draw.polygon([(mid-7, top+28), (mid+7, top+28), (mid, top+20)], fill=AMBER)


def panel(canvas, top, series, frame, event, probability, enabled):
    draw = ImageDraw.Draw(canvas)
    names = sequence(series)
    colors = {name: MINT if enabled else G_COLORS[i % len(G_COLORS)]
              for i, name in enumerate(dict.fromkeys(names))}
    current = series[frame]
    title = "开启 ReID    /    运动与外观" if enabled else "关闭 ReID    /    仅运动"
    label(draw, LEFT, top-79, title, 27, MINT if enabled else INK, True)
    status = current.label if current else ("缺测" if enabled else "无对应观测")
    if current and getattr(current, "recovered", False):
        status += "   低阈值恢复"
    label(draw, LEFT+WIDTH, top-79, "当前编号    " + status, 23,
          colors[current.label] if current else MUTED, True, "r")
    if not names:
        label(draw, LEFT, top-33, "片段内没有对应轨迹", 18, MUTED)
    else:
        short = names if len(names) <= 5 else names[:3] + ["…", names[-1]]
        for i, name in enumerate(short):
            x = LEFT+i*102
            if i:
                label(draw, x-26, top-33, "→", 18, MUTED)
            label(draw, x, top-33, name, 20, colors.get(name, MUTED), True)
    label(draw, LEFT+WIDTH, top-33, "横轴 Y、纵轴 X，单位为米", 17, MUTED, align="r")
    chart = grid(probability)
    plot = ImageDraw.Draw(chart)
    prev = None
    for sample in series.values():
        if sample:
            color = colors[sample.label]
            if (prev and sample.track_id == prev.track_id and not sample.gap
                    and sample.frame == prev.frame+5):
                plot.line((*point(prev), *point(sample)), fill=PAPER, width=7*SCALE)
                plot.line((*point(prev), *point(sample)), fill=color, width=4*SCALE)
        prev = sample
    for sample in series.values():
        if sample:
            color = RECOVERED if getattr(sample, "recovered", False) else colors[sample.label]
            dot(plot, sample, color, 5 if sample.frame <= frame else 4)
    if current:
        highlight(plot, *point(current), 11*SCALE, SCALE)
        tag(plot, current, [current])
    put_grid(canvas, chart, top)
    band(draw, series, colors, frame, event, top+357)


def render(store, frame, event, path, motion, reid, pixels):
    canvas = Image.new("RGB", SIZE, PAPER)
    draw = ImageDraw.Draw(canvas)
    label(draw, 44, 44, "WILDTRACK", 31, MINT, True)
    label(draw, 284, 44, "行人重识别对比", 31, INK, True)
    label(draw, 44, 90, "7 路同步画面    /    黄圈为同一地面峰值的投影", 19, MUTED)
    label(draw, 820, 74, f"原始帧   {frame}", 25, INK, True, "r")
    draw.line((854, 40, 854, 1040), fill=RULE)
    current = reid[frame]
    with Image.open(store.root/"thumbnails"/f"{frame:08d}.jpg") as sheet:
        camera_panel(canvas, sheet.convert("RGB"), pixels, path, current)
    # Event context occupies the eighth tile next to the seven cameras.
    draw.rectangle((436, 802, 819, 1017), fill="#182b43")
    label(draw, 458, 837, path[0].label, 29, MINT, True)
    label(draw, 797, 838, f"对比   {max(min(reid),event-5)} → {event} 帧", 20, AMBER, True, "r")
    draw.line((458, 871, 797, 871), fill="#37506c")
    g = motion[frame]
    cosine = "—" if not current or current.similarity is None else f"{current.similarity:.3f}"
    for y, key, value in ((899, "对应运动编号", g.label if g else "—"),
                          (941, "外观余弦相似度", cosine),
                          (983, "片段位置", f"{list(reid).index(frame)+1} / {len(reid)} 帧")):
        label(draw, 458, y, key, 19, MUTED)
        label(draw, 797, y, value, 20, INK, True, "r")
    label(draw, 44, 1047, "按同帧同一峰值对照编号，地图展示平滑轨迹。相机画面可能存在遮挡。", 17, MUTED)
    probability = store.probability(frame)
    panel(canvas, 119, motion, frame, event, probability, False)
    draw.line((LEFT, 520, LEFT+WIDTH, 520), fill=RULE)
    panel(canvas, 639, reid, frame, event, probability, True)
    label(draw, LEFT, 1052, "每格 0.5 秒    ·    白框为当前帧    ·    黄标为对比帧    ·    灰色表示无对应观测", 17, MUTED)
    label(draw, 1864, 1052, "紫色为低阈值恢复", 17, RECOVERED, align="r")
    return canvas


def export(cfg, output, key, event):
    store = GroundStore(cfg)
    motion = build_tracks(store)
    reid = build_tracks(store, reid_config=cfg)
    frames, former, selected = align(motion, reid, key, event)
    path = reid.paths[key]
    observations = [p for p in selected.values() if p is not None]
    uv = project_points(cfg, [s.world for s in observations])
    pixels = {s.frame: uv[:, i] for i, s in enumerate(observations)}
    output.mkdir(parents=True, exist_ok=True)
    movie = output/"reid_demo.mp4"
    writer = cv2.VideoWriter(str(movie), cv2.VideoWriter_fourcc(*"mp4v"), 2., SIZE)
    if not writer.isOpened():
        raise OSError(f"无法创建视频 {movie}")
    try:
        for f in frames:
            image = render(store, f, event, path, former, selected, pixels.get(f))
            if f == event:
                image.save(output/"reid_preview.png")
            writer.write(cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR))
    finally:
        writer.release()
    reader = cv2.VideoCapture(str(movie))
    try:
        if (reader.get(cv2.CAP_PROP_FPS) != 2. or any(not reader.read()[0] for _ in frames)
                or reader.read()[0]):
            raise OSError("视频帧率或帧数不符")
    finally:
        reader.release()
    print(movie, frames[0], frames[-1], len(frames), sequence(former), sequence(selected))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("datasets.yaml"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--id", type=int, required=True)
    parser.add_argument("--frame", type=int, required=True)
    args = parser.parse_args()
    config = load_config_file(args.config)["datasets"]["Wildtrack"]
    config.setdefault("ground_dir", str(args.config.resolve().parents[1]/"Wildtrack地面占据"))
    export(config, args.output, args.id, args.frame)
