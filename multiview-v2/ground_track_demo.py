"""Export a two-fps WILDTRACK ground-track search, from first to last observation."""
import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from app.config_loader import load_config_file
from app.ground_geometry import project_points
from app.ground_store import GroundStore
from ground_demo import AMBER, CORAL, INK, LUT, MINT, MUTED, PAPER, RULE, SIZE, label


LEFT, WIDTH, HEIGHT = 928, 936, 312
FUTURE = "#838ecd"
TAIL = 9  # 8 intervals of 0.5 seconds
SCALE = 2


def highlight(draw, x, y, r, scale=1):
    for w, color in ((5, PAPER), (2, AMBER)):
        for direction in (-1, 1):
            start, end = direction * (r - 2), direction * (r + 5)
            draw.line((x + start, y, x + end, y), fill=color, width=w*scale)
            draw.line((x, y + start, x, y + end), fill=color, width=w*scale)
        radius = r + (w//2 - 1)*scale
        draw.ellipse((x-radius, y-radius, x+radius, y+radius), outline=color, width=w*scale)
    draw.ellipse((x-3*scale, y-3*scale, x+3*scale, y+3*scale), fill=AMBER, outline=PAPER)


def camera_panel(canvas, sheet, pixels, path, current):
    if sheet.size != (448, 252*7):
        raise ValueError(f"缩略图尺寸异常 {sheet.size}")
    for i in range(7):
        thumb = sheet.crop((0, i*252, 448, (i+1)*252)).resize((384, 216), Image.Resampling.LANCZOS)
        draw = ImageDraw.Draw(thumb)
        draw.rounded_rectangle((9, 9, 54, 38), 5, fill=PAPER)
        label(draw, 31, 23, f"C{i+1}", 18, INK, True, "m")
        if pixels is not None and pixels[i, 0] >= 0:
            x, y = pixels[i] / 5
            highlight(draw, round(x), round(y), 10)
        canvas.paste(thumb, (44 + (i % 2)*392, 130 + (i // 2)*224))
    draw = ImageDraw.Draw(canvas)
    draw.rectangle((436, 802, 819, 1017), fill="#182b43")
    label(draw, 458, 837, path[0].label, 32, AMBER, True)
    label(draw, 797, 838, "当前有观测" if current else "当前缺测", 20,
          MINT if current else CORAL, True, "r")
    draw.line((458, 871, 797, 871), fill="#37506c")
    position = "—" if not current else "    ".join(
        f"{axis}  {v/100:.2f}" for axis, v in zip("XY", current.position))
    for y, key, value in ((899, "首末帧", f"{path[0].frame}  –  {path[-1].frame}"),
                          (941, "观测数", f"{len(path)} 帧"),
                          (983, "位置 (m)", position)):
        label(draw, 458, y, key, 19, MUTED)
        label(draw, 797, y, value, 20, INK, True, "r")


def grid(probability=None):
    size = (WIDTH*SCALE, HEIGHT*SCALE)
    if probability is not None:
        rgb = LUT[np.rint(255 * probability.T).astype(np.uint8)]
        panel = Image.fromarray(rgb).resize(size, Image.Resampling.BILINEAR)
    else:
        panel = Image.new("RGB", size, "#111f34")
    draw = ImageDraw.Draw(panel, "RGBA")
    for x in range(0, size[0], 78*SCALE):
        draw.line((x, 0, x, size[1]), (135, 183, 236, 52), SCALE)
    for y in range(0, size[1], 78*SCALE):
        draw.line((0, y, size[0], y), (135, 183, 236, 52), SCALE)
    return panel


def put_grid(canvas, panel, top):
    canvas.paste(panel.resize((WIDTH, HEIGHT), Image.Resampling.LANCZOS), (LEFT, top))
    draw = ImageDraw.Draw(canvas)
    draw.rectangle((LEFT, top, LEFT+WIDTH, top+HEIGHT), outline="#39516e")
    for x in range(0, 37, 3):
        label(draw, LEFT+x*26, top+HEIGHT+18, x-9, 16, MUTED, align="m")
    for y in range(0, 13, 3):
        label(draw, LEFT-15, top+y*26, y-3, 16, MUTED, align="r")


def point(sample):
    x, y = sample.position
    return round((y+900)*WIDTH*SCALE/3600), round((x+300)*HEIGHT*SCALE/1200)


def segment(draw, path, color, width, step):
    # The selected ID can come back after an occlusion. Do not connect across one.
    for previous, sample in zip(path, path[1:]):
        if sample.gap == 0 and sample.frame - previous.frame == step:
            draw.line((*point(previous), *point(sample)), fill=color, width=width*SCALE)


def dot(draw, sample, color, radius):
    x, y = point(sample)
    r = SCALE*radius
    draw.ellipse((x-r, y-r, x+r, y+r), fill=color, outline=PAPER, width=SCALE)


def tag(draw, current, people):
    # Keep the badge inside the map and avoid covering a neighbour in a crowd.
    x, y = point(current)
    w, h = (len(current.label)*11 + 12)*SCALE, 23*SCALE
    others = [point(s) for s in people if s.track_id != current.track_id]
    for sx, sy in ((1, -1), (-1, -1), (1, 1), (-1, 1)):
        u, v = x+sx*16*SCALE, y+sy*14*SCALE
        l, t = u - (w if sx < 0 else 0), v - (h if sy < 0 else 0)
        if l < 0 or t < 0 or l+w > WIDTH*SCALE or t+h > HEIGHT*SCALE:
            continue
        if any(l-10 < a < l+w+10 and t-10 < b < t+h+10 for a, b in others):
            continue
        draw.line((x+sx*9*SCALE, y+sy*8*SCALE, u+sx*3*SCALE, v+sy*3*SCALE),
                  fill=AMBER, width=SCALE)
        draw.rounded_rectangle((l, t, l+w, t+h), radius=4*SCALE, fill=AMBER)
        label(draw, l+w//2, t+h//2, current.label, 15*SCALE, PAPER, True, "m")
        break


def render(store, result, path, pixels, frame):
    canvas = Image.new("RGB", SIZE, PAPER)
    draw = ImageDraw.Draw(canvas)
    people = result.by_frame[frame]
    key = path[0].track_id
    current = next((s for s in people if s.track_id == key), None)
    label(draw, 44, 44, "WILDTRACK", 31, MINT, True)
    label(draw, 284, 44, "多视角行人跟踪", 32, INK, True)
    label(draw, 44, 90, "7 路同步画面     /     黄圈为目标脚点投影", 20, MUTED)
    label(draw, 820, 72, f"原始帧   {frame}", 25, INK, True, "r")
    draw.line((854, 40, 854, 1040), fill=RULE)
    with Image.open(store.root/"thumbnails"/f"{frame:08d}.jpg") as sheet:
        camera_panel(canvas, sheet.convert("RGB"), pixels, path, current)
    label(draw, 44, 1047, "脚点由标定回投，画面中可能存在遮挡。", 17, MUTED)
    label(draw, LEFT, 44, "地面占据图   /   全部轨迹", 28, INK, True)
    label(draw, LEFT, 90, "当前占据概率与最近 4 秒的轨迹     ·     横轴 Y、纵轴 X，单位为米", 18, MUTED)
    label(draw, 1864, 46, f"当前跟踪    {len(people)} 人", 24, MINT, True, "r")
    label(draw, 1864, 90, f"选中    {path[0].label}", 20, AMBER, True, "r")

    panel = grid(store.probability(frame))
    plot = ImageDraw.Draw(panel)
    for s in people:
        if s.track_id != key:
            segment(plot, result.trail(s, TAIL), MINT, 2, result.step)
    for s in people:
        if s.track_id != key:
            dot(plot, s, MINT, 4)
    if current:
        segment(plot, result.trail(current, TAIL), AMBER, 3, result.step)
        highlight(plot, *point(current), 11*SCALE, SCALE)
        tag(plot, current, people)
    put_grid(canvas, panel, 125)

    draw.line((LEFT, 488, 1864, 488), fill=RULE)
    label(draw, LEFT, 532, f"编号搜索   /   {path[0].label}", 28, AMBER, True)
    label(draw, 1864, 533, "完整轨迹    ·    缺测时断开", 18, MUTED, align="r")
    for x, color, text in ((LEFT, AMBER, "已走轨迹"), (1100, FUTURE, "后续轨迹"),
                           (1270, MINT, "起点"), (1406, CORAL, "终点")):
        draw.line((x, 582, x+32, 582), fill=color, width=5)
        label(draw, x+44, 581, text, 18, INK)
    label(draw, 1864, 581, "每秒 2 帧", 18, MUTED, align="r")

    panel = grid()
    plot = ImageDraw.Draw(panel)
    segment(plot, path, FUTURE, 3, result.step)
    segment(plot, [s for s in path if s.frame <= frame], AMBER, 4, result.step)
    for s in path:
        dot(plot, s, AMBER if s.frame <= frame else FUTURE, 3)
    dot(plot, path[0], MINT, 7)
    dot(plot, path[-1], CORAL, 7)
    if current:
        highlight(plot, *point(current), 12*SCALE, SCALE)
    put_grid(canvas, panel, 627)

    length = (path[-1].frame-path[0].frame)//result.step + 1
    index = (frame-path[0].frame)//result.step
    label(draw, LEFT, 1017, "播放进度", 18, MUTED)
    draw.rounded_rectangle((1030, 1014, 1690, 1021), 4, fill=RULE)
    draw.rounded_rectangle((1030, 1014, 1030+round(660*(index+1)/length), 1021), 4, fill=AMBER)
    label(draw, 1864, 1017, f"{index+1}  /  {length} 帧", 19, INK, True, "r")
    return canvas


def export(cfg, output, track_id):
    from app.ground_tracking import build_tracks

    store = GroundStore(cfg)
    result = build_tracks(store)
    if track_id not in result.paths:
        raise ValueError(f"找不到跟踪编号 G{track_id:03d}")
    path = result.paths[track_id]
    projected = project_points(cfg, [s.position for s in path])
    pixels = {s.frame: projected[:, i] for i, s in enumerate(path)}
    frames = range(path[0].frame, path[-1].frame+1, result.step)
    preview = path[len(path)//2].frame
    output.mkdir(exist_ok=True, parents=True)
    movie = output/"track_demo.mp4"
    video = cv2.VideoWriter(str(movie), cv2.VideoWriter_fourcc(*"mp4v"), 2., SIZE)
    if not video.isOpened():
        raise RuntimeError(f"无法写入视频 {movie}")
    try:
        for frame in frames:
            canvas = render(store, result, path, pixels.get(frame), frame)
            if frame == preview:
                canvas.save(output/"track_preview.png")
            video.write(cv2.cvtColor(np.asarray(canvas), cv2.COLOR_RGB2BGR))
    finally:
        video.release()
    reader = cv2.VideoCapture(str(movie))
    try:
        if (reader.get(cv2.CAP_PROP_FPS) != 2. or
                any(not reader.read()[0] for _ in frames) or reader.read()[0]):
            raise RuntimeError("跟踪视频解码、帧率或帧数核验失败")
    finally:
        reader.release()
    print(movie, path[0].label, frames[0], frames[-1], "frames", len(frames),
          "observations", len(path), "preview", preview)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("datasets.yaml"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--id", type=int, required=True)
    args = parser.parse_args()
    cfg = load_config_file(args.config)["datasets"]["Wildtrack"]
    cfg.setdefault("ground_dir", str(args.config.resolve().parents[1]/"Wildtrack地面占据"))
    export(cfg, args.output, args.id)


if __name__ == "__main__":
    main()
