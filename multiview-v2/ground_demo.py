"""Render the 80 held-out Wildtrack frames from an existing GroundStore."""
import argparse
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from app.config_loader import load_config_file
from app.ground_eval import match


TEST = range(1600, 2000, 5)
SIZE = 1920, 1080
PLOT_X, PLOT_W, PLOT_H = 906, 756, 252
INK, MUTED, RULE = "#eff6ff", "#a4b9d2", "#2c425d"
MINT, AMBER, CORAL = "#57f2c5", "#ffcd64", "#ff807d"
PAPER = "#0e192b"
# Keep the colour scale and transposed world axes in sync with GroundCanvas.
STOPS = ["0a1424", "173e77", "137fba", "29cdcb", "baf585", "ffbd52", "ff655a"]
COLORS = np.array([list(bytes.fromhex(s)) for s in STOPS])
LUT = np.stack([np.interp(np.linspace(0, 1, 256), np.linspace(0, 1, len(c)), c)
                for c in COLORS.T], axis=1).astype(np.uint8)


@lru_cache(None)
def font(size, bold=False):
    for family in (("msyhbd.ttc" if bold else "msyh.ttc"), "simhei.ttf",
                   "NotoSansCJK-Regular.ttc", "PingFang.ttc"):
        try:
            return ImageFont.truetype(family, size)
        except OSError:
            pass
    raise RuntimeError("请安装微软雅黑或 Noto Sans CJK 字体")


def label(draw, x, y, value, size=20, color=INK, bold=False, align="l"):
    draw.text((x, y), str(value), font=font(size, bold), fill=color, anchor=align + "m")


def cameras(canvas, strip, metrics):
    if strip.size != (448, 252 * 7):
        raise ValueError(f"相机缩略图尺寸错误，收到 {strip.size}")
    draw = ImageDraw.Draw(canvas)
    for i in range(7):
        x, y = 44 + (i % 2) * 392, 130 + (i // 2) * 224
        tile = strip.crop((0, 252 * i, 448, 252 * (i + 1)))
        canvas.paste(tile.resize((384, 216), Image.Resampling.LANCZOS), (x, y))
        draw.rounded_rectangle((x + 9, y + 9, x + 54, y + 39), radius=5, fill=PAPER)
        label(draw, x + 31, y + 23, f"C{i+1}", 18, INK, True, "m")

    draw.rectangle((436, 802, 819, 1017), fill="#182b43")
    label(draw, 454, 830, "测试集汇总", 21, INK, True)
    label(draw, 798, 830, "全部 80 帧", 18, MUTED, align="r")
    for x, title in zip((454, 664, 798), ("方法", "定位 F1", "人数 MAE")):
        label(draw, x, 876, title, 18, MUTED, align="l" if x == 454 else "r")
    draw.line((454, 895, 798, 895), fill="#37506c")
    for y, key, title, color in ((924, "model", "特征融合", MINT),
                                 (966, "baseline", "几何融合", INK)):
        row = metrics[key]
        label(draw, 454, y, title, 20, color, True)
        label(draw, 664, y, f"{row['f1']:.1%}", 22, color, True, "r")
        value = f"{row['mae']:.3f}".rstrip('0').rstrip('.')
        label(draw, 798, y, value + " 人", 20, color, True, "r")


def axes(canvas, y, probability=None):
    """Y increases rightward from -9 m, X increases downward from -3 m."""
    if probability is None:
        panel = Image.new("RGB", (PLOT_W, PLOT_H), "#111f34")
    else:
        p = np.asarray(probability, dtype=float)
        if p.shape != (360, 120) or not np.isfinite(p).all() or p.min() < 0 or p.max() > 1:
            raise ValueError("地面占据概率图数值或尺寸无效")
        rgb = LUT[np.rint(255 * p.T).astype(np.uint8)]
        panel = Image.fromarray(rgb).resize((PLOT_W, PLOT_H), Image.Resampling.BILINEAR)
    grid = ImageDraw.Draw(panel, "RGBA")
    draw = ImageDraw.Draw(canvas)
    for i in range(0, 37, 3):
        col = i * 21
        grid.line((col, 0, col, PLOT_H), fill=(135, 183, 236, 50))
        if i % 6 == 0:
            label(draw, PLOT_X + col, y + PLOT_H + 17, i-9, 16, MUTED, align="m")
    for j in range(0, 13, 3):
        row = j * 21
        grid.line((0, row, PLOT_W, row), fill=(135, 183, 236, 50))
        label(draw, PLOT_X - 14, y + row, j-3, 16, MUTED, align="r")
    canvas.paste(panel, (PLOT_X, y))
    draw.rectangle((PLOT_X, y, PLOT_X + PLOT_W, y + PLOT_H), outline="#39516e")


def marker(draw, x, y, kind):
    if kind == "extra":
        for d in (-6, 6):
            draw.line((x-6, y-d, x+6, y+d), fill=CORAL, width=3)
    elif kind == "found":
        draw.ellipse((x-4, y-4, x+4, y+4), fill=INK, outline=PAPER)
    else:
        draw.ellipse((x-6, y-6, x+6, y+6), outline=MINT if kind == "gt" else AMBER, width=2)


def comparison(canvas, y, title, pred, gt, color):
    axes(canvas, y)
    draw = ImageDraw.Draw(canvas)
    pairs = match(pred, gt, radius=50)
    found = {i for i, _, _ in pairs}
    seen = {j for _, j, _ in pairs}

    def point(xy):
        return (round(PLOT_X + (xy[1]+900)*PLOT_W/3600),
                round(y + (xy[0]+300)*PLOT_H/1200))

    for i, j, _ in pairs:
        draw.line((*point(pred[i]), *point(gt[j])), fill=MINT, width=2)
    for j, xy in enumerate(gt):
        marker(draw, *point(xy), "gt" if j in seen else "miss")
    for i, xy in enumerate(pred):
        marker(draw, *point(xy), "found" if i in found else "extra")

    label(draw, 1702, y+16, title, 25, color, True)
    label(draw, 1702, y+74, f"{len(pred)} 人", 38, INK, True)
    draw.line((1702, y+112, 1872, y+112), fill=RULE)
    for k, (name, count, shade) in enumerate((("匹配", len(pairs), MINT),
                                              ("漏检", len(gt)-len(pairs), AMBER),
                                              ("误检", len(pred)-len(pairs), CORAL))):
        label(draw, 1702, y+140+40*k, name, 20, shade)
        label(draw, 1872, y+140+40*k, count, 22, shade, True, "r")


def render(store, frame, strip):
    canvas = Image.new("RGB", SIZE, PAPER)
    draw = ImageDraw.Draw(canvas)
    gt = store.truth(frame)
    step = TEST.index(frame) + 1
    label(draw, 44, 43, "WILDTRACK", 31, MINT, True)
    label(draw, 284, 43, "多视角行人定位", 32, INK, True)
    label(draw, 44, 91, "7 路同步画面     /     测试段 1600 – 1995     /     每秒 2 帧", 20, MUTED)
    label(draw, 820, 74, f"原始帧  {frame}", 25, INK, True, "r")
    cameras(canvas, strip, store.metrics)
    draw.line((854, 40, 854, 1040), fill=RULE)
    label(draw, 906, 43, "地面占据概率", 28, INK, True)
    label(draw, 906, 90, "网格间距 10 cm     /     横轴 Y、纵轴 X，单位为米", 19, MUTED)
    label(draw, 1872, 42, f"测试帧   {step:02d}  /  80", 22, MINT, True, "r")
    draw.rectangle((1600, 82, 1872, 88), fill=RULE)
    draw.rectangle((1600, 82, 1600 + round(step*272/80), 88), fill=MINT)
    axes(canvas, 130, store.probability(frame))
    label(draw, 1702, 146, "人工标注", 23, INK, True)
    label(draw, 1702, 204, f"{len(gt)} 人", 38, INK, True)
    draw.line((1702, 242, 1872, 242), fill=RULE)
    label(draw, 1702, 271, "格心 25 cm 内", 19, MUTED)
    label(draw, 1702, 299, "有人的概率", 19, MUTED)
    canvas.paste(Image.fromarray(LUT[None, :, :]).resize((170, 13)), (1702, 326))
    label(draw, 1702, 361, "0%", 17, MUTED)
    label(draw, 1872, 361, "100%", 17, MUTED, align="r")

    comparison(canvas, 448, "特征融合", store.predict(frame), gt, MINT)
    comparison(canvas, 766, "几何融合", store.baseline(frame), gt, INK)
    label(draw, 44, 1047, "F1 越高越好    /    MAE 表示每帧人数平均相差多少人，越低越好", 18, MUTED)
    # Legend spans the clear strip between the probability map and the two plots.
    for x, kind, name in ((914, "gt", "已匹配标注"), (1050, "found", "预测点"),
                          (1172, "miss", "漏检标注"), (1310, "extra", "误检")):
        marker(draw, x, 427, kind)
        label(draw, x+16, 426, name, 17, INK)
    label(draw, 1662, 426, "50 cm 内一对一匹配", 17, MUTED, align="r")
    label(draw, 906, 744, f"特征融合取概率峰值（阈值 {store.threshold:.0%}）", 17, MINT)
    label(draw, 1662, 744, "几何融合将各视角检测框的脚点投影到地面后合并", 17, MUTED, align="r")
    return canvas


def export(store, output):
    if not set(TEST).issubset(store.frames):
        raise ValueError("缺少测试帧，请先生成完整的 Wildtrack 结果")
    path = output / "test_demo.mp4"
    video = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 2., SIZE)
    if not video.isOpened():
        raise RuntimeError(f"无法打开视频编码器，输出路径为 {path}")
    try:
        for frame in TEST:
            with Image.open(output / "thumbnails" / f"{frame:08d}.jpg") as image:
                canvas = render(store, frame, image.convert("RGB"))
            if frame == TEST.start:
                canvas.save(output / "test_1600.png")
            video.write(cv2.cvtColor(np.asarray(canvas), cv2.COLOR_RGB2BGR))
    finally:
        video.release()
    reader = cv2.VideoCapture(str(path))
    try:
        if int(reader.get(cv2.CAP_PROP_FRAME_COUNT)) != len(TEST) or not reader.read()[0]:
            raise RuntimeError("生成的视频无法正常解码或帧数不足")
    finally:
        reader.release()
    print(f"{path}  /  {len(TEST)} 帧  /  2 fps")


def main():
    from app.ground_store import GroundStore

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("datasets.yaml"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cfg = load_config_file(args.config)["datasets"]["Wildtrack"]
    cfg["ground_dir"] = str(args.output.resolve())
    export(GroundStore(cfg), args.output)


if __name__ == "__main__":
    main()
