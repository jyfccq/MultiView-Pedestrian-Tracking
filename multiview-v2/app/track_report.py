"""Compute and export the same offline tracks as the Wildtrack UI."""
import argparse
import csv
from pathlib import Path

from app.auto_location import GroundProjector
from app.config_loader import load_config_file
from app.detection_eval import CONFIG
from app.fusion import DEFAULT_RADIUS_CM, RADII_CM
from app.mask_loader import MaskLoader
from app.tracking import build_tracks, export_tracks
from app.track_eval import evaluate_tracks


def run_source(cfg, source, frames, radius, reid=False):
    mask = source["kind"] == "mask"
    path = cfg["detection_file"] if mask else source["file"]
    if not Path(path).is_file():
        raise FileNotFoundError(path)
    loader = MaskLoader()
    loader.load_terrace(path, is_yolo=not mask)
    observations = {f: tuple(loader.get_detections(f)) for f in frames}
    mapping = cfg["detection_remap"] if mask else range(cfg["cameras"])
    return build_tracks(GroundProjector.from_config(cfg), observations,
                        tuple(i+1 for i in mapping), cfg["frame_step"], source["label"], radius,
                        reid_config=cfg if reid else None)


def write_stats(path, rows):
    with Path(path).open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(["检测源", "组内间距上限_cm", "标注帧数", "标注人次", "轨迹观测数", "50cm内匹配",
                         "标注覆盖率", "未匹配标注", "未匹配观测", "匹配位置中位误差_cm", "同人相邻对",
                         "两帧均匹配", "编号一致", "编号切换", "相邻编号保持率", "标注位移超2m的相邻对",
                         "断轨次数", "断轨后换号次数"])
        for source, radius, s in rows:
            writer.writerow([source, radius, s.frames, s.gt, s.predicted, s.matched, s.coverage, s.missed,
                             s.unmatched, s.median_cm, s.adjacent, s.paired, s.consistent, s.switches,
                             s.continuity, s.jumps, s.fragments, s.relink_switches])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reid", action="store_true", help="用行人外观特征辅助跟踪")
    parser.add_argument("--radius-cm", type=int, default=DEFAULT_RADIUS_CM, choices=RADII_CM)
    args = parser.parse_args()
    cfg = load_config_file(args.config)["datasets"]["Wildtrack"]
    frames = sorted(int(p.stem) for p in (Path(cfg["image_dir"])/"C1").glob("*.png") if p.stem.isdecimal())
    args.output.mkdir(exist_ok=True, parents=True)
    rows = []
    suffix = "_ReID" if args.reid else ""
    for source in cfg["detection_sources"]:
        result = run_source(cfg, source, frames, args.radius_cm, reid=args.reid)
        name = result.source.replace(" ", "_")
        export_tracks(args.output / f"Wildtrack_{name}{suffix}_tracks.csv", result)
        s = evaluate_tracks(cfg, result)
        rows.append((result.source, args.radius_cm, s))
        print(result.source, len(result.paths), s, flush=True)
    write_stats(args.output / f"Wildtrack{suffix}_tracking.csv", rows)


if __name__ == "__main__":
    main()
