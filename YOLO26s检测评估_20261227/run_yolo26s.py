"""Recompute YOLO26s detections for the existing two annotated benchmarks."""
import argparse
import hashlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SHA256 = "646f8bc3fe0a656803d95c294f7852321748cb29d13466a1af8862e2db384a1b"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=HERE.parent)
    parser.add_argument("--output", type=Path, default=HERE)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--size", type=int, choices=(640,1280))
    parser.add_argument("--dataset", choices=("wildtrack","multiviewx"))
    args = parser.parse_args()
    weights = HERE/"yolo26s.pt"
    if hashlib.sha256(weights.read_bytes()).hexdigest() != SHA256:
        raise ValueError("YOLO26s 权重与官方 v8.4.0 发布文件不一致")
    sys.path.insert(0, str(args.root.resolve()))
    import yolo_detect as detector
    import ultralytics
    # Run in this process only. The original script still defaults to YOLO11s.
    detector.MODEL_PATH = weights
    model = ultralytics.YOLO(str(weights))
    if model.task != "detect" or model.names[0] != "person":
        raise ValueError("需要 COCO 行人检测权重")
    print(f"Ultralytics {ultralytics.__version__}, {weights.name}, device {args.device}, batch {args.batch}")
    for size in ([args.size] if args.size else [640, 1280]):
        for name in ([args.dataset] if args.dataset else ["wildtrack", "multiviewx"]):
            detector.detect_one_dataset(name, detector.DATASETS[name], model, imgsz=size, conf=.15,
                                         device=args.device, batch=args.batch,
                                         out_dir=args.output/str(size))


if __name__ == "__main__":
    main()
