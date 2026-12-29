"""Calibrate and score multi-camera occupancy logits using the CPU environment."""
import argparse
import csv
import json
from pathlib import Path
import tempfile

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from app.config_loader import load_config_file
from app.ground_spec import WILDTRACK, spec_for
from app.ground_eval import FRAMES, baseline, ground_truth, match, metrics, peaks

TRAIN, VALIDATION, TEST = FRAMES[:280], FRAMES[280:320], FRAMES[320:]
SPLITS = {"train": TRAIN, "validation": VALIDATION, "test": TEST}
GRID = (360, 120)
OCCUPIED_CM = 25
NMS_CM = MATCH_CM = 50


def labels(points, spec=WILDTRACK):
    """Union of 25 cm disks evaluated at cell centres, retaining fractional cm."""
    ox,oy = spec.origin
    occupied = np.zeros((len(points), *spec.shape), dtype=bool)
    # Each disk lies within 3 cells of the closest cell in each direction.
    dr, dc = np.indices((7, 7)).reshape(2, -1) - 3
    for i, xy in enumerate(points):
        x, y = xy[:, 0:1], xy[:, 1:2]
        col = np.rint((x - ox) / 10).astype(int) + dc
        row = np.rint((y - oy) / 10).astype(int) + dr
        within = (col * 10 + ox - x)**2 + (row * 10 + oy - y)**2 <= OCCUPIED_CM**2
        valid = within & (row >= 0) & (row < spec.shape[0]) & (col >= 0) & (col < spec.shape[1])
        occupied[i, row[valid], col[valid]] = True
    return occupied


def calibrate(logits, target):
    """Unweighted cell-wise Bernoulli likelihood on the validation split only."""
    x = np.asarray(logits, dtype=float).ravel()
    y = target.ravel()
    if x.shape != y.shape or not y.any() or y.all():
        raise ValueError("校准需要相同形状的预测和含正负样本的验证集标注")

    def objective(params):
        z = params[0] * x + params[1]
        loss = (np.logaddexp(0., z).sum() - z[y].sum()) / len(x)
        residual = expit(z) - y
        return loss, np.array([(residual * x).mean(), residual.mean()])

    # Positive weight 24 in training suggests -log(24) as an initial intercept.
    fit = minimize(objective, (1., -np.log(24.)), jac=True, method="L-BFGS-B",
                   bounds=((1.e-6, None), (None, None)),
                   options={"ftol": 1.e-12, "gtol": 1.e-9})
    if not fit.success or not np.isfinite(fit.x).all():
        raise ValueError(f"地面占据概率校准失败，{fit.message}")
    return {"slope": float(fit.x[0]), "intercept": float(fit.x[1])}


def choose_threshold(prob, truth, spec=WILDTRACK):
    # Suppression proceeds from highest to lowest peak. A lower score cannot
    # suppress a higher one, so computing the candidate list once is exact.
    candidates = [peaks(p, .01, NMS_CM, dataset=spec.dataset) for p in prob]
    best = None
    for i in range(1, 100):
        threshold = i / 100.
        selected = [a[a[:, 2] >= threshold] for a in candidates]
        stats = metrics(selected, truth, MATCH_CM)
        rank = (stats["moda"], -stats["mae"])
        if best is None or rank > best:
            best = rank
            cutoff = threshold
    return cutoff


def score(frames, prob, truth, predictions, geometry, spec=WILDTRACK):
    gt = [truth[f] for f in frames]
    model = metrics([predictions[f] for f in frames], gt, MATCH_CM)
    reference = metrics([geometry[f] for f in frames], gt, MATCH_CM)
    target = labels(gt, spec)
    p = prob[frames.start // frames.step:frames.stop // frames.step].astype(float)
    model.update(brier=float(np.mean((p - target)**2)), positive_rate=float(target.mean()),
                 mean_probability=float(p.mean()))
    return {"model": model, "baseline": reference}


def write_tables(directory, truth, predictions, geometry, splits=SPLITS):
    with (directory / "counts.csv").open("w", encoding="utf-8-sig", newline="") as counts, \
            (directory / "peaks.csv").open("w", encoding="utf-8-sig", newline="") as detections:
        summary = csv.writer(counts)
        detail = csv.writer(detections)
        summary.writerow(["frame", "split", "truth", "model", "baseline", "tp", "fp", "fn",
                          "abs_error", "baseline_tp", "baseline_fp", "baseline_fn",
                          "baseline_abs_error"])
        detail.writerow(["frame", "split", "peak", "x_cm", "y_cm", "probability",
                         "matched", "distance_cm"])
        for split, frames in splits.items():
            for f in frames:
                gt, pred, base = truth[f], predictions[f], geometry[f]
                distances = {i: d for i, _, d in match(pred, gt, MATCH_CM)}
                tp, base_tp = len(distances), len(match(base, gt, MATCH_CM))
                summary.writerow([f, split, len(gt), len(pred), len(base), tp,
                                  len(pred) - tp, len(gt) - tp, abs(len(gt) - len(pred)),
                                  base_tp, len(base) - base_tp, len(gt) - base_tp,
                                  abs(len(gt) - len(base))])
                for i, (x, y, confidence) in enumerate(pred):
                    detail.writerow([f, split, i + 1, x, y, confidence,
                                     int(i in distances), distances.get(i, "")])


def report(cfg, cache, output):
    spec = spec_for(cfg['name'])
    frames = spec.frames
    validation, test = frames[280:320], frames[320:]
    splits = dict(train=frames[:280], validation=validation, test=test)
    logits = np.load(cache / "logits.npy", mmap_mode="r", allow_pickle=False)
    if (logits.shape != (len(frames), *spec.shape) or logits.dtype != np.float32
            or not np.isfinite(logits).all()):
        raise ValueError(f"需要 {spec.dataset} 的 400 帧有限 float32 logits，每帧 {spec.shape}")

    # Select both calibration and threshold without reading any test labels.
    truth = {f: ground_truth(cfg, f) for f in validation}
    val = slice(len(TRAIN), len(TRAIN) + len(VALIDATION))
    params = calibrate(logits[val], labels(list(truth.values()), spec))
    prob = np.empty(logits.shape, dtype=np.float16)
    for i, raw in enumerate(logits):
        prob[i] = expit(params["slope"] * raw.astype(float) + params["intercept"])
    threshold = choose_threshold(prob[val], list(truth.values()), spec)
    predictions = {f: peaks(p, threshold, NMS_CM, dataset=spec.dataset) for f, p in zip(frames, prob)}
    geometry = baseline(cfg, frames)
    truth.update({f: ground_truth(cfg, f) for f in frames if f not in truth})
    stats = {
        "dataset": spec.dataset, "calibration": params, "threshold": threshold,
        "preferred_recovery": "optimized" if spec.dataset == "MultiviewX" else "adaptive",
        "threshold_search": "0.01..0.99 step 0.01; max validation MODA, min MAE, min threshold",
        "splits": {name: {"first": fs[0], "last": fs[-1], "count": len(fs), "step": fs.step}
                   for name, fs in splits.items()},
        "cell_cm": 10, "target_radius_cm": OCCUPIED_CM, "nms_cm": NMS_CM, "match_cm": MATCH_CM,
        "validation": score(validation, prob, truth, predictions, geometry, spec),
        **score(test, prob, truth, predictions, geometry, spec),
    }
    reference = {str(f): {"truth": truth[f].tolist(), "baseline": geometry[f].tolist()}
                 for f in frames}

    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output) as tmp:
        stage = Path(tmp)
        np.savez_compressed(stage / "occupancy.npz", prob=prob, frames=np.asarray(frames, np.int32))
        write_tables(stage, truth, predictions, geometry, splits)
        (stage / "reference.json").write_text(json.dumps(reference, allow_nan=False), encoding="utf-8")
        (stage / "metrics.json").write_text(json.dumps(stats, indent=2, allow_nan=False), encoding="utf-8")
        for name in ("occupancy.npz", "reference.json", "counts.csv", "peaks.csv", "metrics.json"):
            (stage / name).replace(output / name)
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("datasets.yaml"))
    parser.add_argument("--dataset", choices=["Wildtrack","MultiviewX"], default="Wildtrack")
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cfg = load_config_file(args.config)["datasets"][args.dataset]
    print(json.dumps(report(cfg, args.cache, args.output), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
