"""Frozen YOLO11s features, no annotations. Use the GPU Python environment."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import time

import cv2
import numpy as np

from app.config_loader import load_config_file
from app.video_worker import load_model
from app.ground_spec import spec_for

ROOT = Path(__file__).resolve().parent


def read_view(path):
    frame = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    if frame is None or frame.shape != (1080, 1920, 3):
        raise ValueError(f"需要 1920×1080 原图 {path}")
    return cv2.resize(frame, (640, 360), interpolation=cv2.INTER_LINEAR)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT/'datasets.yaml')
    parser.add_argument('--dataset', choices=['Wildtrack','MultiviewX'], default='Wildtrack')
    parser.add_argument('--weights', type=Path, default=ROOT.parent/'yolo11s.pt')
    parser.add_argument('--packages', type=Path)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--reuse-basis', action='store_true', help='Inference with an existing PCA basis')
    args = parser.parse_args()
    cache, out = args.cache.resolve(), args.output.resolve()
    (cache/'Ultralytics').mkdir(exist_ok=True, parents=True)
    (out/'thumbnails').mkdir(exist_ok=True, parents=True)
    os.environ.update(YOLO_CONFIG_DIR=str(cache), YOLO_AUTOINSTALL="false", YOLO_OFFLINE="true",
                      OMP_NUM_THREADS="1")
    import torch
    import torch.nn.functional as F
    cv2.setNumThreads(1)
    cfg = load_config_file(args.config.resolve())['datasets'][args.dataset]
    spec = spec_for(args.dataset)
    frames, cameras = spec.frames, spec.cameras
    base = Path(cfg['image_dir'])
    net, device, gpu = load_model(args.weights, args.packages, False)
    model = net.model.eval().to(device)
    if device != "cpu":
        model.half()
    heads = model.model[-1].cv3
    activations = {}
    heads[0][-1].register_forward_pre_hook(lambda _, args: activations.update(p3=args[0]))
    for j, layer in enumerate(heads):
        layer.register_forward_hook(lambda _, args, out, j=j: activations.update({j: out[:, :1]}))

    def submit(pool, i):
        filename = f"{frames[i]:0{cfg['frame_digits']}d}.png"
        return [pool.submit(read_view, base/f'C{cam}'/filename) for cam in range(1, cameras+1)]

    def backbone(views):
        tensor = torch.from_numpy(views[..., ::-1].copy()).permute(0, 3, 1, 2)
        x = tensor.to(device, dtype=next(model.parameters()).dtype)
        model(F.pad(x, (0, 0, 12, 12), value=114.) / 255.)
        logits = [F.interpolate(activations[j].float(), (48, 80), mode="bilinear",
                                align_corners=False) for j in range(3)]
        return activations['p3'].float(), torch.cat(logits, dim=1)

    print(gpu, "YOLO11s P3 + 3 class heads", flush=True)
    basis = out/'pca.npz'
    start = time.monotonic()
    with torch.inference_mode(), ThreadPoolExecutor(max_workers=4) as pool:
        if not args.reuse_basis:
            # Fit on 12 training instants. Oversample person-responsive P3 locations.
            samples = []
            for i in np.linspace(0, 279, 12, dtype=int):
                feat, logit = backbone(np.stack([t.result() for t in submit(pool, i)]))
                cells = feat.permute(0, 2, 3, 1).reshape(-1, feat.shape[1])
                samples += [cells[::19], cells[logit[:, 0].reshape(-1).topk(1200).indices]]
            points = torch.cat(samples).cpu().numpy()
            mean = points.mean(axis=0)
            values, vectors = np.linalg.eigh(np.cov(points.T))
            mat = (vectors[:, -8:] / np.sqrt(values[-8:] + 1e-6)).T.astype('f')
            np.savez(basis, mean=mean, mat=mat)
            print('PCA', mat.shape, 'variance', values[-8:].sum()/values.sum(), flush=True)
            del samples, points
        with np.load(basis) as saved:
            mu = torch.as_tensor(saved['mean'], device=device)[None, :, None, None]
            proj = torch.as_tensor(saved['mat'], device=device)[:, :, None, None]
        path = cache/'features.tmp.npy'
        buf = np.lib.format.open_memmap(path, mode='w+', dtype=np.float16, shape=(len(frames), cameras, 11, 48, 80))
        pending = submit(pool, 0)
        for i, frame in enumerate(frames):
            views = np.stack([t.result() for t in pending])
            if i+1 < len(frames):
                pending = submit(pool, i+1)
            feat, logit = backbone(views)
            desc = F.conv2d(feat-mu, proj).clamp_(-6., 6.)
            # Retain weak person responses prior to confidence filtering & NMS.
            score = ((logit + 12.) / 6.).clamp_(-1., 3.)
            buf[i] = torch.cat((desc, score), dim=1).half().cpu().numpy()
            tiles = np.vstack([cv2.resize(v, (448, 252), interpolation=cv2.INTER_AREA) for v in views])
            cv2.imencode('.jpg', tiles, [cv2.IMWRITE_JPEG_QUALITY, 86])[1].tofile(
                out/'thumbnails'/f'{frame:08d}.jpg')
            if i==0 or (i+1)%25 == 0:
                msg = f'{i+1}/400 | {time.monotonic()-start:.1f} s'
                (cache/'progress.txt').write_text(msg, encoding='utf-8')
                print(msg, flush=True)
        buf.flush()
        del buf
        path.replace(cache/'features.npy')


if __name__ == '__main__':
    main()
