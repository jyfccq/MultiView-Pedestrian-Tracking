"""Train the small multi-camera fusion head, or run it again without labels."""
import argparse
import json
import os
from pathlib import Path
import time

os.environ.setdefault('OMP_NUM_THREADS', '1')
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from app.ground_spec import spec_for
from app.config_loader import load_config_file
from app.ground_features import ProjectedFeatures, CHANNELS

ROOT = Path(__file__).resolve().parent
TRAIN, VAL = 280, 320
POS_WEIGHT = 24.
SEED = 421


def labels(cfg):
    # Never open test annotations in the training process.
    spec = spec_for(cfg['name'])
    result = np.zeros((VAL, 1, *spec.shape), np.float32)
    row, col = np.indices(spec.shape)
    yy, xx = row*10+spec.origin[1], col*10+spec.origin[0]
    for i in range(VAL):
        path = Path(cfg['annotation_dir']) / f'{spec.frames[i]:0{spec.annotation_digits}d}.json'
        for p in json.loads(path.read_text(encoding='utf-8-sig')):
            x, y = spec.position_cm(p['positionID'])
            result[i, 0, (xx-x)**2 + (yy-y)**2 <= 25**2] = 1.
    return result


def fusion_head():
    layers = []
    inputs = CHANNELS
    for width, kernel, dilation in [(48, 1, 1), (32, 3, 1), (32, 3, 2),
                                     (24, 3, 3), (16, 3, 1)]:
        pad = dilation if kernel == 3 else 0
        layers.extend([nn.Conv2d(inputs, width, kernel, padding=pad,
                                 dilation=dilation, bias=False),
                       nn.BatchNorm2d(width), nn.SiLU()])
        inputs = width
    return nn.Sequential(*layers, nn.Conv2d(inputs, 1, 1))


def prepare(cfg, cache, device):
    source = ProjectedFeatures(cfg, cache/'features.npy', device)
    # ~2.3 GiB on a GPU. No memory growth with epoch count.
    data = torch.empty((len(source.spec.frames), CHANNELS, *source.spec.shape), dtype=torch.float16, device=device,
                       memory_format=torch.channels_last)
    start = time.monotonic()
    for i in range(len(source.spec.frames)):
        data[i].copy_(source[i])
        if (i+1) % 50 == 0:
            print(f'Projection {i+1}/400 | {time.monotonic()-start:.1f}s', flush=True)
    return data


def run(args):
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    cfg = load_config_file(args.config)['datasets'][args.dataset]
    spec = spec_for(args.dataset)
    device = torch.device('cuda' if torch.cuda.is_available() and not args.cpu else 'cpu')
    mixed = device.type == 'cuda' and torch.cuda.is_bf16_supported()
    print('Device', device, 'BF16', mixed, flush=True)
    model = fusion_head().to(device=device, memory_format=torch.channels_last)
    args.output.mkdir(parents=True, exist_ok=True)
    weights = args.output/'fusion.pt'
    cache = args.cache
    batch = args.batch
    x = prepare(cfg, cache, device)
    # Optional controlled experiment. Keep the same network, split and optimizer.
    # The first 54 planes are the 33 mean + 21 maximum projected visual features.
    if args.boxes_only:
        x[:, :54].zero_()

    def forward(batch_x):
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=mixed):
            return model(batch_x.float()).float()

    if not args.infer:
        y = torch.from_numpy(labels(cfg)).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.003)
        steps = (TRAIN+batch-1)//batch
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            opt, max_lr=.004, epochs=args.epochs, steps_per_epoch=steps, pct_start=.15)
        pos = torch.tensor(POS_WEIGHT, device=device)
        best, history = float('inf'), []
        start = time.monotonic()
        for epoch in range(args.epochs):
            model.train()
            train_sum = torch.zeros((), device=device)
            for idx in np.array_split(rng.permutation(TRAIN), steps):
                # Random reflections in BEV only, applied to target and features together.
                dims = [d for d in (2, 3) if rng.random() < .5]
                inputs = x[idx].flip(dims).contiguous(memory_format=torch.channels_last)
                target = y[idx].flip(dims)
                opt.zero_grad(set_to_none=True)
                loss = F.binary_cross_entropy_with_logits(forward(inputs), target, pos_weight=pos)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 5.)
                opt.step()
                scheduler.step()
                train_sum += loss.detach() * len(idx)
            model.eval()
            with torch.inference_mode():
                output = torch.cat([forward(z) for z in x[TRAIN:VAL].split(batch)])
                val = F.binary_cross_entropy_with_logits(output, y[TRAIN:VAL], pos_weight=pos).item()
            record = dict(epoch=epoch+1, train=train_sum.item()/TRAIN, validation=val)
            print(record, f'{time.monotonic()-start:.1f}s', flush=True)
            if not np.isfinite(val):
                raise ValueError('Non-finite validation loss')
            history.append(record)
            if val < best:
                best = val
                torch.save(dict(state=model.state_dict(), epoch=epoch+1, val_loss=val,
                                seed=SEED, heights=spec.heights, dataset=spec.dataset, channels=CHANNELS,
                                boxes_only=args.boxes_only), weights)
            (cache/'training.json').write_text(json.dumps(history, indent=2), encoding='utf-8')
        (args.output/'training.json').write_text(json.dumps(history, indent=2), encoding='utf-8')

    saved = torch.load(weights, map_location=device, weights_only=True)
    if saved.get('boxes_only', False) != args.boxes_only:
        raise ValueError('Checkpoint type does not match --boxes-only')
    model.load_state_dict(saved['state'])
    model.eval()
    with torch.inference_mode():
        logits = torch.cat([forward(z) for z in x.split(batch)])[:, 0].cpu().numpy()
    if logits.shape != (len(spec.frames), *spec.shape) or not np.isfinite(logits).all():
        raise ValueError("Invalid occupancy logits")
    np.save(cache/'logits.npy', logits)
    if args.infer:
        # Apply the frozen validation calibration without reading annotations.
        meta = json.loads((args.output/'metrics.json').read_text(encoding='utf-8'))
        params = meta['calibration']
        probability = np.empty_like(logits, dtype=np.float16)
        for i, raw in enumerate(logits):
            z = params['slope'] * raw.astype(float) + params['intercept']
            probability[i] = 1. / (1. + np.exp(-z))
        np.savez_compressed(cache/'inference.npz', prob=probability, frames=np.asarray(spec.frames, np.int32))
    print(f"Checkpoint epoch {saved['epoch']}, val {saved['val_loss']:.6f}, logits {logits.shape}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=['Wildtrack', 'MultiviewX'], default='Wildtrack')
    parser.add_argument('--config', type=Path, default=ROOT/'datasets.yaml')
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--batch', type=int, default=8)
    parser.add_argument('--cpu', action='store_true')
    parser.add_argument('--boxes-only', action='store_true', help='Ablation. Use separate cache and output folders')
    parser.add_argument('--infer', action='store_true', help='Use existing weights without labels')
    run(parser.parse_args())
