"""Multi-camera image and geometric evidence, aligned to a common 10 cm grid.

No annotation input. Channel order is stable for checkpoint inference.
"""
import numpy as np
import torch
from torch.nn import functional as F

from app.detection_eval import read_predictions
from app.ground_geometry import projection, box_feet
from app.ground_spec import WILDTRACK, spec_for

HEIGHTS = WILDTRACK.heights
CHANNELS = 72
FRAMES = WILDTRACK.frames


def _bump(image, x, y, sx, sy, score):
    """Draw a bounded Gaussian, combining overlapping detections by max."""
    l, r = max(0, int(x-3*sx)), min(image.shape[1], int(x+3*sx)+1)
    t, b = max(0, int(y-3*sy)), min(image.shape[0], int(y+3*sy)+1)
    if l >= r or t >= b:
        return
    dx2 = ((np.arange(l, r, dtype=np.float32) - x) / sx)**2
    dy2 = ((np.arange(t, b, dtype=np.float32) - y) / sy)**2
    part = image[t:b, l:r]
    np.maximum(part, score * np.exp(-.5*(dy2[:, None]+dx2[None, :])), out=part)


def _box_maps(boxes, feet, frame, spec):
    # Person evidence at the bottom, torso and top of each box (1:4 resolution).
    image = np.zeros((spec.cameras, 3, 270, 480), np.float32)
    foot = np.zeros((spec.cameras, *spec.shape), np.float32)
    ox, oy = spec.origin
    for camera in range(spec.cameras):
        for j, (left, top, right, bottom, score) in enumerate(boxes[frame, camera]):
            cx = (left + right) * .5
            sx = max(1.25, (right-left)*.28/4)
            sy = max(1.25, (bottom-top)*.095/4)
            for z, cy in enumerate((bottom, top*.53+bottom*.47, top)):
                if (z == 0 and bottom >= 1078) or (z == 2 and top < 2):
                    continue
                _bump(image[camera, z], cx/4-.5, cy/4-.5, sx, sy, score)
            if bottom < 1078:
                x, y = feet[frame,camera][j]
                if np.isfinite(x) and np.isfinite(y):
                    _bump(foot[camera], (x-ox)/10, (y-oy)/10, 1.65, 1.65, score)
    return image, foot


def _votes(x):
    # Best response, corroborating second view and total evidence, per plane.
    best = x.topk(2, dim=0).values
    return torch.cat((best[0], best[1], x.sum(0)), dim=0)


class ProjectedFeatures:
    def __init__(self, cfg, path, device):
        self.spec = spec_for(cfg['name'])
        n, (h, w) = self.spec.cameras, self.spec.shape
        self.maps = np.load(path, mmap_mode='c')
        if self.maps.shape != (len(self.spec.frames), n, 11, 48, 80):
            raise ValueError("YOLO 特征尺寸不符，请运行 ground_extract.py")
        self.boxes = read_predictions(cfg, 640, self.spec.frames)
        self.feet = box_feet(cfg, self.boxes, self.spec.frames)
        self.device = device
        pixels = torch.as_tensor(projection(cfg, self.spec.heights), device=device)
        self.visible = (pixels[..., 0] >= 0).float()
        self.count = self.visible.sum(0).clamp_min(1.)
        self.im_grid = (pixels / pixels.new_tensor([960., 540.]) - 1).view(n*3, h, w, 2)
        # Letterbox offset is 12 pixels at 640x384, which is 36 original pixels.
        self.grid = ((pixels + pixels.new_tensor([0., 36.])) /
                     pixels.new_tensor([960., 576.]) - 1).view(n, 3*h, w, 2)

    def __getitem__(self, i):
        n, (h, w) = self.spec.cameras, self.spec.shape
        frame = self.spec.frames[i]
        image, ground = _box_maps(self.boxes, self.feet, frame, self.spec)
        im = torch.as_tensor(image, device=self.device).view(n*3, 1, 270, 480)
        boxes = F.grid_sample(im, self.im_grid, align_corners=False).view(n, 3, h, w)
        foot = torch.as_tensor(ground, device=self.device).unsqueeze(1)
        maps = torch.as_tensor(self.maps[i], device=self.device, dtype=torch.float32)
        views = F.grid_sample(maps, self.grid, align_corners=False).view(n, 11, 3, h, w)
        # Exclude off-screen projections from both signed means and maxima.
        mean = views.sum(0) / self.count
        strongest = views[:, 4:].masked_fill(self.visible[:, None] == 0, -10.).amax(0)
        strongest.masked_fill_(strongest == -10., 0.)
        agreement = boxes.sum(1, keepdim=True) / self.visible.sum(1, keepdim=True).clamp_min(1)
        return torch.cat((mean.flatten(0, 1), strongest.flatten(0, 1),
                          _votes(boxes), _votes(agreement), _votes(foot),
                          self.visible.mean(0)), dim=0)
