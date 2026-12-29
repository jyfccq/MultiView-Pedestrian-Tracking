"""Read the fixed fusion experiment without importing PyTorch or opening annotations."""
import json
from pathlib import Path

import numpy as np

from app.ground_eval import peaks, _frame_number
from app.ground_spec import spec_for


class GroundStore:
    def __init__(self, cfg):
        self.dataset = cfg.get('name')
        if self.dataset not in ('Wildtrack', 'MultiviewX'):
            raise ValueError('请先选择 Wildtrack 或 MultiviewX 数据集')
        self.root = Path(cfg.get('ground_dir') or (Path(__file__).resolve().parents[2]/f'{self.dataset}地面占据'))
        spec = spec_for(self.dataset)
        self.frames = tuple(spec.frames)
        self.metrics = json.loads((self.root/'metrics.json').read_text(encoding='utf-8-sig'))
        if self.metrics.get('dataset', 'Wildtrack') != self.dataset:
            raise ValueError('地面评估指标与数据集不一致')
        self.threshold = float(self.metrics['threshold'])
        self._reference = json.loads((self.root/'reference.json').read_text(encoding='utf-8-sig'))
        with np.load(self.root/'occupancy.npz', allow_pickle=False) as f:
            if not np.array_equal(f['frames'], self.frames):
                raise ValueError(f'占据图帧号与 {self.dataset} 不一致')
            self._prob = f['prob']
        if (self._prob.shape != (len(self.frames), *spec.shape) or
                not 0 <= self._prob.min() <= self._prob.max() <= 1 or
                not .01 <= self.threshold <= 1):
            raise ValueError('地面概率图尺寸或范围不正确')
        if any(str(frame) not in self._reference for frame in self.frames):
            raise ValueError("缺少对比帧，请重新生成评估报告")

    def probability(self, frame):
        index = self.frames.index(_frame_number(frame, dataset=self.dataset))
        return self._prob[index].astype(np.float32)

    def predict(self, frame, threshold=None):
        return peaks(self.probability(frame), self.threshold if threshold is None else threshold,
                     dataset=self.dataset)

    def _points(self, frame, kind):
        key = str(_frame_number(frame, dataset=self.dataset))
        return np.asarray(self._reference[key][kind], dtype=float).reshape(-1, 2)

    def truth(self, frame):
        return self._points(frame, 'truth')

    def baseline(self, frame):
        return self._points(frame, 'baseline')
