"""Prevent frame, calibration and map constants leaking between the two scenes."""
import unittest
import numpy as np
from app.ground_eval import peaks, _frame_number
from app.ground_spec import spec_for
from app.ground_tracking import (Peak, ReIDSample, associate_peaks, adaptive_decisions,
                                 optimized_recovery)
from app.tracking import TrackResult
from ground_report import labels


class TestMultiviewXGround(unittest.TestCase):
    def test_extent_and_axes(self):
        spec = spec_for('MultiviewX')
        self.assertEqual(spec.position_cm(639999), (2497.5,1597.5))
        p = np.zeros(spec.shape)
        p[0,0],p[159,249],p[75,190] = .9,.7,.8
        xy = peaks(p,.5,dataset=spec.dataset)
        np.testing.assert_allclose(xy,[[5,5,.9],[1905,755,.8],[2495,1595,.7]])
        mask = labels([xy[:,:2]],spec)[0]
        self.assertTrue(mask[0,0] and mask[159,249] and mask[75,190])
        self.assertRaises(ValueError, peaks, p,.5)
        self.assertEqual(_frame_number(399,spec.dataset),399)
        self.assertRaises(ValueError, _frame_number, 400,spec.dataset)

    def test_original_sampling_step(self):
        data = {f:[Peak((1500.+45*f,800.),.9,'a')] for f in range(3)}
        result = associate_peaks(data,.64,dataset='MultiviewX')
        self.assertEqual((result.dataset,result.step,len(result.paths)),('MultiviewX',1,1))
        self.assertEqual([p.gap for p in result.paths[1]],[0,0,0])

    def test_two_recovery_gates_use_local_boundary(self):
        def example(x,score):
            points = [ReIDSample(1,f,Peak((x,500.),score if f==1 else .55,'P'),
                                 recovered=f==1) for f in range(3)]
            return TrackResult('test',50.,tuple(range(3)),1,{p.frame:[p] for p in points},
                               {1:points},True,'MultiviewX')
        inside = optimized_recovery(example(2000.,.15))
        self.assertTrue(adaptive_decisions(inside)[1,1].keep)
        self.assertEqual(len(optimized_recovery(example(2480.,.15)).paths[1]),2)
        self.assertFalse(adaptive_decisions(optimized_recovery(example(2480.,.32)))[1,1].keep)
