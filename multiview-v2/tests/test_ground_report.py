"""Guard the validation split, target and calibration convention."""
import unittest

import numpy as np

from ground_report import TRAIN, VALIDATION, TEST, labels, calibrate, choose_threshold
from app.ground_eval import FRAMES


class TestGroundReport(unittest.TestCase):
    def test_split(self):
        self.assertEqual(list(TRAIN)+list(VALIDATION)+list(TEST), list(FRAMES))
        self.assertEqual((len(TRAIN),len(VALIDATION),len(TEST)), (280,40,80))
        self.assertEqual((TRAIN[-1], VALIDATION[0], TEST[0]), (1395,1400,1600))

    def test_disks(self):
        xy = np.array([[-300., -900.], [0., 0.], [897.5, 2697.5], [162.5,-12.5]])
        grid_y, grid_x = np.mgrid[-895:2700:10,-295:900:10]
        brute = np.any([(grid_x-x)**2 + (grid_y-y)**2 <= 625 for x,y in xy],axis=0)
        actual = labels([xy, np.empty((0,2))])
        np.testing.assert_array_equal(actual[0],brute)
        self.assertFalse(actual[1].any())

    def test_calibration(self):
        # Two groups with empirical probabilities of 20% and 80%.
        logits = np.repeat([0.,1.],10)
        y = np.array([0]*8 + [1]*2 + [0]*2 + [1]*8, dtype=bool)
        params = calibrate(logits,y)
        self.assertGreater(params['slope'],0)
        p = 1 / (1+np.exp(-(params['slope']*logits+params['intercept'])))
        np.testing.assert_allclose(p[::10],[.2,.8],atol=1e-5)
        with self.assertRaises(ValueError):
            calibrate(logits,np.zeros(20,dtype=bool))

    def test_threshold_ties(self):
        prob = np.zeros((1,360,120))
        prob[0,0,0],prob[0,10,10] = .9,.25
        self.assertEqual(choose_threshold(prob,[np.array([[-295.,-895.]])]),.26)
