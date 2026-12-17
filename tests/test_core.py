"""关键计算的最小回归测试，不依赖额外测试框架。"""
import unittest
import numpy as np
from src.model import Heads, AdaptiveTDNet
from src.analysis import detect_peak_timings, spearman_corr, monotonic_shift_test
from src.gcamp_filter import make_gcamp_kernel, convolve_td_signals


class CoreTests(unittest.TestCase):
    def test_terminal_error(self):
        heads = Heads(np.array([.9]), np.array([0.]), np.array([.1]), np.array([.5]))
        net = AdaptiveTDNet(heads, 2)
        _, signal = net.trial(np.eye(2), 1.)
        np.testing.assert_allclose(signal[0, 0], [0., 0., 1.])
        np.testing.assert_allclose(net.weights[0, 0], [0., .1])

    def test_causal_filter_keeps_reward(self):
        trace = np.zeros((1, 41)); trace[0, 30] = 1.
        kernel = make_gcamp_kernel()
        filtered = convolve_td_signals(trace, kernel)
        self.assertAlmostEqual(float(kernel.sum()), 1., places=6)
        self.assertTrue(np.all(filtered[0, :30] == 0))
        self.assertLess(detect_peak_timings(filtered)[0], 0.)

    def test_spearman_ties(self):
        self.assertEqual(spearman_corr(np.arange(4), np.ones(4)), 0.)
        self.assertAlmostEqual(spearman_corr(np.array([1, 1, 2]), np.array([2, 2, 4])), 1.)

    def test_monotonic_control(self):
        self.assertTrue(monotonic_shift_test(np.linspace(0, 3, 100))["is_monotonic"])
        self.assertFalse(monotonic_shift_test(np.ones(100))["is_monotonic"])

    def test_paired_clone(self):
        heads = Heads(np.array([.9]), np.array([.2]), np.array([.1]), np.array([.5]))
        a, b = AdaptiveTDNet(heads, 2, adaptive=True), AdaptiveTDNet(heads, 2)
        a.trial(np.eye(2), 1.)
        b.copy_state_from(a)
        np.testing.assert_array_equal(a.weights, b.weights)
        a.weights += 1
        self.assertFalse(np.array_equal(a.weights, b.weights))

if __name__ == '__main__':
    unittest.main()
