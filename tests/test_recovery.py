import unittest
import numpy as np

from src.improved_scoring import (
    compute_improved_temporal,
    compute_visual_novelty,
    fuse_scores,
    interpolate_to_frames,
    rank_normalize,
    summarize_total_importance,
)
from src.tvsum_protocol import prf, summarize


class TestRecoveryMath(unittest.TestCase):
    def test_rank_normalize_bounds_and_order(self):
        x = np.array([10.0, 2.0, 5.0, 100.0])
        r = rank_normalize(x)
        self.assertAlmostEqual(r.min(), 0.0)
        self.assertAlmostEqual(r.max(), 1.0)
        self.assertEqual(np.argmax(r), 3)
        self.assertEqual(np.argmin(r), 1)

    def test_rank_normalize_constant(self):
        r = rank_normalize(np.ones(5))
        np.testing.assert_allclose(r, 0.5)

    def test_visual_novelty_inverts_similarity(self):
        sim = np.array([0.1, 0.4, 0.9, 0.2])
        nov = compute_visual_novelty(sim, smooth=False)
        np.testing.assert_allclose(nov, 1.0 - sim)

    def test_temporal_spike_compression(self):
        mafd = np.array([0.05, 0.08, 0.10, 0.07, 1.0, 0.06, 0.09])
        improved = compute_improved_temporal(mafd, log_scale=10.0, sigma=1.0)
        self.assertGreater(np.median(improved), 0.3)
        self.assertLessEqual(improved.max(), 1.0)
        self.assertGreaterEqual(improved.min(), 0.0)

    def test_interpolation_alignment(self):
        idx = np.array([0, 30, 60, 90])
        vals = np.array([0.0, 0.5, 1.0, 0.2])
        out = interpolate_to_frames(vals, idx, n_frames=100)
        self.assertEqual(len(out), 100)
        np.testing.assert_allclose(out[idx], vals)

    def test_knapsack_sum_removes_short_segment_bias(self):
        scores = np.zeros(100)
        scores[0:30] = 0.9
        scores[30:45] = 0.7
        scores[45:60] = 0.7
        scores[60:100] = 0.1
        segs = np.array([[0, 30], [30, 45], [45, 60], [60, 100]])

        mean_pred = summarize(scores, segs, portion=0.30)
        self.assertEqual(mean_pred[0:30].sum(), 0)
        self.assertEqual(mean_pred[30:60].sum(), 30)

        sum_pred = summarize_total_importance(scores, segs, portion=0.30)
        self.assertEqual(sum_pred[0:30].sum(), 30)
        self.assertEqual(sum_pred[30:60].sum(), 0)
        self.assertLessEqual(sum_pred.sum(), 30)

    def test_fusion_validation(self):
        a = np.array([0.2, 0.8])
        b = np.array([0.6, 0.4])
        np.testing.assert_allclose(fuse_scores(a, b, 0.5), [0.4, 0.6])
        with self.assertRaises(ValueError):
            fuse_scores(a, b, 1.5)

    def test_prf_edge_cases(self):
        ref = np.array([1, 1, 0, 0])
        self.assertEqual(prf(ref, ref), (1.0, 1.0, 1.0))
        self.assertEqual(prf(ref, np.zeros(4, dtype=int)), (0.0, 0.0, 0.0))


if __name__ == "__main__":
    unittest.main()
