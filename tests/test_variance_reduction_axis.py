"""Regression of per-series variance reduction using released event016 data."""
from pathlib import Path
import unittest
import numpy as np
from bayes2mt import io, moments

DATA = Path(__file__).resolve().parents[1] / "examples/data/event016/tauc_table.csv"


class VarianceReductionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        table = io.read_tauc_table(DATA)
        groups = [table.loc[table.phase == phase, "tauc"].to_numpy()
                  for phase in ("P", "S")]
        count = min(map(len, groups))
        assert count > 1
        cls.obs = np.stack([group[:count] for group in groups])

    @staticmethod
    def reference(obs, pred):
        return np.array([
            100.0 * (1.0 - sum((actual - estimated) ** 2 for actual, estimated in zip(o, p))
                     / sum((actual - sum(o) / len(o)) ** 2 for actual in o))
            for o, p in zip(obs.tolist(), pred.tolist())
        ])

    def test_per_series_mean_baseline_is_zero(self):
        pred = np.broadcast_to(self.obs.mean(axis=-1, keepdims=True), self.obs.shape)
        np.testing.assert_allclose(moments.variance_reduction(self.obs, pred), [0, 0], atol=1e-10)

    def test_independent_rows_match_scalar_reference(self):
        pred = self.obs * np.array([[0.95], [1.12]])
        expected = self.reference(self.obs, pred)
        np.testing.assert_allclose(moments.variance_reduction(self.obs, pred), expected, atol=1e-10)

    def test_repeating_batch_does_not_change_row_scores(self):
        pred = 0.9 * self.obs
        expected = moments.variance_reduction(self.obs, pred)
        actual = moments.variance_reduction(np.tile(self.obs, (2, 1)), np.tile(pred, (2, 1)))
        np.testing.assert_allclose(actual, np.tile(expected, 2), atol=1e-10)

    def test_same_one_dimensional_observations_can_score_two_predictions(self):
        obs = self.obs[0]
        pred = np.stack([obs, np.full_like(obs, obs.mean())])
        np.testing.assert_allclose(moments.variance_reduction(obs, pred), [100, 0], atol=1e-10)

    def test_single_series_matches_reference(self):
        obs = self.obs[0]
        pred = obs * 0.9
        expected = self.reference(obs[None, :], pred[None, :])[0]
        self.assertAlmostEqual(float(moments.variance_reduction(obs, pred)), expected, places=10)
