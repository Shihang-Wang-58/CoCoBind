"""Regression checks for the ranking conventions used by the paper evaluator."""
import unittest

import numpy as np
from rdkit.ML.Scoring.Scoring import CalcBEDROC

from cocobind.metrics import compute_bedroc20, compute_interaction_metrics, compute_site_metrics


class RankingTests(unittest.TestCase):
    def test_bedroc_preserves_test_row_order_for_ties(self):
        labels = np.array([0, 1, 1, 0])
        scores = np.array([0.9, 0.9, 0.5, 0.5])
        expected = CalcBEDROC([[0], [1], [1], [0]], 0, 20.0)
        reversed_ties = CalcBEDROC([[1], [0], [0], [1]], 0, 20.0)
        self.assertAlmostEqual(compute_bedroc20(labels, scores), expected)
        self.assertNotAlmostEqual(expected, reversed_ties)

    def test_site_topk_uses_ascending_nucleotide_position_for_ties(self):
        result = compute_site_metrics([np.array([1, 1, 0, 0])],
                                      [np.ones(4)], np.array([1]), topk_values=[2])
        self.assertEqual(result["site_topk2_precision"], 1.0)
        self.assertEqual(result["site_topk2_recall"], 1.0)

    def test_auprc_is_average_precision(self):
        result = compute_interaction_metrics(np.array([1, 0, 1]), np.array([0.9, 0.8, 0.7]))
        self.assertAlmostEqual(result["int_aupr"], 5 / 6)


if __name__ == "__main__":
    unittest.main()
