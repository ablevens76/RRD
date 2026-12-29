"""Unit tests for tie-safe ROC/AUC, confusion matrix, SNR/RMSE/MAE, and parity engine."""

from __future__ import annotations

import math
import random
import unittest
import xml.etree.ElementTree as ET

from pattern_projector.metrics import (
    confusion_matrix,
    mae,
    mann_whitney_auc,
    max_abs_error,
    render_roc_svg,
    rmse,
    roc_auc,
    roc_curve,
    run_parity_check,
    snr_db,
    snr_from_reference,
)


class TestROCAUC(unittest.TestCase):
    def test_perfect_classifier_is_1_0(self) -> None:
        res = roc_curve([0.9, 0.95, 1.0], [0.0, 0.1, 0.2])
        self.assertAlmostEqual(res.auc, 1.0, places=12)
        self.assertEqual((res.fpr[0], res.tpr[0]), (0.0, 0.0))
        self.assertEqual((res.fpr[-1], res.tpr[-1]), (1.0, 1.0))
        self.assertAlmostEqual(res.youden_j, 1.0, places=12)

    def test_inverted_classifier_is_0_0(self) -> None:
        self.assertAlmostEqual(roc_auc([0.1, 0.2], [0.8, 0.9]), 0.0, places=12)

    def test_all_tied_scores_equals_0_5_regression(self) -> None:
        # Legacy PPBB html_report.py returned 0.0 here due to missing (0,0) anchor!
        pos = [0.5, 0.5, 0.5]
        neg = [0.5, 0.5, 0.5]
        self.assertAlmostEqual(roc_auc(pos, neg), 0.5, places=12)
        self.assertAlmostEqual(mann_whitney_auc(pos, neg), 0.5, places=12)

    def test_missing_zero_zero_anchor_regression(self) -> None:
        # Legacy PPBB html_report.py returned 0.5 instead of 0.75 on this exact tie pattern!
        pos = [0.8, 0.8]
        neg = [0.5, 0.8]
        self.assertAlmostEqual(roc_auc(pos, neg), 0.75, places=12)
        self.assertAlmostEqual(mann_whitney_auc(pos, neg), 0.75, places=12)

    def test_random_and_heavy_ties_match_mann_whitney(self) -> None:
        rng = random.Random(2026)
        for _ in range(25):
            # Quantize to force lots of ties.
            pos = [round(rng.uniform(0.0, 1.0), 1) for _ in range(30)]
            neg = [round(rng.uniform(0.0, 1.0), 1) for _ in range(35)]
            self.assertAlmostEqual(roc_auc(pos, neg), mann_whitney_auc(pos, neg), places=12)

    def test_single_class_and_nan_rejected(self) -> None:
        with self.assertRaises(ValueError):
            roc_curve([1.0], [])
        with self.assertRaises(ValueError):
            roc_curve([float("nan")], [0.1])


class TestConfusionAndSignalMetrics(unittest.TestCase):
    def test_confusion_matrix_exact(self) -> None:
        y_true = [1, 1, 1, 0, 0, 0]
        y_scores = [0.9, 0.8, 0.3, 0.7, 0.2, 0.1]
        cm = confusion_matrix(y_true, y_scores, threshold=0.5)
        self.assertEqual((cm.tp, cm.fn, cm.fp, cm.tn), (2, 1, 1, 2))
        self.assertAlmostEqual(cm.accuracy, 4.0 / 6.0, places=12)
        self.assertAlmostEqual(cm.precision, 2.0 / 3.0, places=12)
        self.assertAlmostEqual(cm.recall, 2.0 / 3.0, places=12)
        self.assertAlmostEqual(cm.f1, 2.0 / 3.0, places=12)
        self.assertAlmostEqual(cm.mcc, 1.0 / 3.0, places=12)

    def test_snr_rmse_mae(self) -> None:
        self.assertAlmostEqual(snr_db([1.0, 1.0], [0.1, 0.1]), 20.0, places=10)
        self.assertEqual(snr_db([1.0, 2.0], [0.0, 0.0]), math.inf)
        self.assertEqual(snr_db([0.0, 0.0], [1.0, 1.0]), -math.inf)
        self.assertAlmostEqual(rmse([1.0, 2.0], [1.0, 4.0]), math.sqrt(2.0), places=12)
        self.assertAlmostEqual(mae([1.0, 2.0], [2.0, 5.0]), 2.0, places=12)
        self.assertAlmostEqual(max_abs_error([1.0, 2.0], [2.0, 5.0]), 3.0, places=12)
        self.assertAlmostEqual(snr_from_reference([10.0, 10.0], [11.0, 9.0]), 20.0, places=10)

    def test_parity_engine_passes_without_gcc(self) -> None:
        rep = run_parity_check(num_receivers=8, num_masks=8, seed=42, method="hadamard", include_c=True)
        self.assertTrue(rep["all_passed"])
        by_name = {b["backend"]: b for b in rep["backends"]}
        self.assertEqual(by_name["python-float32"]["status"], "passed")
        self.assertEqual(by_name["dsp-q15-fixed"]["status"], "passed")
        self.assertIn(by_name["c99-gcc"]["status"], ("passed", "skipped"))
        self.assertIn(by_name["numpy-float64"]["status"], ("passed", "skipped"))

    def test_roc_svg_is_valid_xml(self) -> None:
        res = roc_curve([0.7, 0.9, 0.8], [0.1, 0.3, 0.4])
        svg = render_roc_svg([("Mask<0>", res)])
        self.assertNotIn("<0>", svg)
        root = ET.fromstring(svg)
        self.assertTrue(root.tag.endswith("svg"))


if __name__ == "__main__":
    unittest.main()
