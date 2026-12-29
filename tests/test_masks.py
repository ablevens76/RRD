"""Unit tests for orthogonal spatial mask studio (Hadamard, MGS2, crosstalk, SVG)."""

from __future__ import annotations

import math
import unittest
import xml.etree.ElementTree as ET

from pattern_projector.masks import (
    analyze_masks,
    classical_gram_schmidt,
    generate_masks,
    generate_random_masks,
    gram_matrix,
    hadamard_matrix,
    is_power_of_two,
    modified_gram_schmidt,
    render_crosstalk_svg,
    welch_bound,
)


class TestHadamard(unittest.TestCase):
    def test_power_of_two_helper(self) -> None:
        for n in (1, 2, 4, 8, 16, 64):
            self.assertTrue(is_power_of_two(n))
        for bad in (0, -4, 3, 5, 6, 12, True, False):
            self.assertFalse(is_power_of_two(bad))

    def test_unnormalized_hadamard_satisfies_G_eq_nI(self) -> None:
        for n in (1, 2, 4, 8, 16):
            h = hadamard_matrix(n, normalized=False)
            g = gram_matrix(h)
            self.assertEqual(len(g), n)
            for i in range(n):
                for j in range(n):
                    expected = float(n) if i == j else 0.0
                    self.assertEqual(g[i][j], expected)
                    self.assertIn(h[i][j], (-1.0, 1.0))

    def test_normalized_hadamard_is_orthonormal_with_zero_crosstalk(self) -> None:
        h = hadamard_matrix(16, normalized=True, sequency_ordered=True)
        rep = analyze_masks(h)
        self.assertTrue(rep.is_orthogonal)
        self.assertTrue(rep.is_orthonormal)
        self.assertLess(rep.max_abs_offdiag, 1e-14)
        self.assertLess(rep.offdiag_frobenius_norm, 1e-14)
        self.assertLess(rep.identity_frobenius_error, 1e-14)
        self.assertAlmostEqual(rep.condition_number, 1.0, places=12)

    def test_walsh_sequency_ordering_is_monotonic(self) -> None:
        h = hadamard_matrix(8, normalized=False, sequency_ordered=True)
        sign_changes = [
            sum(1 for a, b in zip(row[:-1], row[1:]) if (a > 0) != (b > 0))
            for row in h
        ]
        self.assertEqual(sign_changes, list(range(8)))

    def test_non_power_of_two_rejected(self) -> None:
        for bad in (0, -2, 3, 6, 10, 1024):
            with self.assertRaises(ValueError):
                hadamard_matrix(bad)


class TestGramSchmidt(unittest.TestCase):
    def test_mgs2_residual_crosstalk_machine_precision(self) -> None:
        masks = generate_random_masks(num_masks=12, num_receivers=16, seed=123)
        rep = analyze_masks(masks)
        self.assertTrue(rep.is_orthonormal)
        self.assertLess(rep.max_abs_offdiag, 1e-13)
        self.assertLess(rep.offdiag_frobenius_norm, 1e-13)
        self.assertLess(rep.max_norm_error, 1e-13)
        self.assertAlmostEqual(rep.condition_number, 1.0, places=12)

    def test_mgs2_beats_cgs_on_ill_conditioned_lauchli_matrix(self) -> None:
        # Classic Lauchli matrix: severely ill-conditioned when eps is tiny.
        eps = 1e-7
        lauchli = [
            [1.0, eps, 0.0, 0.0],
            [1.0, 0.0, eps, 0.0],
            [1.0, 0.0, 0.0, eps],
        ]
        q_cgs = classical_gram_schmidt(lauchli)
        q_mgs2 = modified_gram_schmidt(lauchli, reorthogonalize=True)
        rep_cgs = analyze_masks(q_cgs)
        rep_mgs2 = analyze_masks(q_mgs2)
        self.assertLess(rep_mgs2.max_abs_offdiag, 1e-13)
        self.assertGreater(rep_cgs.max_abs_offdiag, rep_mgs2.max_abs_offdiag * 1e6)

    def test_rank_deficiency_and_overcomplete_rejected(self) -> None:
        dep = [[1.0, 2.0, 3.0], [2.0, 4.0, 6.0]]
        with self.assertRaises(ValueError):
            modified_gram_schmidt(dep)
        kept = modified_gram_schmidt(dep, drop_dependent=True)
        self.assertEqual(len(kept), 1)
        with self.assertRaises(ValueError):
            generate_random_masks(num_masks=5, num_receivers=4)

    def test_welch_bound_values(self) -> None:
        self.assertEqual(welch_bound(4, 4), 0.0)
        self.assertEqual(welch_bound(3, 8), 0.0)
        # m=6, K=3 -> sqrt(3 / (3*5)) = sqrt(1/5)
        self.assertAlmostEqual(welch_bound(6, 3), math.sqrt(1.0 / 5.0), places=12)

    def test_unnormalized_crosstalk_db_uses_coherence(self) -> None:
        # Both rows have norm 2.0, inner product 2.0 -> coherence 0.5 -> -6.0206 dB
        rep = analyze_masks([[2.0, 0.0], [1.0, math.sqrt(3.0)]])
        self.assertAlmostEqual(rep.mutual_coherence, 0.5, places=12)
        self.assertAlmostEqual(rep.crosstalk_db, 20.0 * math.log10(0.5), places=10)

    def test_generate_masks_determinism_and_svg_escaping(self) -> None:
        a = generate_masks("mgs2", num_receivers=6, num_masks=4, seed=99)
        b = generate_masks("mgs2", num_receivers=6, num_masks=4, seed=99)
        self.assertEqual(a, b)
        rep = analyze_masks(a)
        svg = render_crosstalk_svg(
            rep,
            title='Matrix <script>alert("x")</script>',
            labels=["<bad>", 'A"B', "M2", "M3"],
        )
        self.assertNotIn("<script>", svg)
        self.assertIn("&lt;script&gt;", svg)
        root = ET.fromstring(svg)
        self.assertTrue(root.tag.endswith("svg"))


if __name__ == "__main__":
    unittest.main()
