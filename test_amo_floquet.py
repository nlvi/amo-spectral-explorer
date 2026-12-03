"""Regression tests for periodic Floquet bonds and the sampled spectrum."""

import unittest
from math import cos, pi, sqrt

import numpy as np

import amo_spectrum as amo


class FloquetTests(unittest.TestCase):
    def test_q1_adds_both_hops_to_the_diagonal(self):
        for k in (0.0, 0.73, pi):
            with self.subTest(k=k):
                theta, lam = 0.13, 0.7
                expected = 2 * lam * cos(2 * pi * theta) + 2 * cos(k)
                np.testing.assert_allclose(
                    amo.amo_floquet_matrix(0, 1, theta, k, lam),
                    [[expected]],
                    atol=1e-12,
                )

    def test_q2_adds_interior_and_boundary_bonds(self):
        for theta, k, lam in (
            (0.0, 0.0, 1.0),
            (0.0, pi, 1.0),
            (0.25, pi, 1.0),
            (0.125, pi / 2, 0.7),
        ):
            with self.subTest(theta=theta, k=k, lam=lam):
                d = 2 * lam * cos(2 * pi * theta)
                h = amo.amo_floquet_matrix(1, 2, theta, k, lam)
                np.testing.assert_allclose(
                    h, [[d, 1 + np.exp(-1j * k)], [1 + np.exp(1j * k), -d]],
                    atol=1e-12,
                )
                radius = sqrt(max(0.0, d * d + 2 + 2 * cos(k)))
                np.testing.assert_allclose(
                    np.linalg.eigvalsh(h), [-radius, radius], atol=1e-12
                )

    def test_free_operator_matches_folded_dispersion(self):
        k = 0.83
        for q in range(1, 9):
            with self.subTest(q=q):
                expected = np.sort(2 * np.cos((k + 2 * pi * np.arange(q)) / q))
                h = amo.amo_floquet_matrix(1, q, 0.21, k, 0.0)
                np.testing.assert_allclose(np.linalg.eigvalsh(h), expected, atol=1e-12)

    def test_floquet_eigenvalues_satisfy_chambers_relation(self):
        theta, k, lam = 0.173, 1.13, 0.7
        for p, q in [(0, 1), (1, 2), (1, 3), (2, 5), (3, 7)]:
            with self.subTest(p=p, q=q):
                h = amo.amo_floquet_matrix(p, q, theta, k, lam)
                eigenvalues = np.linalg.eigvalsh(h)
                expected = 2 * cos(k) + 2 * lam**q * cos(2 * pi * q * theta)
                np.testing.assert_allclose(
                    amo.chambers_discriminant_values(p, q, lam, eigenvalues),
                    expected, atol=1e-10,
                )

    def test_q2_sample_and_chambers_agree_on_analytic_edges(self):
        lam = 0.7
        radius = 2 * sqrt(1 + lam**2)
        samples = amo.sampled_phase_union_spectrum(1, 2, lam, 4, 4)
        np.testing.assert_allclose(samples[[0, -1]], [-radius, radius], atol=1e-12)
        self.assertLess(np.min(np.abs(samples)), 1e-12)
        intervals = amo.chambers_phase_union_intervals(1, 2, lam, 1601)
        np.testing.assert_allclose(intervals, [[-radius, radius]], atol=1e-10)


if __name__ == "__main__":
    unittest.main()
