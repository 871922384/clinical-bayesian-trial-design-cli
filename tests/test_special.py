import math
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from clinical_bayes_trial_cli.special import (  # noqa: E402
    beta_log_pdf,
    beta_pdf,
    beta_quantile,
    betainc,
    binom_cdf,
    binom_pmf,
    gauss_hermite,
    lbeta,
    norm_cdf,
    norm_ppf,
)


class TestIncompleteBeta(unittest.TestCase):
    def test_known_values(self):
        cases = [
            (1.0, 1.0, 0.5, 0.5),
            (2.0, 3.0, 0.4, 0.5248),
            (3.0, 2.0, 0.4, 0.1792),
            (0.5, 0.5, 0.5, 0.5),
            (2.0, 2.0, 0.5, 0.5),
            (5.0, 1.0, 0.3, 0.3**5),
        ]
        for a, b, x, expected in cases:
            with self.subTest(a=a, b=b, x=x):
                self.assertAlmostEqual(betainc(a, b, x), expected, places=12)

    def test_symmetry(self):
        for a, b, x in [
            (0.5, 0.5, 0.1),
            (2.0, 5.0, 0.3),
            (10.0, 3.0, 0.9),
            (7.5, 2.5, 0.55),
        ]:
            with self.subTest(a=a, b=b, x=x):
                self.assertAlmostEqual(
                    betainc(a, b, x), 1.0 - betainc(b, a, 1.0 - x), places=14
                )

    def test_boundaries(self):
        self.assertEqual(betainc(2, 3, 0.0), 0.0)
        self.assertEqual(betainc(2, 3, 1.0), 1.0)
        self.assertEqual(betainc(2, 3, -1.0), 0.0)
        self.assertEqual(betainc(2, 3, 2.0), 1.0)

    def test_invalid_parameters(self):
        with self.assertRaises(ValueError):
            betainc(0.0, 1.0, 0.5)
        with self.assertRaises(ValueError):
            betainc(1.0, -1.0, 0.5)

    def test_extreme_tails(self):
        self.assertLess(betainc(50, 50, 0.01), 1e-40)
        self.assertGreaterEqual(betainc(50, 50, 0.99), 1.0 - 1e-15)
        self.assertAlmostEqual(betainc(1e-2, 1e-2, 0.5), 0.5, places=12)


class TestBetaQuantile(unittest.TestCase):
    def test_roundtrip(self):
        for a, b in [(0.5, 0.5), (1.0, 1.0), (2.0, 3.0), (10.0, 20.0), (0.3, 5.0)]:
            for p in (0.001, 0.025, 0.25, 0.5, 0.75, 0.975, 0.999):
                with self.subTest(a=a, b=b, p=p):
                    x = beta_quantile(a, b, p)
                    self.assertAlmostEqual(betainc(a, b, x), p, places=12)

    def test_median_beta_symmetric(self):
        self.assertAlmostEqual(beta_quantile(5, 5, 0.5), 0.5, places=14)

    def test_boundaries(self):
        self.assertEqual(beta_quantile(2, 3, 0.0), 0.0)
        self.assertEqual(beta_quantile(2, 3, 1.0), 1.0)

    def test_uniform(self):
        for p in (0.1, 0.37, 0.9):
            self.assertAlmostEqual(beta_quantile(1, 1, p), p, places=15)

    def test_monotone(self):
        values = [beta_quantile(2.5, 4.5, p) for p in (0.1, 0.3, 0.5, 0.7, 0.9)]
        self.assertEqual(values, sorted(values))

    def test_invalid(self):
        with self.assertRaises(ValueError):
            beta_quantile(-1, 2, 0.5)


class TestBetaDensity(unittest.TestCase):
    def test_normalization(self):
        a, b = 2.5, 4.0
        n = 2000
        total = 0.0
        for i in range(n + 1):
            x = i / n
            weight = 0.5 if i in (0, n) else (4.0 if i % 2 == 1 else 2.0)
            total += weight * beta_pdf(x, a, b)
        total *= 1.0 / n / 3.0
        self.assertAlmostEqual(total, 1.0, places=7)

    def test_log_consistency(self):
        for x in (0.05, 0.5, 0.95):
            self.assertAlmostEqual(
                math.log(beta_pdf(x, 3, 4)), beta_log_pdf(x, 3, 4), places=13
            )

    def test_boundary_density(self):
        self.assertEqual(beta_pdf(0.0, 2, 3), 0.0)
        self.assertEqual(beta_pdf(1.0, 2, 3), 0.0)
        self.assertEqual(beta_log_pdf(0.0, 2, 3), -math.inf)

    def test_lbeta(self):
        self.assertAlmostEqual(lbeta(1, 1), 0.0, places=15)
        self.assertAlmostEqual(lbeta(2, 3), math.log(1.0 / 12.0), places=14)
        with self.assertRaises(ValueError):
            lbeta(0, 1)


class TestBinomial(unittest.TestCase):
    def test_pmf_sums_to_one(self):
        for n in (1, 5, 20, 50):
            for p in (0.01, 0.2, 0.5, 0.87):
                with self.subTest(n=n, p=p):
                    total = math.fsum(binom_pmf(k, n, p) for k in range(n + 1))
                    self.assertAlmostEqual(total, 1.0, places=13)

    def test_pmf_known(self):
        self.assertAlmostEqual(binom_pmf(2, 5, 0.5), 10 / 32, places=15)
        self.assertAlmostEqual(binom_pmf(0, 10, 0.2), 0.8**10, places=15)

    def test_cdf_matches_sum(self):
        for k in (0, 1, 5, 9, 10):
            with self.subTest(k=k):
                total = math.fsum(binom_pmf(i, 10, 0.3) for i in range(k + 1))
                self.assertAlmostEqual(binom_cdf(k, 10, 0.3), total, places=13)

    def test_cdf_edges(self):
        self.assertEqual(binom_cdf(-1, 10, 0.3), 0.0)
        self.assertEqual(binom_cdf(10, 10, 0.3), 1.0)
        self.assertEqual(binom_cdf(0, 10, 0.0), 1.0)
        self.assertEqual(binom_cdf(0, 10, 1.0), 0.0)

    def test_pmf_degenerate(self):
        self.assertEqual(binom_pmf(0, 5, 0.0), 1.0)
        self.assertEqual(binom_pmf(5, 5, 1.0), 1.0)
        self.assertEqual(binom_pmf(3, 5, 0.0), 0.0)
        self.assertEqual(binom_pmf(3, 5, 1.0), 0.0)
        self.assertEqual(binom_pmf(-1, 5, 0.5), 0.0)
        self.assertEqual(binom_pmf(6, 5, 0.5), 0.0)


class TestNormal(unittest.TestCase):
    def test_cdf_known(self):
        self.assertAlmostEqual(norm_cdf(0.0), 0.5, places=16)
        self.assertAlmostEqual(norm_cdf(1.959963984540054), 0.975, places=14)
        self.assertAlmostEqual(norm_cdf(-1.0), 0.15865525393145707, places=15)

    def test_ppf_known(self):
        self.assertAlmostEqual(norm_ppf(0.5), 0.0, places=15)
        self.assertAlmostEqual(norm_ppf(0.975), 1.959963984540054, places=13)
        self.assertAlmostEqual(norm_ppf(0.025), -1.959963984540054, places=13)

    def test_roundtrip(self):
        for p in (1e-8, 0.001, 0.3, 0.5, 0.84, 0.999):
            with self.subTest(p=p):
                self.assertAlmostEqual(norm_cdf(norm_ppf(p)), p, places=13)

    def test_tails(self):
        self.assertLess(norm_ppf(1e-12), -6.0)
        self.assertGreater(norm_ppf(1 - 1e-12), 6.0)
        self.assertEqual(norm_ppf(0.0), -math.inf)
        self.assertEqual(norm_ppf(1.0), math.inf)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            norm_ppf(1.5)


class TestGaussHermite(unittest.TestCase):
    def test_weight_sum(self):
        for n in (1, 2, 3, 4, 8, 16, 32, 64, 128):
            with self.subTest(n=n):
                _, weights = gauss_hermite(n)
                self.assertAlmostEqual(math.fsum(weights), math.sqrt(math.pi), places=13)

    def test_second_moment(self):
        expected = math.sqrt(math.pi) / 2.0
        for n in (2, 4, 8, 16, 32, 64):
            with self.subTest(n=n):
                nodes, weights = gauss_hermite(n)
                self.assertAlmostEqual(
                    math.fsum(w * x * x for x, w in zip(nodes, weights)),
                    expected,
                    places=13,
                )

    def test_fourth_moment(self):
        expected = 3.0 * math.sqrt(math.pi) / 4.0
        for n in (4, 8, 16, 32):
            with self.subTest(n=n):
                nodes, weights = gauss_hermite(n)
                self.assertAlmostEqual(
                    math.fsum(w * x**4 for x, w in zip(nodes, weights)),
                    expected,
                    places=12,
                )

    def test_symmetry(self):
        nodes, weights = gauss_hermite(20)
        for x, w, y, v in zip(nodes, weights, reversed(nodes), reversed(weights)):
            self.assertAlmostEqual(x, -y, places=14)
            self.assertAlmostEqual(w, v, places=14)

    def test_sorted(self):
        nodes, _ = gauss_hermite(9)
        self.assertEqual(list(nodes), sorted(nodes))

    def test_invalid(self):
        with self.assertRaises(ValueError):
            gauss_hermite(0)

    def test_cached(self):
        self.assertIs(gauss_hermite(12), gauss_hermite(12))


if __name__ == "__main__":
    unittest.main()
