import math
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from clinical_bayes_trial_cli.ppos import (  # noqa: E402
    PPoSResult,
    posterior_prob_gt,
    ppos,
    predictive_pmf,
)
from clinical_bayes_trial_cli.special import betainc  # noqa: E402


class TestPredictive(unittest.TestCase):
    def test_pmf_sums_to_one(self):
        for a, b, n2 in [(1, 1, 5), (2.5, 4.5, 10), (0.5, 0.5, 3), (10, 2, 8)]:
            with self.subTest(a=a, b=b, n2=n2):
                total = math.fsum(predictive_pmf(k, n2, a, b) for k in range(n2 + 1))
                self.assertAlmostEqual(total, 1.0, places=12)

    def test_pmf_uniform_prior_matches_binomial(self):
        # A uniform prior makes the posterior predictive uniform over k2.
        for n2 in (1, 4, 9):
            expected = 1.0 / (n2 + 1)
            for k in range(n2 + 1):
                with self.subTest(n2=n2, k=k):
                    self.assertAlmostEqual(predictive_pmf(k, n2, 1, 1), expected, places=13)

    def test_pmf_out_of_range(self):
        self.assertEqual(predictive_pmf(-1, 5, 1, 1), 0.0)
        self.assertEqual(predictive_pmf(6, 5, 1, 1), 0.0)

    def test_posterior_prob_gt(self):
        self.assertAlmostEqual(posterior_prob_gt(1, 1, 0.5), 0.5, places=15)
        self.assertAlmostEqual(
            posterior_prob_gt(3, 2, 0.4), 1.0 - betainc(3, 2, 0.4), places=14
        )


class TestPPoS(unittest.TestCase):
    def test_basic_range(self):
        result = ppos(8, 20, 40, 0.3, 0.95)
        self.assertGreaterEqual(result.ppos, 0.0)
        self.assertLessEqual(result.ppos, 1.0)
        self.assertEqual(result.n2, 20)

    def test_manual_sum(self):
        result = ppos(1, 3, 5, 0.5, 0.9, "uniform", include_grid=True)
        a, b = 2.0, 3.0
        n2 = 2
        expected = math.fsum(
            predictive_pmf(k2, n2, a, b)
            for k2 in range(n2 + 1)
            if posterior_prob_gt(a + k2, b + n2 - k2, 0.5) >= 0.9
        )
        self.assertAlmostEqual(result.ppos, expected, places=14)

    def test_k2_min_threshold(self):
        result = ppos(8, 20, 40, 0.3, 0.95)
        self.assertIsNotNone(result.k2_min)
        k2 = result.k2_min
        self.assertGreaterEqual(posterior_prob_gt(8.5 + k2, 12.5 + 20 - k2, 0.3), 0.95)
        if k2 > 0:
            self.assertLess(posterior_prob_gt(8.5 + k2 - 1, 12.5 + 20 - k2 + 1, 0.3), 0.95)

    def test_ppos_equals_tail_probability(self):
        result = ppos(8, 20, 40, 0.3, 0.95)
        expected = math.fsum(
            predictive_pmf(k, 20, 8.5, 12.5) for k in range(result.k2_min, 21)
        )
        self.assertAlmostEqual(result.ppos, expected, places=14)

    def test_monotone_in_responders(self):
        values = [ppos(k, 20, 40, 0.3, 0.95).ppos for k in (4, 6, 8, 10, 14)]
        self.assertEqual(values, sorted(values))

    def test_monotone_in_gamma(self):
        values = [ppos(8, 20, 40, 0.3, g).ppos for g in (0.7, 0.8, 0.9, 0.95, 0.99)]
        self.assertEqual(values, sorted(values, reverse=True))

    def test_gamma_near_zero_almost_sure(self):
        self.assertGreater(ppos(8, 20, 40, 0.3, 1e-9).ppos, 0.999)

    def test_high_gamma_zero(self):
        self.assertLess(ppos(2, 20, 40, 0.3, 0.999999).ppos, 1e-6)

    def test_no_future_patients_success(self):
        result = ppos(20, 25, 25, 0.6, 0.95)
        self.assertEqual(result.n2, 0)
        self.assertEqual(result.ppos, 1.0)
        self.assertEqual(result.k2_min, 0)

    def test_no_future_patients_failure(self):
        result = ppos(12, 25, 25, 0.6, 0.95)
        self.assertEqual(result.ppos, 0.0)
        self.assertIsNone(result.k2_min)

    def test_grid_rows(self):
        result = ppos(8, 20, 40, 0.3, 0.95, include_grid=True)
        self.assertEqual(len(result.rows), 21)
        self.assertEqual(result.rows[0]["k2"], 0)
        self.assertEqual(result.rows[-1]["k2"], 20)
        self.assertTrue(all("predicted_prob" in row for row in result.rows))

    def test_grid_limit(self):
        result = ppos(8, 20, 40, 0.3, 0.95, include_grid=True, grid_limit=5)
        self.assertEqual(len(result.rows), 5)

    def test_no_grid(self):
        result = ppos(8, 20, 40, 0.3, 0.95, include_grid=False)
        self.assertEqual(result.rows, [])

    def test_uniform_prior(self):
        result = ppos(8, 20, 40, 0.3, 0.95, "uniform")
        self.assertEqual(result.prior, (1.0, 1.0))
        self.assertEqual(result.final_alpha, 9.0)

    def test_custom_prior(self):
        result = ppos(8, 20, 40, 0.3, 0.95, (2.0, 3.0))
        self.assertEqual(result.prior, (2.0, 3.0))
        self.assertAlmostEqual(result.final_alpha, 10.0)

    def test_as_dict(self):
        result = ppos(8, 20, 40, 0.3, 0.95)
        payload = result.as_dict()
        self.assertEqual(payload["engine"], "ppos")
        self.assertEqual(payload["planned_total"], 40)
        self.assertIn("grid", payload)
        self.assertEqual(payload["grid"][0]["k2"], 0)

    def test_invalid_total(self):
        with self.assertRaises(ValueError):
            ppos(8, 20, 15, 0.3, 0.95)

    def test_invalid_responders(self):
        with self.assertRaises(ValueError):
            ppos(21, 20, 40, 0.3, 0.95)

    def test_invalid_gamma(self):
        for gamma in (0.0, 1.0, -0.1):
            with self.subTest(gamma=gamma):
                with self.assertRaises(ValueError):
                    ppos(8, 20, 40, 0.3, gamma)

    def test_invalid_p0(self):
        with self.assertRaises(ValueError):
            ppos(8, 20, 40, 0.0, 0.95)

    def test_zero_interim(self):
        result = ppos(0, 0, 30, 0.3, 0.95, "uniform")
        self.assertGreater(result.ppos, 0.0)
        self.assertLess(result.ppos, 1.0)
        self.assertAlmostEqual(result.current_prob, 0.7, places=14)

    def test_large_design(self):
        result = ppos(30, 100, 300, 0.25, 0.975)
        self.assertGreater(result.ppos, 0.0)
        self.assertLess(result.ppos, 1.0)

    def test_dataclass_fields(self):
        result = ppos(8, 20, 40, 0.3, 0.95)
        self.assertIsInstance(result, PPoSResult)
        self.assertAlmostEqual(result.current_prob, 1.0 - betainc(8.5, 12.5, 0.3), places=14)


if __name__ == "__main__":
    unittest.main()
