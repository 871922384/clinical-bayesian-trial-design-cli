import json
import math
import os
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from clinical_bayes_trial_cli.beta_binomial import (  # noqa: E402
    PRIORS,
    bayes_factor,
    hpd_interval,
    load_arms,
    outcomes_from_trials,
    resolve_prior,
    summarize,
    summarize_arms,
)
from clinical_bayes_trial_cli.special import beta_pdf, betainc  # noqa: E402


class TestPriors(unittest.TestCase):
    def test_named_priors(self):
        self.assertEqual(resolve_prior("jeffreys"), (0.5, 0.5))
        self.assertEqual(resolve_prior("uniform"), (1.0, 1.0))
        self.assertEqual(resolve_prior("UNIFORM"), (1.0, 1.0))
        self.assertEqual(resolve_prior(None), (0.5, 0.5))

    def test_string_pair(self):
        self.assertEqual(resolve_prior("2,3"), (2.0, 3.0))

    def test_sequence_pair(self):
        self.assertEqual(resolve_prior([4, 5]), (4.0, 5.0))
        self.assertEqual(resolve_prior((0.5, 2.5)), (0.5, 2.5))

    def test_invalid(self):
        for bad in ("cauchy", "1,2,3", (1,), (0, 1), (1, -2), 3.0):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    resolve_prior(bad)

    def test_priors_table(self):
        self.assertIn("jeffreys", PRIORS)
        self.assertIn("uniform", PRIORS)


class TestSummarize(unittest.TestCase):
    def test_posterior_parameters_jeffreys(self):
        s = summarize(8, 20, 0.3, "jeffreys")
        self.assertEqual(s.posterior, (8.5, 12.5))
        self.assertAlmostEqual(s.mean, 8.5 / 21.0, places=15)
        self.assertAlmostEqual(s.sd, math.sqrt(8.5 * 12.5 / (21.0**2 * 22.0)), places=14)

    def test_posterior_parameters_uniform(self):
        s = summarize(3, 12, 0.25, "uniform")
        self.assertEqual(s.posterior, (4.0, 10.0))
        self.assertAlmostEqual(s.mean, 4.0 / 14.0, places=15)

    def test_median_uniform_prior(self):
        s = summarize(3, 12, 0.25, "uniform")
        self.assertAlmostEqual(s.median, 0.275275832486152, places=12)

    def test_mode_interior(self):
        s = summarize(8, 20, 0.3, "jeffreys")
        self.assertAlmostEqual(s.mode, 7.5 / 19.0, places=15)

    def test_mode_boundary_low(self):
        s = summarize(0, 8, 0.2, "jeffreys")
        self.assertEqual(s.mode, 0.0)

    def test_mode_boundary_high(self):
        s = summarize(10, 10, 0.5, "jeffreys")
        self.assertEqual(s.mode, 1.0)

    def test_mode_uniform_none(self):
        s = summarize(0, 0, 0.3, "uniform")
        self.assertIsNone(s.mode)

    def test_mode_bimodal_none(self):
        s = summarize(0, 0, 0.3, "jeffreys")
        self.assertIsNone(s.mode)

    def test_equal_tailed_interval(self):
        s = summarize(8, 20, 0.3, "jeffreys")
        self.assertAlmostEqual(betainc(8.5, 12.5, s.ci_low), 0.025, places=12)
        self.assertAlmostEqual(betainc(8.5, 12.5, s.ci_high), 0.975, places=12)
        self.assertAlmostEqual(s.ci_high - s.ci_low, 0.6160796836554037 - 0.2106294139280543, places=12)

    def test_hpd_mass(self):
        for k, n in [(8, 20), (1, 10), (18, 25), (0, 15), (15, 15)]:
            with self.subTest(k=k, n=n):
                s = summarize(k, n, 0.3, "jeffreys")
                mass = betainc(s.alpha_post, s.beta_post, s.hpd_high) - betainc(
                    s.alpha_post, s.beta_post, s.hpd_low
                )
                self.assertAlmostEqual(mass, 0.95, places=11)

    def test_hpd_shorter_than_equal_tailed(self):
        for k, n in [(8, 20), (2, 20), (18, 25)]:
            with self.subTest(k=k, n=n):
                s = summarize(k, n, 0.3, "jeffreys")
                self.assertLessEqual(
                    s.hpd_high - s.hpd_low, s.ci_high - s.ci_low + 1e-12
                )

    def test_hpd_equal_tailed_for_symmetric(self):
        s = summarize(5, 10, 0.5, "uniform")
        self.assertAlmostEqual(s.hpd_low, s.ci_low, places=10)
        self.assertAlmostEqual(s.hpd_high, s.ci_high, places=10)

    def test_prob_gt_p0_complement(self):
        s = summarize(8, 20, 0.3, "jeffreys")
        self.assertAlmostEqual(s.prob_gt_p0, 1.0 - betainc(8.5, 12.5, 0.3), places=14)
        self.assertGreater(s.prob_gt_p0, 0.5)

    def test_bayes_factor_definition(self):
        s = summarize(8, 20, 0.3, "jeffreys")
        expected = beta_pdf(0.3, 0.5, 0.5) / beta_pdf(0.3, 8.5, 12.5)
        self.assertAlmostEqual(s.bf10, expected, places=13)

    def test_bayes_factor_uniform(self):
        s = summarize(3, 12, 0.25, "uniform")
        expected = 1.0 / beta_pdf(0.25, 4.0, 10.0)
        self.assertAlmostEqual(s.bf10, expected, places=13)

    def test_bayes_factor_favours_alternative(self):
        self.assertGreater(bayes_factor(9, 20, 0.25), 1.0)
        self.assertLess(bayes_factor(2, 20, 0.25), 1.0)

    def test_log10_bf10(self):
        s = summarize(8, 20, 0.3, "jeffreys")
        self.assertAlmostEqual(s.log10_bf10, math.log10(s.bf10), places=13)

    def test_prior_posterior_identity_at_zero(self):
        s = summarize(0, 0, 0.3, "jeffreys")
        self.assertAlmostEqual(s.mean, 0.5, places=14)
        self.assertAlmostEqual(s.sd, math.sqrt(0.25 / 2.0), places=14)

    def test_ci_widens_with_level(self):
        narrow = summarize(8, 20, 0.3, "jeffreys", 0.8)
        wide = summarize(8, 20, 0.3, "jeffreys", 0.99)
        self.assertLess(narrow.ci_high - narrow.ci_low, wide.ci_high - wide.ci_low)

    def test_large_sample_stability(self):
        s = summarize(4500, 9000, 0.49, "jeffreys")
        self.assertAlmostEqual(s.mean, 0.5, places=14)
        self.assertTrue(math.isfinite(s.bf10))

    def test_as_dict_structure(self):
        s = summarize(8, 20, 0.3, "jeffreys")
        payload = s.as_dict()
        self.assertEqual(payload["engine"], "beta-binomial")
        self.assertEqual(payload["data"]["responders"], 8)
        self.assertEqual(payload["posterior"]["alpha"], 8.5)
        self.assertIn("hpd_interval", payload)
        self.assertEqual(payload["credible_interval"]["type"], "equal-tailed")
        json.dumps(payload)

    def test_invalid_responders(self):
        for k, n in [(21, 20), (-1, 20)]:
            with self.subTest(k=k, n=n):
                with self.assertRaises(ValueError):
                    summarize(k, n, 0.3)

    def test_invalid_n(self):
        with self.assertRaises(ValueError):
            summarize(0, -1, 0.3)

    def test_invalid_p0(self):
        for p0 in (0.0, 1.0, -0.1, 1.5):
            with self.subTest(p0=p0):
                with self.assertRaises(ValueError):
                    summarize(1, 10, p0)

    def test_invalid_level(self):
        with self.assertRaises(ValueError):
            summarize(1, 10, 0.3, "jeffreys", 1.0)

    def test_all_responders(self):
        s = summarize(20, 20, 0.3, "jeffreys")
        self.assertAlmostEqual(s.mean, 20.5 / 21.0, places=14)
        self.assertGreater(s.prob_gt_p0, 0.999)


class TestHPDEdges(unittest.TestCase):
    def test_lower_one_sided(self):
        lo, hi = hpd_interval(0.5, 8.5, 0.95)
        self.assertEqual(lo, 0.0)
        self.assertAlmostEqual(betainc(0.5, 8.5, hi), 0.95, places=13)

    def test_upper_one_sided(self):
        lo, hi = hpd_interval(8.5, 0.5, 0.95)
        self.assertEqual(hi, 1.0)
        self.assertAlmostEqual(1.0 - betainc(8.5, 0.5, lo), 0.95, places=13)

    def test_bimodal_returns_equal_tailed(self):
        lo, hi = hpd_interval(0.5, 0.5, 0.95)
        self.assertAlmostEqual(betainc(0.5, 0.5, hi), 0.975, places=12)
        self.assertAlmostEqual(betainc(0.5, 0.5, lo), 0.025, places=12)

    def test_uniform(self):
        lo, hi = hpd_interval(1, 1, 0.9)
        self.assertEqual(lo, 0.0)
        self.assertAlmostEqual(hi, 0.9, places=13)

    def test_invalid_level(self):
        with self.assertRaises(ValueError):
            hpd_interval(2, 3, 0.0)

    def test_hpd_contains_mode(self):
        s = summarize(8, 20, 0.3, "jeffreys")
        self.assertLessEqual(s.hpd_low, s.mode)
        self.assertGreaterEqual(s.hpd_high, s.mode)


class TestArms(unittest.TestCase):
    def test_outcomes_from_trials(self):
        self.assertEqual(outcomes_from_trials([1, 0, 1, 1]), (3, 4))
        self.assertEqual(outcomes_from_trials([True, False]), (1, 2))
        with self.assertRaises(ValueError):
            outcomes_from_trials([2])

    def test_load_json_file(self):
        rows = load_arms(os.path.join(ROOT, "examples", "beta_binomial_arms.json"))
        self.assertEqual(len(rows), 3)
        summaries = summarize_arms(rows, 0.3)
        self.assertEqual([s.arm for s in summaries], ["SYN-ARM-01", "SYN-ARM-02", "SYN-ARM-03"])
        self.assertEqual(summaries[1].responders, 14)

    def test_load_csv_file(self):
        rows = load_arms(os.path.join(ROOT, "examples", "beta_binomial_arms.csv"))
        self.assertEqual(len(rows), 3)
        self.assertEqual(rows[0]["arm"], "SYN-ARM-01")

    def test_load_inline_json(self):
        rows = load_arms('[{"arm": "SYN-X", "responders": 2, "n": 9}]')
        self.assertEqual(rows[0]["n"], 9)

    def test_trial_list_arm(self):
        rows = [{"arm": "SYN-TRIALS", "trials": [1, 0, 1]}]
        summary = summarize_arms(rows, 0.5)[0]
        self.assertEqual((summary.responders, summary.n), (2, 3))

    def test_missing_fields(self):
        with self.assertRaises(ValueError):
            summarize_arms([{"arm": "SYN-BAD"}], 0.5)

    def test_arm_specific_p0(self):
        rows = [{"arm": "SYN-A", "responders": 5, "n": 10, "p0": 0.6}]
        summary = summarize_arms(rows, 0.2)[0]
        self.assertEqual(summary.p0, 0.6)

    def test_temp_json_roundtrip(self):
        payload = {"arms": [{"arm": "SYN-TMP", "responders": 4, "n": 12}]}
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as handle:
            json.dump(payload, handle)
            path = handle.name
        try:
            rows = load_arms(path)
            self.assertEqual(rows[0]["responders"], 4)
        finally:
            os.unlink(path)

    def test_summarize_arms_defaults(self):
        rows = [{"arm": "SYN-D", "events": 6, "N": 20}]
        summary = summarize_arms(rows, 0.4)[0]
        self.assertEqual(summary.responders, 6)
        self.assertEqual(summary.n, 20)


if __name__ == "__main__":
    unittest.main()
