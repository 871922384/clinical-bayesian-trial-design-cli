import json
import math
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from clinical_bayes_trial_cli.assurance import (  # noqa: E402
    AssuranceResult,
    assurance,
    assurance_table,
    classical_power,
)


class TestClassicalPower(unittest.TestCase):
    def test_known_value(self):
        # Two-sided alpha=0.05, n=30/arm, sigma=1, delta=0.5
        self.assertAlmostEqual(classical_power(30, 1.0, 0.5, 0.05), 0.4906855676699692, places=13)

    def test_alpha_at_null(self):
        self.assertAlmostEqual(classical_power(50, 1.0, 0.0, 0.05), 0.05, places=13)
        self.assertAlmostEqual(classical_power(100, 2.0, 0.0, 0.10), 0.10, places=13)

    def test_increases_with_sample_size(self):
        values = [classical_power(n, 1.0, 0.5, 0.05) for n in (10, 20, 40, 80, 160)]
        self.assertEqual(values, sorted(values))

    def test_symmetry_in_effect(self):
        self.assertAlmostEqual(
            classical_power(40, 1.0, 0.4, 0.05),
            classical_power(40, 1.0, -0.4, 0.05),
            places=14,
        )

    def test_larger_alpha_more_power(self):
        self.assertGreater(
            classical_power(40, 1.0, 0.4, 0.10),
            classical_power(40, 1.0, 0.4, 0.05),
        )

    def test_invalid(self):
        with self.assertRaises(ValueError):
            classical_power(0, 1.0, 0.5)
        with self.assertRaises(ValueError):
            classical_power(10, 0.0, 0.5)
        with self.assertRaises(ValueError):
            classical_power(10, 1.0, 0.5, 1.5)


class TestAssurance(unittest.TestCase):
    def test_tau_zero_equals_power(self):
        for n in (20, 50, 100):
            with self.subTest(n=n):
                self.assertAlmostEqual(
                    assurance(n, 1.0, 0.5, 0.0, 0.05),
                    classical_power(n, 1.0, 0.5, 0.05),
                    places=14,
                )

    def test_known_value(self):
        self.assertAlmostEqual(assurance(30, 1.0, 0.5, 0.2, 0.05), 0.493631004796463, places=12)

    def test_increases_with_sample_size(self):
        values = [assurance(n, 1.0, 0.5, 0.2, 0.05) for n in (20, 40, 60, 100)]
        self.assertEqual(values, sorted(values))

    def test_large_prior_variance_changes_assurance(self):
        bayes = assurance(30, 1.0, 0.2, 0.5, 0.05)
        self.assertGreaterEqual(bayes, 0.0)
        self.assertLessEqual(bayes, 1.0)
        self.assertNotAlmostEqual(bayes, classical_power(30, 1.0, 0.2, 0.05), places=4)

    def test_small_prior_variance_close_to_power(self):
        self.assertAlmostEqual(
            assurance(60, 1.0, 0.5, 0.001, 0.05),
            classical_power(60, 1.0, 0.5, 0.05),
            places=5,
        )

    def test_quadrature_convergence(self):
        coarse = assurance(45, 1.2, 0.4, 0.3, 0.05, nodes=24)
        fine = assurance(45, 1.2, 0.4, 0.3, 0.05, nodes=96)
        self.assertAlmostEqual(coarse, fine, places=10)

    def test_as_dict(self):
        result = AssuranceResult(30, 1.0, 0.5, 0.2, 0.05, 0.49, 0.4936)
        payload = result.as_dict()
        self.assertEqual(payload["engine"], "assurance")
        self.assertEqual(payload["design_prior"]["mu0"], 0.5)
        json.dumps(payload)

    def test_invalid_tau(self):
        with self.assertRaises(ValueError):
            assurance(30, 1.0, 0.5, -0.1)

    def test_invalid_nodes(self):
        with self.assertRaises(ValueError):
            assurance(30, 1.0, 0.5, 0.2, nodes=4)

    def test_invalid_sigma(self):
        with self.assertRaises(ValueError):
            assurance(30, -1.0, 0.5, 0.2)

    def test_negative_sigma_power(self):
        with self.assertRaises(ValueError):
            classical_power(30, -0.5, 0.5)


class TestAssuranceTable(unittest.TestCase):
    def test_table_rows(self):
        rows = assurance_table([20, 40, 60], 1.0, 0.5, 0.2, 0.05)
        self.assertEqual([row["n_per_arm"] for row in rows], [20, 40, 60])
        for row in rows:
            self.assertAlmostEqual(
                row["difference"], row["assurance"] - row["power"], places=14
            )

    def test_table_monotone(self):
        rows = assurance_table([10, 30, 60, 120], 1.0, 0.5, 0.15, 0.05)
        powers = [row["power"] for row in rows]
        self.assertEqual(powers, sorted(powers))

    def test_table_json(self):
        rows = assurance_table([30], 1.0, 0.5, 0.2, 0.05)
        json.dumps(rows)


if __name__ == "__main__":
    unittest.main()
