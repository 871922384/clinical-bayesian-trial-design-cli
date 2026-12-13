import json
import math
import os
import random
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from clinical_bayes_trial_cli.boin import (  # noqa: E402
    BOINBoundaries,
    boin_boundaries,
    default_scenarios,
    elimination_probability,
    operating_characteristics,
    simulate_trial,
)
from clinical_bayes_trial_cli.special import betainc  # noqa: E402


class TestBoundaries(unittest.TestCase):
    def test_known_lambdas_30(self):
        b = boin_boundaries(0.3)
        self.assertAlmostEqual(b.lambda_e, 0.236490685236468, places=13)
        self.assertAlmostEqual(b.lambda_d, 0.35851946464093, places=13)

    def test_known_lambdas_25(self):
        b = boin_boundaries(0.25)
        self.assertAlmostEqual(b.lambda_e, 0.196800870555487, places=13)
        self.assertAlmostEqual(b.lambda_d, 0.29839215237546, places=13)

    def test_ordering(self):
        for phi in (0.1, 0.2, 0.3, 0.45, 0.6):
            with self.subTest(phi=phi):
                b = boin_boundaries(phi)
                self.assertLess(b.lambda_e, phi)
                self.assertLess(phi, b.lambda_d)
                self.assertLessEqual(b.phi1, b.phi)
                self.assertGreaterEqual(b.phi2, b.phi)

    def test_default_anchors(self):
        b = boin_boundaries(0.3)
        self.assertAlmostEqual(b.phi1, 0.18, places=15)
        self.assertAlmostEqual(b.phi2, 0.42, places=15)

    def test_custom_anchors(self):
        b = boin_boundaries(0.3, phi1=0.15, phi2=0.45)
        self.assertAlmostEqual(b.phi1, 0.15)
        self.assertAlmostEqual(b.phi2, 0.45)
        self.assertNotAlmostEqual(b.lambda_e, boin_boundaries(0.3).lambda_e, places=4)

    def test_as_dict(self):
        payload = boin_boundaries(0.25).as_dict()
        self.assertEqual(payload["phi"], 0.25)
        self.assertEqual(len(payload["decision_table"]), 3)
        json.dumps(payload)

    def test_invalid_phi(self):
        for phi in (0.0, 1.0, -0.2, 1.4):
            with self.subTest(phi=phi):
                with self.assertRaises(ValueError):
                    boin_boundaries(phi)

    def test_invalid_anchors(self):
        with self.assertRaises(ValueError):
            boin_boundaries(0.3, phi1=0.4)
        with self.assertRaises(ValueError):
            boin_boundaries(0.3, phi1=0.1, phi2=0.2)
        with self.assertRaises(ValueError):
            boin_boundaries(0.3, phi2=1.0)

    def test_dataclass(self):
        b = BOINBoundaries(0.3, 0.18, 0.42, 0.236, 0.358)
        self.assertEqual(b.elimination_threshold, 0.95)


class TestElimination(unittest.TestCase):
    def test_known_value(self):
        self.assertAlmostEqual(elimination_probability(3, 6, 0.3), 0.873964, places=9)

    def test_matches_beta_tail(self):
        for y, n in [(0, 3), (2, 9), (7, 12)]:
            with self.subTest(y=y, n=n):
                self.assertAlmostEqual(
                    elimination_probability(y, n, 0.3),
                    1.0 - betainc(1 + y, 1 + n - y, 0.3),
                    places=14,
                )

    def test_monotone_in_events(self):
        values = [elimination_probability(y, 12, 0.3) for y in range(0, 13)]
        self.assertEqual(values, sorted(values))

    def test_empty_data(self):
        self.assertEqual(elimination_probability(0, 0, 0.3), 0.0)

    def test_high_events_eliminates(self):
        self.assertGreater(elimination_probability(9, 12, 0.3), 0.95)
        self.assertLess(elimination_probability(2, 12, 0.3), 0.95)


class TestSimulation(unittest.TestCase):
    def setUp(self):
        self.boundaries = boin_boundaries(0.3)
        self.scenario = [0.02, 0.05, 0.10, 0.20, 0.35]

    def test_reproducible(self):
        first = simulate_trial(self.scenario, self.boundaries, random.Random(11), 3, 30)
        second = simulate_trial(self.scenario, self.boundaries, random.Random(11), 3, 30)
        self.assertEqual(first[0], second[0])
        self.assertEqual(first[2], second[2])
        self.assertEqual([(s.n, s.dlt) for s in first[1]], [(s.n, s.dlt) for s in second[1]])

    def test_mtd_in_range(self):
        mtd, stats, treated = simulate_trial(
            self.scenario, self.boundaries, random.Random(5), 3, 30
        )
        self.assertGreaterEqual(mtd, 0)
        self.assertLess(mtd, len(self.scenario))
        self.assertLessEqual(treated, 30)

    def test_patients_conserved(self):
        _, stats, treated = simulate_trial(
            self.scenario, self.boundaries, random.Random(3), 3, 30
        )
        self.assertEqual(sum(s.n for s in stats), treated)

    def test_cohort_sizes(self):
        _, stats, treated = simulate_trial(
            self.scenario, self.boundaries, random.Random(3), 3, 30
        )
        self.assertEqual(treated, 30)
        self.assertTrue(all(s.n % 3 == 0 for s in stats))

    def test_zero_toxicity_escalates(self):
        mtd, _, _ = simulate_trial(
            [0.0, 0.0, 0.0], self.boundaries, random.Random(2), 3, 24
        )
        self.assertEqual(mtd, 2)

    def test_total_toxicity_stops(self):
        mtd, stats, _ = simulate_trial(
            [0.999, 0.999, 0.999], self.boundaries, random.Random(2), 3, 24
        )
        self.assertEqual(mtd, 0)
        self.assertLessEqual(sum(s.n for s in stats), 12)


class TestOperatingCharacteristics(unittest.TestCase):
    def setUp(self):
        self.boundaries = boin_boundaries(0.3)

    def test_structure(self):
        oc = operating_characteristics(
            default_scenarios(5), self.boundaries, n_trials=50, seed=1
        )
        self.assertEqual(oc["engine"], "boin-phase1")
        self.assertEqual(len(oc["scenarios"]), 3)
        self.assertEqual(len(oc["scenarios"][0]["doses"]), 5)
        json.dumps(oc)

    def test_selection_percentages(self):
        oc = operating_characteristics(
            default_scenarios(5), self.boundaries, n_trials=100, seed=2
        )
        for scenario in oc["scenarios"]:
            total = sum(d["mtd_selection_pct"] for d in scenario["doses"])
            self.assertLessEqual(total, 100.0 + 1e-9)
            self.assertGreaterEqual(total, 0.0)

    def test_patient_accounting(self):
        oc = operating_characteristics(
            default_scenarios(5), self.boundaries, n_trials=100, seed=3
        )
        for scenario in oc["scenarios"]:
            self.assertLessEqual(scenario["mean_patients_total"], 30.0 + 1e-9)
            self.assertGreaterEqual(scenario["mean_patients_total"], 0.0)
            self.assertLessEqual(scenario["mean_dlt_rate_pct"], 100.0)

    def test_deterministic(self):
        first = operating_characteristics(
            default_scenarios(5), self.boundaries, n_trials=60, seed=42
        )
        second = operating_characteristics(
            default_scenarios(5), self.boundaries, n_trials=60, seed=42
        )
        self.assertEqual(first, second)

    def test_seed_changes_results(self):
        first = operating_characteristics(
            default_scenarios(5), self.boundaries, n_trials=60, seed=1
        )
        second = operating_characteristics(
            default_scenarios(5), self.boundaries, n_trials=60, seed=2
        )
        self.assertNotEqual(first, second)

    def test_correct_dose_often_selected(self):
        oc = operating_characteristics(
            [[0.01, 0.02, 0.30, 0.50, 0.70]], self.boundaries, n_trials=400, seed=9
        )
        best = max(oc["scenarios"][0]["doses"], key=lambda d: d["mtd_selection_pct"])
        self.assertEqual(best["dose"], 3)

    def test_no_mtd_percentage(self):
        oc = operating_characteristics(
            [[0.6, 0.7, 0.8]], self.boundaries, n_trials=100, seed=4
        )
        scenario = oc["scenarios"][0]
        self.assertGreaterEqual(scenario["no_mtd_pct"], 0.0)
        self.assertLessEqual(scenario["no_mtd_pct"], 100.0)

    def test_custom_cohort(self):
        oc = operating_characteristics(
            default_scenarios(5), self.boundaries, n_trials=50, seed=8, cohort=2
        )
        self.assertEqual(oc["config"]["cohort"], 2)

    def test_max_n(self):
        oc = operating_characteristics(
            default_scenarios(5), self.boundaries, n_trials=50, seed=8, max_n=18
        )
        for scenario in oc["scenarios"]:
            self.assertLessEqual(scenario["mean_patients_total"], 18.0 + 1e-9)


class TestScenarios(unittest.TestCase):
    def test_default_scenarios(self):
        scenarios = default_scenarios()
        self.assertEqual(len(scenarios), 3)
        self.assertTrue(all(len(s) == 5 for s in scenarios))

    def test_default_scenarios_custom_doses(self):
        scenarios = default_scenarios(3)
        self.assertEqual(len(scenarios[0]), 3)
        self.assertLess(scenarios[0][0], scenarios[0][-1])

    def test_mismatched_lengths(self):
        with self.assertRaises(ValueError):
            operating_characteristics(
                [[0.1, 0.2], [0.1]], boin_boundaries(0.3), n_trials=10
            )

    def test_invalid_rates(self):
        with self.assertRaises(ValueError):
            operating_characteristics([[1.5]], boin_boundaries(0.3), n_trials=10)
        with self.assertRaises(ValueError):
            operating_characteristics([[-0.1]], boin_boundaries(0.3), n_trials=10)

    def test_empty(self):
        with self.assertRaises(ValueError):
            operating_characteristics([], boin_boundaries(0.3), n_trials=10)

    def test_invalid_trials(self):
        with self.assertRaises(ValueError):
            operating_characteristics(default_scenarios(), boin_boundaries(0.3), n_trials=0)

    def test_invalid_cohort(self):
        with self.assertRaises(ValueError):
            operating_characteristics(default_scenarios(), boin_boundaries(0.3), cohort=0)


if __name__ == "__main__":
    unittest.main()
