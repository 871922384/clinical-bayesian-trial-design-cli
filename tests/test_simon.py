import math
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from clinical_bayes_trial_cli.simon import (  # noqa: E402
    SimonDesign,
    evaluate_design,
    simon_design,
)
from clinical_bayes_trial_cli.special import binom_cdf, binom_pmf  # noqa: E402

PARAMETER_SETS = [
    (0.05, 0.25, 0.05, 0.10, 40),
    (0.20, 0.40, 0.05, 0.20, 50),
    (0.35, 0.55, 0.10, 0.20, 45),
]


class TestKnownDesigns(unittest.TestCase):
    def test_textbook_design_05_25(self):
        result = simon_design(0.05, 0.25, 0.05, 0.10, max_n=40)
        optimal = result["optimal"]
        self.assertEqual(
            (optimal["n1"], optimal["r1"], optimal["r"], optimal["N"]), (9, 0, 4, 30)
        )
        self.assertAlmostEqual(optimal["EN_p0"], 16.7647623957831, places=10)

    def test_textbook_minimax_05_25(self):
        result = simon_design(0.05, 0.25, 0.05, 0.10, max_n=40)
        minimax = result["minimax"]
        self.assertEqual(
            (minimax["n1"], minimax["r1"], minimax["r"], minimax["N"]), (15, 0, 4, 25)
        )

    def test_optimal_20_40(self):
        result = simon_design(0.20, 0.40, 0.05, 0.20, max_n=50)
        optimal = result["optimal"]
        self.assertEqual(
            (optimal["n1"], optimal["r1"], optimal["r"], optimal["N"]), (13, 3, 13, 43)
        )

    def test_minimax_20_40(self):
        result = simon_design(0.20, 0.40, 0.05, 0.20, max_n=50)
        self.assertEqual(result["minimax"]["N"], 33)


class TestDesignProperties(unittest.TestCase):
    def test_constraints(self):
        for p0, p1, alpha, beta, max_n in PARAMETER_SETS:
            with self.subTest(p0=p0, p1=p1):
                result = simon_design(p0, p1, alpha, beta, max_n=max_n)
                for kind in ("optimal", "minimax"):
                    design = result[kind]
                    self.assertLessEqual(design["alpha_actual"], alpha + 1e-15)
                    self.assertGreaterEqual(design["power_actual"], 1.0 - beta - 1e-15)
                    self.assertLessEqual(design["N"], max_n)
                    self.assertLess(design["n1"], design["N"])
                    self.assertLessEqual(design["r1"], design["n1"])
                    self.assertGreater(design["r"], design["r1"])
                    self.assertLessEqual(design["r"], design["N"])

    def test_EN_formula(self):
        result = simon_design(0.2, 0.4, 0.05, 0.2, max_n=50)
        design = result["optimal"]
        expected = design["n1"] + (1.0 - design["PET_p0"]) * design["n2"]
        self.assertAlmostEqual(design["EN_p0"], expected, places=12)

    def test_PET_formula(self):
        result = simon_design(0.2, 0.4, 0.05, 0.2, max_n=50)
        design = result["optimal"]
        self.assertAlmostEqual(
            design["PET_p0"], binom_cdf(design["r1"], design["n1"], 0.2), places=14
        )

    def test_optimal_en_not_worse(self):
        for p0, p1, alpha, beta, max_n in PARAMETER_SETS:
            with self.subTest(p0=p0):
                result = simon_design(p0, p1, alpha, beta, max_n=max_n)
                self.assertLessEqual(
                    result["optimal"]["EN_p0"], result["minimax"]["EN_p0"] + 1e-12
                )

    def test_minimax_n_not_worse(self):
        for p0, p1, alpha, beta, max_n in PARAMETER_SETS:
            with self.subTest(p0=p0):
                result = simon_design(p0, p1, alpha, beta, max_n=max_n)
                self.assertLessEqual(
                    result["minimax"]["N"], result["optimal"]["N"]
                )

    def test_reproducible(self):
        first = simon_design(0.1, 0.3, 0.05, 0.1, max_n=40)
        second = simon_design(0.1, 0.3, 0.05, 0.1, max_n=40)
        self.assertEqual(first, second)

    def test_json_serialisable(self):
        import json

        result = simon_design(0.2, 0.4, 0.05, 0.2, max_n=50)
        json.dumps(result)

    def test_dict_fields(self):
        result = simon_design(0.2, 0.4, 0.05, 0.2, max_n=50)
        for kind in ("optimal", "minimax"):
            for field in (
                "n1",
                "r1",
                "r",
                "N",
                "n2",
                "alpha_actual",
                "power_actual",
                "EN_p0",
                "PET_p0",
                "EN_p1",
                "PET_p1",
            ):
                self.assertIn(field, result[kind])
        self.assertEqual(result["optimal"]["kind"], "optimal")
        self.assertEqual(result["minimax"]["kind"], "minimax")

    def test_design_dataclass(self):
        design = SimonDesign(
            "optimal", 13, 3, 13, 43, 0.0495814497, 0.8002143561, 20.58, 0.7473, 38.0, 0.2
        )
        self.assertEqual(design.n2, 30)
        self.assertIn("alpha_actual", design.as_dict())

    def test_EN_p1_not_below_n1(self):
        result = simon_design(0.2, 0.4, 0.05, 0.2, max_n=50)
        for kind in ("optimal", "minimax"):
            self.assertGreaterEqual(result[kind]["EN_p1"], result[kind]["n1"])

    def test_alpha_strictly_positive(self):
        result = simon_design(0.2, 0.4, 0.05, 0.2, max_n=50)
        self.assertGreater(result["optimal"]["alpha_actual"], 0.0)


class TestEvaluateDesign(unittest.TestCase):
    def test_matches_bruteforce(self):
        n1, r1, r, n = 10, 2, 8, 28
        n2 = n - n1
        for p in (0.2, 0.4):
            expected_alpha = 0.0
            expected_pet = 0.0
            for k1 in range(n1 + 1):
                wk = binom_pmf(k1, n1, p)
                if k1 <= r1:
                    expected_pet += wk
                    continue
                for k2 in range(n2 + 1):
                    if k1 + k2 >= r:
                        expected_alpha += wk * binom_pmf(k2, n2, p)
            with self.subTest(p=p):
                stats = evaluate_design(n1, r1, r, n, 0.2, 0.4)
                key = "alpha_actual" if p == 0.2 else "power_actual"
                self.assertAlmostEqual(stats[key], expected_alpha, places=14)
                pet_key = "PET_p0" if p == 0.2 else "PET_p1"
                self.assertAlmostEqual(stats[pet_key], expected_pet, places=14)

    def test_evaluate_matches_search(self):
        result = simon_design(0.2, 0.4, 0.05, 0.2, max_n=50)
        design = result["optimal"]
        stats = evaluate_design(
            design["n1"], design["r1"], design["r"], design["N"], 0.2, 0.4
        )
        for key in ("alpha_actual", "power_actual", "EN_p0", "PET_p0"):
            self.assertAlmostEqual(stats[key], design[key], places=12)

    def test_invalid_thresholds(self):
        with self.assertRaises(ValueError):
            evaluate_design(5, 5, 6, 20, 0.2, 0.4)
        with self.assertRaises(ValueError):
            evaluate_design(5, 2, 2, 20, 0.2, 0.4)
        with self.assertRaises(ValueError):
            evaluate_design(20, 2, 10, 20, 0.2, 0.4)


class TestValidation(unittest.TestCase):
    def test_invalid_rates(self):
        with self.assertRaises(ValueError):
            simon_design(0.4, 0.4, 0.05, 0.2)
        with self.assertRaises(ValueError):
            simon_design(0.5, 0.4, 0.05, 0.2)
        with self.assertRaises(ValueError):
            simon_design(0.0, 0.4, 0.05, 0.2)

    def test_invalid_error_rates(self):
        with self.assertRaises(ValueError):
            simon_design(0.2, 0.4, 0.0, 0.2)
        with self.assertRaises(ValueError):
            simon_design(0.2, 0.4, 0.05, 1.0)

    def test_infeasible(self):
        with self.assertRaises(ValueError):
            simon_design(0.5, 0.52, 0.001, 0.001, max_n=20)

    def test_max_n_too_small(self):
        with self.assertRaises(ValueError):
            simon_design(0.2, 0.4, 0.05, 0.2, max_n=6, min_n=4)


if __name__ == "__main__":
    unittest.main()
