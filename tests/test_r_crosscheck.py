import json
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from clinical_bayes_trial_cli.assurance import assurance, classical_power  # noqa: E402
from clinical_bayes_trial_cli.beta_binomial import summarize  # noqa: E402
from clinical_bayes_trial_cli.boin import (  # noqa: E402
    boin_boundaries,
    elimination_probability,
)
from clinical_bayes_trial_cli.ppos import ppos  # noqa: E402
from clinical_bayes_trial_cli.simon import evaluate_design, simon_design  # noqa: E402

REFERENCE = os.path.join(ROOT, "tests", "r_reference_bayes.json")


def load_reference():
    with open(REFERENCE, "r", encoding="utf-8") as handle:
        return json.load(handle)


class TestReferenceFile(unittest.TestCase):
    def setUp(self):
        self.ref = load_reference()

    def test_r_version(self):
        self.assertTrue(self.ref["r_version"].startswith("4.6"))

    def test_sections(self):
        for key in ("beta", "ppos", "simon", "boin", "assurance"):
            self.assertIn(key, self.ref)
        self.assertEqual(len(self.ref["beta"]), 5)
        self.assertEqual(len(self.ref["ppos"]), 4)
        self.assertEqual(len(self.ref["simon"]), 8)
        self.assertEqual(len(self.ref["boin"]), 4)
        self.assertEqual(len(self.ref["assurance"]), 3)


class TestBetaCrossCheck(unittest.TestCase):
    def test_beta_summary(self):
        max_delta = 0.0
        for case in load_reference()["beta"]:
            summary = summarize(
                case["k"], case["n"], case["p0"], (case["a0"], case["b0"]), case["level"]
            )
            pairs = {
                "mean": summary.mean,
                "median": summary.median,
                "sd": summary.sd,
                "ci_low": summary.ci_low,
                "ci_high": summary.ci_high,
                "hpd_low": summary.hpd_low,
                "hpd_high": summary.hpd_high,
                "prob_gt_p0": summary.prob_gt_p0,
                "bf10": summary.bf10,
            }
            if case["mode"] is not None and summary.mode is not None:
                pairs["mode"] = summary.mode
            for key, value in pairs.items():
                with self.subTest(k=case["k"], n=case["n"], field=key):
                    delta = abs(value - case[key])
                    max_delta = max(max_delta, delta)
                    self.assertLess(delta, 1e-10)
        self.assertLess(max_delta, 1e-10)


class TestPPoSCrossCheck(unittest.TestCase):
    def test_ppos(self):
        for case in load_reference()["ppos"]:
            result = ppos(
                case["k1"],
                case["n1"],
                case["N"],
                case["p0"],
                case["gamma"],
                (case["a0"], case["b0"]),
                include_grid=False,
            )
            with self.subTest(k1=case["k1"], n1=case["n1"]):
                self.assertLess(abs(result.ppos - case["ppos"]), 1e-12)
                self.assertLess(abs(result.current_prob - case["current_prob"]), 1e-12)


class TestSimonCrossCheck(unittest.TestCase):
    def test_operating_characteristics(self):
        for case in load_reference()["simon"]:
            stats = evaluate_design(
                case["n1"], case["r1"], case["r"], case["N"], case["p0"], case["p1"]
            )
            for key in (
                "alpha_actual",
                "power_actual",
                "EN_p0",
                "PET_p0",
                "EN_p1",
                "PET_p1",
            ):
                with self.subTest(n1=case["n1"], N=case["N"], field=key):
                    self.assertLess(abs(stats[key] - case[key]), 1e-12)

    def test_designs_match_search(self):
        params = [
            (0.20, 0.40, 0.05, 0.20, 50),
            (0.10, 0.30, 0.05, 0.10, 40),
            (0.35, 0.55, 0.10, 0.20, 45),
            (0.05, 0.25, 0.05, 0.10, 40),
        ]
        cases = load_reference()["simon"]
        for p0, p1, alpha, beta, max_n in params:
            result = simon_design(p0, p1, alpha, beta, max_n=max_n)
            reference = {
                (c["n1"], c["r1"], c["r"], c["N"])
                for c in cases
                if c["p0"] == p0 and c["p1"] == p1
            }
            for kind in ("optimal", "minimax"):
                design = result[kind]
                with self.subTest(p0=p0, kind=kind):
                    self.assertIn(
                        (
                            design["n1"],
                            design["r1"],
                            design["r"],
                            design["N"],
                        ),
                        reference,
                    )


class TestBoinCrossCheck(unittest.TestCase):
    def test_boundaries_and_elimination(self):
        for case in load_reference()["boin"]:
            boundaries = boin_boundaries(case["phi"])
            with self.subTest(phi=case["phi"]):
                self.assertLess(abs(boundaries.lambda_e - case["lambda_e"]), 1e-12)
                self.assertLess(abs(boundaries.lambda_d - case["lambda_d"]), 1e-12)
                self.assertLess(
                    abs(
                        elimination_probability(case["y"], case["n"], case["phi"])
                        - case["elimination_prob"]
                    ),
                    1e-12,
                )


class TestAssuranceCrossCheck(unittest.TestCase):
    def test_assurance(self):
        for case in load_reference()["assurance"]:
            power = classical_power(
                case["n"], case["sigma"], case["mu0"], case["alpha"]
            )
            bayes = assurance(
                case["n"],
                case["sigma"],
                case["mu0"],
                case["tau0"],
                case["alpha"],
                nodes=96,
            )
            with self.subTest(n=case["n"]):
                self.assertLess(abs(power - case["power"]), 1e-9)
                self.assertLess(abs(bayes - case["assurance"]), 1e-9)


if __name__ == "__main__":
    unittest.main()
