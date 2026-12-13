import json
import os
import re
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXAMPLES = os.path.join(ROOT, "examples")
sys.path.insert(0, os.path.join(ROOT, "src"))

from clinical_bayes_trial_cli.beta_binomial import load_arms, summarize_arms  # noqa: E402
from clinical_bayes_trial_cli.boin import boin_boundaries, operating_characteristics  # noqa: E402
from clinical_bayes_trial_cli.simon import simon_design  # noqa: E402


def load(name):
    with open(os.path.join(EXAMPLES, name), "r", encoding="utf-8") as handle:
        return json.load(handle)


class TestExampleFiles(unittest.TestCase):
    def test_all_json_parse(self):
        files = [name for name in os.listdir(EXAMPLES) if name.endswith(".json")]
        self.assertGreaterEqual(len(files), 5)
        for name in files:
            with self.subTest(file=name):
                self.assertIsInstance(load(name), dict)

    def test_beta_arms(self):
        rows = load_arms(os.path.join(EXAMPLES, "beta_binomial_arms.json"))
        summaries = summarize_arms(rows, 0.3)
        self.assertEqual(len(summaries), 3)
        self.assertTrue(all(s.arm.startswith("SYN-") for s in summaries))

    def test_simon_scenarios(self):
        payload = load("simon_scenarios.json")
        for scenario in payload["scenarios"]:
            with self.subTest(id=scenario["id"]):
                self.assertTrue(scenario["id"].startswith("SYN-"))
                self.assertLess(scenario["p0"], scenario["p1"])
                self.assertGreater(scenario["alpha"], 0)
                self.assertLess(scenario["alpha"], 1)

    def test_simon_example_feasible(self):
        payload = load("simon_scenarios.json")
        scenario = payload["scenarios"][0]
        result = simon_design(
            scenario["p0"],
            scenario["p1"],
            scenario["alpha"],
            scenario["beta"],
            max_n=50,
        )
        self.assertLessEqual(result["optimal"]["alpha_actual"], scenario["alpha"])

    def test_boin_scenarios(self):
        payload = load("boin_scenarios.json")
        self.assertEqual(payload["phi"], 0.30)
        for scenario in payload["scenarios"]:
            rates = scenario["true_dlt_rates"]
            self.assertEqual(rates, sorted(rates))
            self.assertTrue(all(0.0 <= rate <= 1.0 for rate in rates))
            self.assertTrue(scenario["id"].startswith("SYN-"))
        oc = operating_characteristics(
            [s["true_dlt_rates"] for s in payload["scenarios"]],
            boin_boundaries(payload["phi"]),
            n_trials=20,
            seed=1,
        )
        self.assertEqual(len(oc["scenarios"]), 3)

    def test_assurance_scenarios(self):
        payload = load("assurance_scenarios.json")
        for scenario in payload["scenarios"]:
            with self.subTest(id=scenario["id"]):
                self.assertGreater(scenario["n_per_arm"], 0)
                self.assertGreater(scenario["sigma"], 0)
                self.assertGreater(scenario["tau0"], 0)

    def test_ppos_interim(self):
        payload = load("ppos_interim.json")
        self.assertLessEqual(payload["interim"]["n"], payload["planned_total"])
        self.assertLess(payload["interim"]["responders"], payload["interim"]["n"])

    def test_r_script(self):
        path = os.path.join(EXAMPLES, "r_cross_check.R")
        self.assertTrue(os.path.exists(path))
        with open(path, "r", encoding="utf-8") as handle:
            text = handle.read()
        self.assertIn("library(jsonlite)", text)
        self.assertIn("qbeta", text)
        self.assertIn("pbinom", text)
        self.assertIn("integrate", text)


class TestSyntheticOnly(unittest.TestCase):
    def test_no_real_identifiers(self):
        pattern = re.compile(r'"([A-Z]{2,}-[A-Z0-9-]+)"')
        for name in os.listdir(EXAMPLES):
            if not name.endswith((".json", ".csv")):
                continue
            with open(os.path.join(EXAMPLES, name), "r", encoding="utf-8") as handle:
                text = handle.read()
            for match in pattern.findall(text):
                with self.subTest(file=name, identifier=match):
                    if match.startswith("SYN-"):
                        continue
                    if match in ("DLT", "MTD", "PPOS", "HPD", "BF10", "N"):
                        continue
                    self.fail(f"non-synthetic identifier {match} in {name}")


if __name__ == "__main__":
    unittest.main()
