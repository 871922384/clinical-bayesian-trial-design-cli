import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "src")


def run_cli(*args, expect=0):
    env = dict(os.environ)
    env["PYTHONPATH"] = SRC + os.pathsep + env.get("PYTHONPATH", "")
    proc = subprocess.run(
        [sys.executable, "-m", "clinical_bayes_trial_cli", *args],
        capture_output=True,
        text=True,
        cwd=ROOT,
        env=env,
    )
    if expect is not None:
        if proc.returncode != expect:
            raise AssertionError(
                f"exit {proc.returncode} != {expect}\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
            )
    return proc


class TestGlobalCLI(unittest.TestCase):
    def test_version(self):
        proc = run_cli("--version")
        self.assertIn("1.0.0", proc.stdout)

    def test_help(self):
        proc = run_cli("--help")
        self.assertIn("beta-binomial", proc.stdout)
        self.assertIn("ppos", proc.stdout)

    def test_unknown_command(self):
        proc = run_cli("not-a-command", expect=2)
        self.assertIn("invalid choice", proc.stderr)

    def test_engines_text(self):
        proc = run_cli("engines")
        for name in ("beta-binomial", "ppos", "simon-two-stage", "boin-phase1", "assurance"):
            self.assertIn(name, proc.stdout)

    def test_engines_json(self):
        payload = json.loads(run_cli("engines", "--json").stdout)
        self.assertEqual(payload["version"], "1.0.0")
        self.assertEqual(len(payload["engines"]), 7)


class TestBetaCLI(unittest.TestCase):
    def test_text_output(self):
        proc = run_cli("beta-binomial", "-k", "8", "--n", "20", "--p0", "0.3")
        self.assertIn("Beta(8.5, 12.5)", proc.stdout)
        self.assertIn("0.404762", proc.stdout)

    def test_json_output(self):
        payload = json.loads(
            run_cli("beta-binomial", "-k", "8", "--n", "20", "--p0", "0.3", "--json").stdout
        )
        self.assertEqual(payload["posterior"]["alpha"], 8.5)
        self.assertAlmostEqual(payload["mean"], 0.40476190476190477, places=12)

    def test_json_custom_prior(self):
        payload = json.loads(
            run_cli(
                "beta-binomial", "-k", "3", "--n", "12", "--prior", "1,1", "--json"
            ).stdout
        )
        self.assertEqual(payload["prior"]["alpha"], 1.0)

    def test_csv_input(self):
        payload = json.loads(
            run_cli(
                "beta-binomial",
                "--csv",
                os.path.join("examples", "beta_binomial_arms.csv"),
                "--json",
            ).stdout
        )
        self.assertEqual(len(payload["arms"]), 3)

    def test_arms_json_input(self):
        payload = json.loads(
            run_cli(
                "beta-binomial",
                "--csv",
                os.path.join("examples", "beta_binomial_arms.json"),
                "--json",
            ).stdout
        )
        self.assertEqual(payload["arms"][0]["arm"], "SYN-ARM-01")

    def test_r_code(self):
        proc = run_cli("beta-binomial", "-k", "8", "--n", "20", "--r-code")
        self.assertIn("qbeta", proc.stdout)
        self.assertIn("dbeta", proc.stdout)
        self.assertIn("uniroot", proc.stdout)

    def test_invalid_numbers(self):
        proc = run_cli("beta-binomial", "-k", "25", "--n", "20", expect=2)
        self.assertIn("error:", proc.stderr)

    def test_missing_arguments(self):
        run_cli("beta-binomial", "--json", expect=2)

    def test_level_option(self):
        payload = json.loads(
            run_cli("beta-binomial", "-k", "8", "--n", "20", "--level", "0.9", "--json").stdout
        )
        self.assertEqual(payload["credible_interval"]["level"], 0.9)


class TestPPoSCLI(unittest.TestCase):
    def test_text_output(self):
        proc = run_cli("ppos", "-k", "8", "--n", "20", "--total", "40", "--p0", "0.3")
        self.assertIn("PPoS", proc.stdout)
        self.assertIn("k2_min", proc.stdout)

    def test_json_output(self):
        payload = json.loads(
            run_cli(
                "ppos", "-k", "8", "--n", "20", "--total", "40", "--p0", "0.3", "--json"
            ).stdout
        )
        self.assertAlmostEqual(payload["ppos"], 0.436379, places=5)
        self.assertEqual(payload["future_patients"], 20)

    def test_grid(self):
        proc = run_cli(
            "ppos", "-k", "8", "--n", "20", "--total", "40", "--grid"
        )
        self.assertIn("predictive_prob", proc.stdout)
        self.assertIn("success", proc.stdout)

    def test_grid_json(self):
        payload = json.loads(
            run_cli(
                "ppos", "-k", "8", "--n", "20", "--total", "40", "--grid", "--json"
            ).stdout
        )
        self.assertEqual(len(payload["grid"]), 21)

    def test_r_code(self):
        proc = run_cli(
            "ppos", "-k", "8", "--n", "20", "--total", "40", "--r-code"
        )
        self.assertIn("beta(", proc.stdout)
        self.assertIn("pbeta", proc.stdout)

    def test_invalid_total(self):
        proc = run_cli("ppos", "-k", "8", "--n", "20", "--total", "10", expect=2)
        self.assertIn("error:", proc.stderr)


class TestSimonCLI(unittest.TestCase):
    def test_text_output(self):
        proc = run_cli(
            "simon-two-stage", "--p0", "0.05", "--p1", "0.25", "--max-n", "40"
        )
        self.assertIn("optimal", proc.stdout)
        self.assertIn("minimax", proc.stdout)

    def test_json_output(self):
        payload = json.loads(
            run_cli(
                "simon-two-stage",
                "--p0",
                "0.05",
                "--p1",
                "0.25",
                "--beta",
                "0.1",
                "--max-n",
                "40",
                "--json",
            ).stdout
        )
        self.assertEqual(payload["optimal"]["N"], 30)
        self.assertEqual(payload["minimax"]["N"], 25)

    def test_r_code(self):
        proc = run_cli(
            "simon-two-stage", "--p0", "0.05", "--p1", "0.25", "--max-n", "40", "--r-code"
        )
        self.assertIn("dbinom", proc.stdout)
        self.assertIn("pbinom", proc.stdout)
        self.assertIn("n1 <- 9", proc.stdout)

    def test_invalid_rates(self):
        run_cli("simon-two-stage", "--p0", "0.4", "--p1", "0.3", expect=2)


class TestBoinCLI(unittest.TestCase):
    def test_text_output(self):
        proc = run_cli(
            "boin-phase1",
            "--phi",
            "0.3",
            "--n-trials",
            "50",
            "--seed",
            "1",
            "--scenario",
            "0.02,0.05,0.10,0.20,0.35",
        )
        self.assertIn("lambda_e", proc.stdout)
        self.assertIn("MTD%", proc.stdout)

    def test_json_output(self):
        payload = json.loads(
            run_cli(
                "boin-phase1",
                "--phi",
                "0.3",
                "--n-trials",
                "50",
                "--seed",
                "1",
                "--scenario",
                "0.02,0.05,0.10,0.20,0.35",
                "--json",
            ).stdout
        )
        self.assertAlmostEqual(payload["boundaries"]["lambda_e"], 0.236490685236468, places=12)
        self.assertEqual(len(payload["scenarios"][0]["doses"]), 5)

    def test_r_code(self):
        proc = run_cli("boin-phase1", "--phi", "0.3", "--dlt", "3", "--dose-n", "6", "--r-code")
        self.assertIn("lambda_e", proc.stdout)
        self.assertIn("pbeta", proc.stdout)

    def test_multiple_scenarios(self):
        payload = json.loads(
            run_cli(
                "boin-phase1",
                "--n-trials",
                "20",
                "--scenario",
                "0.05,0.10,0.20",
                "--scenario",
                "0.10,0.25,0.40",
                "--json",
            ).stdout
        )
        self.assertEqual(len(payload["scenarios"]), 2)

    def test_invalid_scenario(self):
        run_cli("boin-phase1", "--scenario", "0.1,1.4", "--n-trials", "10", expect=2)


class TestAssuranceCLI(unittest.TestCase):
    def test_text_output(self):
        proc = run_cli("assurance", "--n-per-arm", "30", "--effect", "0.5")
        self.assertIn("Bayesian assurance", proc.stdout)
        self.assertIn("classical power", proc.stdout)

    def test_json_output(self):
        payload = json.loads(
            run_cli(
                "assurance", "--n-per-arm", "30", "--effect", "0.5", "--tau0", "0.2", "--json"
            ).stdout
        )
        self.assertAlmostEqual(payload["assurance"], 0.493631004796463, places=10)
        self.assertIn("table", payload)

    def test_r_code(self):
        proc = run_cli("assurance", "--n-per-arm", "30", "--r-code")
        self.assertIn("integrate", proc.stdout)
        self.assertIn("qnorm", proc.stdout)

    def test_custom_grid(self):
        proc = run_cli("assurance", "--grid", "10,20")
        self.assertIn("10", proc.stdout)
        self.assertIn("20", proc.stdout)


class TestPlotCLI(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_posterior_plot(self):
        out = os.path.join(self.tmp, "posterior.svg")
        proc = run_cli("plot-posterior", "-k", "8", "--n", "20", "--out", out)
        self.assertEqual(proc.stdout.strip(), out)
        root = ET.parse(out).getroot()
        self.assertEqual(root.tag, "{http://www.w3.org/2000/svg}svg")

    def test_posterior_plot_reproducible(self):
        first = os.path.join(self.tmp, "a.svg")
        second = os.path.join(self.tmp, "b.svg")
        run_cli("plot-posterior", "-k", "8", "--n", "20", "--out", first)
        run_cli("plot-posterior", "-k", "8", "--n", "20", "--out", second)
        with open(first, "rb") as f1, open(second, "rb") as f2:
            self.assertEqual(f1.read(), f2.read())

    def test_boin_plot(self):
        out = os.path.join(self.tmp, "boin.svg")
        proc = run_cli(
            "plot-boin-oc", "--n-trials", "40", "--seed", "2", "--out", out
        )
        self.assertEqual(proc.stdout.strip(), out)
        ET.parse(out)

    def test_boin_plot_scenario_index(self):
        out = os.path.join(self.tmp, "boin2.svg")
        run_cli(
            "plot-boin-oc",
            "--n-trials",
            "40",
            "--seed",
            "2",
            "--scenario-index",
            "1",
            "--out",
            out,
        )
        with open(out, encoding="utf-8") as handle:
            self.assertIn("Scenario 2", handle.read())

    def test_missing_directory(self):
        proc = run_cli(
            "plot-posterior", "-k", "8", "--n", "20", "--out", "/nonexistent-dir-xyz/a.svg",
            expect=1,
        )
        self.assertIn("error:", proc.stderr)


@unittest.skipUnless(shutil.which("Rscript"), "Rscript not installed")
class TestRCodeExecution(unittest.TestCase):
    def run_r(self, script):
        with tempfile.NamedTemporaryFile("w", suffix=".R", delete=False) as handle:
            handle.write(script)
            path = handle.name
        try:
            proc = subprocess.run(
                ["Rscript", path], capture_output=True, text=True, timeout=120
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            values = {}
            for line in proc.stdout.splitlines():
                if "=" in line:
                    key, value = line.split("=", 1)
                    values[key.strip()] = float(value)
            return values
        finally:
            os.unlink(path)

    def test_beta_r_code_matches_json(self):
        script = run_cli("beta-binomial", "-k", "8", "--n", "20", "--p0", "0.3", "--r-code").stdout
        values = self.run_r(script)
        payload = json.loads(
            run_cli("beta-binomial", "-k", "8", "--n", "20", "--p0", "0.3", "--json").stdout
        )
        self.assertAlmostEqual(values["mean"], payload["mean"], places=13)
        self.assertAlmostEqual(values["hpd_low"], payload["hpd_interval"]["low"], places=12)
        self.assertAlmostEqual(values["bf10"], payload["bayes_factor_bf10"], places=12)

    def test_ppos_r_code_matches_json(self):
        script = run_cli(
            "ppos", "-k", "8", "--n", "20", "--total", "40", "--p0", "0.3", "--r-code"
        ).stdout
        values = self.run_r(script)
        payload = json.loads(
            run_cli(
                "ppos", "-k", "8", "--n", "20", "--total", "40", "--p0", "0.3", "--json"
            ).stdout
        )
        self.assertAlmostEqual(values["ppos"], payload["ppos"], places=13)

    def test_assurance_r_code_matches_json(self):
        script = run_cli("assurance", "--n-per-arm", "30", "--r-code").stdout
        values = self.run_r(script)
        payload = json.loads(
            run_cli("assurance", "--n-per-arm", "30", "--json").stdout
        )
        self.assertAlmostEqual(values["assurance"], payload["assurance"], places=10)


if __name__ == "__main__":
    unittest.main()
