import math
import os
import re
import sys
import unittest
import xml.etree.ElementTree as ET

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from clinical_bayes_trial_cli.beta_binomial import summarize  # noqa: E402
from clinical_bayes_trial_cli.boin import (  # noqa: E402
    boin_boundaries,
    default_scenarios,
    operating_characteristics,
)
from clinical_bayes_trial_cli.svg import (  # noqa: E402
    boin_oc_svg,
    fmt,
    posterior_svg,
    snap,
)

NS = "{http://www.w3.org/2000/svg}"


def make_oc(trials=60, seed=5):
    return operating_characteristics(
        default_scenarios(5), boin_boundaries(0.3), n_trials=trials, seed=seed
    )


class TestFormatting(unittest.TestCase):
    def test_snap(self):
        self.assertEqual(snap(1.23456749), 1.234567)
        self.assertEqual(snap(1.2345675), 1.234568)
        self.assertEqual(snap(0.0), 0.0)

    def test_fmt_two_decimals(self):
        self.assertEqual(fmt(1.234567), "1.23")
        self.assertEqual(fmt(0.005), "0.01")
        self.assertEqual(fmt(-0.001), "0.00")

    def test_fmt_never_negative_zero(self):
        self.assertNotEqual(fmt(-0.0001), "-0.00")
        self.assertEqual(fmt(-0.0001), "0.00")


class TestPosteriorSVG(unittest.TestCase):
    def setUp(self):
        self.summary = summarize(8, 20, 0.3, "jeffreys")
        self.svg = posterior_svg(self.summary)

    def test_valid_xml(self):
        root = ET.fromstring(self.svg)
        self.assertEqual(root.tag, NS + "svg")

    def test_dimensions(self):
        root = ET.fromstring(self.svg)
        self.assertEqual(root.get("width"), "760")
        self.assertEqual(root.get("height"), "460")
        self.assertTrue(root.get("viewBox"))

    def test_deterministic(self):
        self.assertEqual(self.svg, posterior_svg(self.summary))

    def test_ends_with_newline(self):
        self.assertTrue(self.svg.endswith("\n"))
        self.assertFalse(self.svg.endswith("\n\n"))

    def test_no_timestamp(self):
        for token in ("2026-", "generated at", "Date:", "timestamp"):
            self.assertNotIn(token, self.svg.lower())

    def test_no_external_resources(self):
        urls = re.findall(r"https?://[^\"\s]+", self.svg)
        self.assertEqual(urls, ["http://www.w3.org/2000/svg"])

    def test_contains_hpd_shade(self):
        root = ET.fromstring(self.svg)
        fills = [path.get("fill") for path in root.iter(NS + "path")]
        self.assertIn("#9dc3e6", fills)

    def test_contains_p0_label(self):
        self.assertIn("p0 = 0.300", self.svg)

    def test_contains_prior_and_posterior(self):
        self.assertIn("Prior Beta(0.5, 0.5)", self.svg)
        self.assertIn("Posterior Beta(8.5, 12.5)", self.svg)

    def test_contains_caption_statistics(self):
        self.assertIn("8/20 responders", self.svg)
        self.assertIn("BF10", self.svg)

    def test_curves_present(self):
        root = ET.fromstring(self.svg)
        paths = list(root.iter(NS + "path"))
        self.assertGreaterEqual(len(paths), 3)

    def test_no_third_party_namespace(self):
        for name in ("inkscape", "sodipodi", "adobe"):
            self.assertNotIn(name, self.svg.lower())

    def test_different_data_differs(self):
        other = posterior_svg(summarize(15, 20, 0.3, "uniform"))
        self.assertNotEqual(self.svg, other)

    def test_title_escaping(self):
        summary = summarize(8, 20, 0.3, "jeffreys", arm="SYN-A&B")
        svg = posterior_svg(summary)
        self.assertIn("SYN-A&amp;B", svg)
        ET.fromstring(svg)

    def test_two_decimal_coordinates(self):
        attrs = re.findall(
            r'(?<![A-Za-z])(?:x|y|cx|cy|x1|y1|x2|y2|width|height|r)="(-?\d+\.\d+)"',
            self.svg,
        )
        self.assertTrue(attrs)
        for value in attrs:
            self.assertLessEqual(len(value.split(".")[1]), 2, value)

    def test_float_only_coordinates(self):
        for value in re.findall(r'(?<![A-Za-z])(?:x|y|cx|cy)="([^"]+)"', self.svg):
            self.assertRegex(value, r"^-?\d+(?:\.\d{1,2})?$")

    def test_hpd_inside_plot(self):
        lo, hi = self.summary.hpd_low, self.summary.hpd_high
        self.assertGreater(hi, lo)
        self.assertGreaterEqual(lo, 0.0)
        self.assertLessEqual(hi, 1.0)

    def test_density_path_monotone_y(self):
        root = ET.fromstring(self.svg)
        paths = [p.get("d") for p in root.iter(NS + "path") if p.get("fill") == "none"]
        self.assertEqual(len(paths), 2)
        for path in paths:
            numbers = [float(v) for v in re.findall(r"-?\d+\.\d{2}", path)]
            ys = numbers[1::2]
            self.assertTrue(all(48.0 - 1e-9 <= y <= 392.0 + 1e-9 for y in ys))

    def test_prior_summary_with_custom_level(self):
        summary = summarize(3, 12, 0.25, "uniform", 0.9)
        svg = posterior_svg(summary)
        ET.fromstring(svg)
        self.assertIn("p0 = 0.250", svg)


class TestBoinSVG(unittest.TestCase):
    def setUp(self):
        self.oc = make_oc()
        self.svg = boin_oc_svg(self.oc)

    def test_valid_xml(self):
        root = ET.fromstring(self.svg)
        self.assertEqual(root.tag, NS + "svg")

    def test_deterministic(self):
        self.assertEqual(self.svg, boin_oc_svg(self.oc))

    def test_bars(self):
        root = ET.fromstring(self.svg)
        rects = [
            rect
            for rect in root.iter(NS + "rect")
            if rect.get("fill") in ("#2f6b9a", "#6f9fc4")
        ]
        self.assertEqual(len(rects), 5)

    def test_target_line(self):
        self.assertIn("target phi = 0.30", self.svg)

    def test_legend(self):
        self.assertIn("MTD selection %", self.svg)
        self.assertIn("DLT rate %", self.svg)

    def test_scenario_index(self):
        second = boin_oc_svg(self.oc, scenario_index=1)
        self.assertNotEqual(self.svg, second)
        ET.fromstring(second)

    def test_invalid_scenario_index(self):
        with self.assertRaises(ValueError):
            boin_oc_svg(self.oc, scenario_index=99)

    def test_missing_scenarios(self):
        with self.assertRaises(ValueError):
            boin_oc_svg({"scenarios": []})

    def test_caption(self):
        self.assertIn("Scenario 1", self.svg)

    def test_coordinates_two_decimals(self):
        for value in re.findall(r'(?<![A-Za-z])(?:x|y|cx|cy)="([^"]+)"', self.svg):
            self.assertRegex(value, r"^-?\d+(?:\.\d{1,2})?$")

    def test_bars_within_canvas(self):
        root = ET.fromstring(self.svg)
        for rect in root.iter(NS + "rect"):
            if rect.get("fill") in ("#2f6b9a", "#6f9fc4"):
                x = float(rect.get("x"))
                width = float(rect.get("width"))
                self.assertGreaterEqual(x, 0.0)
                self.assertLessEqual(x + width, 760.0)


if __name__ == "__main__":
    unittest.main()
