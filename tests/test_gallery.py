import os
import subprocess
import sys
import unittest
import xml.etree.ElementTree as ET

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GALLERY = os.path.join(ROOT, "gallery")
sys.path.insert(0, os.path.join(ROOT, "src"))

from clinical_bayes_trial_cli.beta_binomial import summarize  # noqa: E402
from clinical_bayes_trial_cli.svg import posterior_svg  # noqa: E402

NS = "{http://www.w3.org/2000/svg}"


class TestGallery(unittest.TestCase):
    def test_files_exist(self):
        names = sorted(name for name in os.listdir(GALLERY) if name.endswith(".svg"))
        self.assertEqual(
            names,
            ["boin-oc.svg", "posterior-jeffreys.svg", "posterior-uniform.svg"],
        )

    def test_all_parse(self):
        for name in os.listdir(GALLERY):
            if not name.endswith(".svg"):
                continue
            with self.subTest(file=name):
                root = ET.parse(os.path.join(GALLERY, name)).getroot()
                self.assertEqual(root.tag, NS + "svg")

    def test_titles_present(self):
        for name in os.listdir(GALLERY):
            if not name.endswith(".svg"):
                continue
            with open(os.path.join(GALLERY, name), "r", encoding="utf-8") as handle:
                text = handle.read()
            self.assertIn("<title>", text)
            self.assertIn("<desc>", text)

    def test_no_trailing_whitespace(self):
        for name in os.listdir(GALLERY):
            if not name.endswith(".svg"):
                continue
            with open(os.path.join(GALLERY, name), "r", encoding="utf-8") as handle:
                for line in handle.read().splitlines():
                    self.assertEqual(line, line.rstrip())

    def test_posterior_matches_generator(self):
        expected = posterior_svg(summarize(12, 34, 0.35, "uniform", arm="SYN-GAL-01"))
        with open(os.path.join(GALLERY, "posterior-uniform.svg"), "r", encoding="utf-8") as handle:
            self.assertEqual(handle.read(), expected)

    def test_jeffreys_matches_generator(self):
        expected = posterior_svg(summarize(21, 48, 0.40, "jeffreys", arm="SYN-GAL-02"))
        with open(
            os.path.join(GALLERY, "posterior-jeffreys.svg"), "r", encoding="utf-8"
        ) as handle:
            self.assertEqual(handle.read(), expected)

    def test_build_script_idempotent(self):
        script = os.path.join(ROOT, "scripts", "build_gallery.sh")
        before = {}
        for name in os.listdir(GALLERY):
            with open(os.path.join(GALLERY, name), "rb") as handle:
                before[name] = handle.read()
        env = dict(os.environ)
        env["PYTHON"] = sys.executable
        subprocess.run(["bash", script], check=True, capture_output=True, env=env)
        for name, data in before.items():
            with open(os.path.join(GALLERY, name), "rb") as handle:
                self.assertEqual(handle.read(), data, name)


if __name__ == "__main__":
    unittest.main()
