import ast
import json
import os
import re
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "src", "clinical_bayes_trial_cli")
sys.path.insert(0, os.path.join(ROOT, "src"))

import clinical_bayes_trial_cli  # noqa: E402

STDLIB = {
    "__future__",
    "argparse",
    "csv",
    "dataclasses",
    "functools",
    "json",
    "math",
    "os",
    "pathlib",
    "random",
    "sys",
    "typing",
    "xml",
}


def read(path):
    with open(path, "r", encoding="utf-8") as handle:
        return handle.read()


class TestLicenseAndMetadata(unittest.TestCase):
    def test_license_is_mit(self):
        text = read(os.path.join(ROOT, "LICENSE"))
        self.assertIn("MIT License", text)
        self.assertIn("Permission is hereby granted", text)

    def test_pyproject(self):
        text = read(os.path.join(ROOT, "pyproject.toml"))
        self.assertIn('version = "1.0.0"', text)
        self.assertIn('build-backend = "setuptools.build_meta"', text)
        self.assertIn(
            'clinical-bayes-trial = "clinical_bayes_trial_cli.cli:main"', text
        )
        self.assertIn('requires-python = ">=3.10"', text)

    def test_no_runtime_dependencies(self):
        text = read(os.path.join(ROOT, "pyproject.toml"))
        self.assertNotIn("dependencies = [", text)

    def test_version_consistency(self):
        self.assertEqual(clinical_bayes_trial_cli.__version__, "1.0.0")
        self.assertIn('version: "1.0.0"', read(os.path.join(ROOT, "CITATION.cff")))

    def test_citation_cff(self):
        text = read(os.path.join(ROOT, "CITATION.cff"))
        self.assertIn("cff-version: 1.2.0", text)
        self.assertIn("license: MIT", text)
        self.assertIn("repository-code:", text)

    def test_workflow_exists(self):
        path = os.path.join(ROOT, ".github", "workflows", "ci.yml")
        self.assertTrue(os.path.exists(path))
        text = read(path)
        for version in ("3.10", "3.11", "3.12"):
            self.assertIn(version, text)
        self.assertIn("build_gallery.sh", text)
        self.assertIn("r_cross_check.R", text)


class TestDependencies(unittest.TestCase):
    def test_imports_are_stdlib(self):
        for name in sorted(os.listdir(SRC)):
            if not name.endswith(".py"):
                continue
            tree = ast.parse(read(os.path.join(SRC, name)))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        top = alias.name.split(".")[0]
                        with self.subTest(module=name, imported=top):
                            self.assertIn(top, STDLIB)
                elif isinstance(node, ast.ImportFrom):
                    if node.level:
                        continue
                    top = (node.module or "").split(".")[0]
                    with self.subTest(module=name, imported=top):
                        self.assertIn(top, STDLIB)

    def test_forbidden_libraries(self):
        for name in sorted(os.listdir(SRC)):
            if not name.endswith(".py"):
                continue
            text = read(os.path.join(SRC, name))
            for forbidden in ("numpy", "scipy", "pandas", "matplotlib", "cairo", "statsmodels"):
                with self.subTest(module=name, library=forbidden):
                    self.assertNotIn(f"import {forbidden}", text)

    def test_no_tomllib_in_tests(self):
        tests_dir = os.path.join(ROOT, "tests")
        token = "toml" + "lib"
        for name in os.listdir(tests_dir):
            if name.endswith(".py") and name != "test_compliance.py":
                self.assertNotIn(token, read(os.path.join(tests_dir, name)))


class TestDocumentation(unittest.TestCase):
    def test_readme_links(self):
        text = read(os.path.join(ROOT, "README.md"))
        required = [
            "https://jikeyan.cn/en/tools/",
            "https://global.jikeyan.cn/en/mesh/",
            "https://jikeyan.cn/download/",
            "jikeyan-research-mcp",
            "medical-sample-size-calculator",
            "clinical-trial-randomization-cli",
        ]
        for link in required:
            self.assertIn(link, text)

    def test_r_crosscheck_doc(self):
        path = os.path.join(ROOT, "docs", "r-crosscheck.md")
        self.assertTrue(os.path.exists(path))
        text = read(path)
        self.assertIn("R 4.6.1", text)
        self.assertIn("1e-12", text)

    def test_no_impact_factor_claims(self):
        for name in ("README.md", "docs/r-crosscheck.md", "CITATION.cff"):
            text = read(os.path.join(ROOT, name)).lower()
            for phrase in ("impact factor", "journal citation reports", "jcr", "quartile", "中科院分区"):
                with self.subTest(file=name, phrase=phrase):
                    self.assertNotIn(phrase, text)

    def test_no_diagnosis_claims(self):
        text = read(os.path.join(ROOT, "README.md")).lower()
        for phrase in ("recommend prescribing", "prescription dose", "diagnose patients"):
            self.assertNotIn(phrase, text)

    def test_scope_statement(self):
        text = read(os.path.join(ROOT, "README.md"))
        self.assertIn("not a medical device", text.lower())


class TestSyntheticData(unittest.TestCase):
    def test_example_ids_are_synthetic(self):
        examples = os.path.join(ROOT, "examples")
        for name in os.listdir(examples):
            if not name.endswith(".json"):
                continue
            text = read(os.path.join(examples, name))
            payload = json.loads(text)
            identifiers = re.findall(r'"(?:id|arm)"\s*:\s*"([^"]+)"', text)
            for identifier in identifiers:
                with self.subTest(file=name, identifier=identifier):
                    self.assertTrue(identifier.startswith("SYN-"))
            self.assertIsInstance(payload, dict)

    def test_no_phi_fields(self):
        examples = os.path.join(ROOT, "examples")
        for name in os.listdir(examples):
            text = read(os.path.join(examples, name)).lower()
            for field in ("patient_name", "mrn", "date_of_birth", "address", "phone"):
                with self.subTest(file=name, field=field):
                    self.assertNotIn(field, text)


if __name__ == "__main__":
    unittest.main()
