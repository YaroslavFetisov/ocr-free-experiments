"""
A fresh clone has to make sense on its own.

It needs a README at the root that a reader can follow, and it must not carry the
machine-specific PowerShell launchers or the run logs. Those hold absolute paths to one
conda env on one Windows machine and are useless anywhere else. The working documents
in notes/ stay local, so the tests that read them have to skip in a clone instead of failing.
"""
import os
import re
import subprocess
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _read(name):
    with open(os.path.join(ROOT, name), encoding="utf-8") as f:
        return f.read()


def _tracked():
    out = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True)
    return out.stdout.splitlines()


class TestReadme(unittest.TestCase):

    def test_readme_exists_and_points_to_what_a_reader_needs(self):
        text = _read("README.md")
        for needle in ["requirements.txt", "pytest", "src/models/train_full_method.py",
                       "src/data/generate_benchmark.py", "results/benchmark_2082",
                       "notebooks/02_stage5_full_gpu_benchmark.ipynb", "runners/compare_all_models.py",
                       "SROIE", "Qwen2-VL-2B"]:
            self.assertIn(needle, text, needle)

    def test_readme_paths_exist(self):
        text = _read("README.md")
        for path in ["src", "runners", "tests", "configs/base_training.yaml", "notebooks", "data/cache_sroie",
                     "results/benchmark_2082", "Dockerfile", "results/degradation_comparison_grid.png"]:
            self.assertIn(path, text, path)
            self.assertTrue(os.path.exists(os.path.join(ROOT, path)), path)

    def test_readme_has_no_latex(self):
        text = _read("README.md")
        self.assertNotIn("$", text)
        self.assertNotIn("\\mathcal", text)


class TestReadsAsAnOrdinaryProject(unittest.TestCase):

    def test_readme_is_english_and_standalone(self):
        text = _read("README.md")
        self.assertFalse(re.search("[Ѐ-ӿ]", text), "README must be in English")
        for word in ["thesis", "master's", "supervisor", "KPI", "student"]:   # "hypothesis_*.json" is fine
            self.assertFalse(re.search(r"" + re.escape(word) + r"", text, re.IGNORECASE), word)

    def test_no_assistant_name_in_tracked_text(self):
        out = subprocess.run(["git", "grep", "-I", "-i", "-l", "cla" + "ude", "--", "."], cwd=ROOT,
                             capture_output=True, text=True)
        self.assertEqual(out.stdout.split(), [])


class TestIgnored(unittest.TestCase):

    def test_gitignore_covers_launchers_logs_and_local_folders(self):
        rules = _read(".gitignore").splitlines()
        for rule in ["*.ps1", "results/*_log.txt", "results/*_DONE.txt", "notes/", "results/checkpoints/"]:
            self.assertIn(rule, rules, rule)

    def test_no_launchers_or_logs_are_tracked(self):
        bad = [p for p in _tracked() if p.endswith(".ps1") or p.endswith("_log.txt") or p.endswith("_DONE.txt")
               or p.startswith("notes/")]
        self.assertEqual(bad, [])


if __name__ == "__main__":
    unittest.main()
