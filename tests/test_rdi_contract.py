"""
The robustness index must have exactly one definition, and must never flatter.

RDI(Lk) = F1(Lk) / F1(L0) * 100. It is a ratio, so it is undefined without a
positive denominator and misleading whenever the denominator is not actually the
best score -- a model that reads deformed scans better than pristine ones produces
an RDI above 100 that reads as excellent robustness.

Two defects lived here. The metric had two implementations that disagreed: on a
zero denominator metrics.calculate_rdi returned 100.0 while the evaluator's inline
copy returned 0.0, so one degenerate model was "perfectly robust" and "completely
fragile" in the same report. And every fallback in the aggregate paths was 100.0,
so a quantity computed over no levels at all reported perfect robustness -- absence
of evidence rendered as the best possible evidence.
"""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.evaluation.metrics import calculate_rdi

LEVELS = {"L0": 0.50, "L1": 0.45, "L2": 0.10, "L3": 0.40, "L4": 0.30, "L5": 0.05}


class TestRdiDefinition(unittest.TestCase):

    def test_ratio_against_the_base_level(self):
        r = calculate_rdi(LEVELS, base_level="L0")
        self.assertAlmostEqual(r["rdi_l3"], 80.0)
        self.assertAlmostEqual(r["rdi_by_level"]["L2"], 20.0)
        self.assertAlmostEqual(r["rdi_by_level"]["L0"], 100.0)

    def test_relative_drop_is_the_complement(self):
        r = calculate_rdi(LEVELS, base_level="L0")
        for level in LEVELS:
            self.assertAlmostEqual(
                r["rdi_by_level"][level] + r["relative_drop_by_level"][level], 100.0)

    def test_in_distribution_and_ood_aggregates_use_the_right_levels(self):
        r = calculate_rdi(LEVELS, base_level="L0")
        self.assertAlmostEqual(r["in_distribution_mean_rdi"],
                               (90.0 + 20.0 + 80.0) / 3)
        self.assertAlmostEqual(r["out_of_distribution_mean_rdi"], (60.0 + 10.0) / 2)


class TestRdiNeverFlatters(unittest.TestCase):
    """Every degenerate path must yield a number that does not read as success."""

    def test_zero_denominator_is_marked_invalid(self):
        r = calculate_rdi({"L0": 0.0, "L3": 0.0}, base_level="L0")
        self.assertFalse(r["denominator_valid"])

    def test_a_model_producing_nothing_is_not_perfectly_robust(self):
        """The worst possible behaviour used to score the best possible number."""
        r = calculate_rdi({"L0": 0.0, "L1": 0.0, "L2": 0.0, "L3": 0.0}, base_level="L0")
        self.assertEqual(r["rdi_l3"], 0.0)
        self.assertEqual(r["mean_perturbed_rdi"], 0.0)
        self.assertEqual(r["in_distribution_mean_rdi"], 0.0)

    def test_missing_levels_do_not_default_to_perfect(self):
        r = calculate_rdi({"L0": 0.5}, base_level="L0")
        self.assertEqual(r["rdi_l3"], 0.0)
        self.assertEqual(r["out_of_distribution_mean_rdi"], 0.0)
        self.assertEqual(r["mean_perturbed_rdi"], 0.0)

    def test_valid_denominator_is_marked_valid(self):
        self.assertTrue(calculate_rdi(LEVELS, base_level="L0")["denominator_valid"])


class TestSingleImplementation(unittest.TestCase):
    """The evaluator must not recompute the ratio itself."""

    def test_evaluator_delegates_to_calculate_rdi(self):
        """Checked on the parsed syntax tree, not on the text.

        A substring search also matches the docstring that explains what the code
        used to do, so it would fail on a correct file that documents its own
        history. The AST sees only code.
        """
        import ast
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        with open(os.path.join(root, "src/evaluation/evaluator.py"), encoding="utf-8") as f:
            src = f.read()
        tree = ast.parse(src)

        for node in ast.walk(tree):
            if (isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div)
                    and isinstance(node.left, ast.Name)
                    and isinstance(node.right, ast.Name)
                    and node.left.id == "f1_l3" and node.right.id == "f1_l0"):
                self.fail("the subset summary is recomputing RDI inline again")

        calls = [n for n in ast.walk(tree)
                 if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
                 and n.func.id == "calculate_rdi"]
        self.assertGreaterEqual(len(calls), 4,
                                "expected the three metric RDIs plus the subset summary")

    def test_subset_summaries_carry_the_validity_flag(self):
        """Run 3 reported seen-company rdi_l3 = 100.0 with no flag beside it."""
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        with open(os.path.join(root, "src/evaluation/evaluator.py"), encoding="utf-8") as f:
            src = f.read()
        self.assertIn('"rdi_denominator_valid": valid', src)

    def test_recomputing_run3_reproduces_the_stored_report(self):
        """Behaviour-preserving on every path the real data exercises."""
        import json
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        path = os.path.join(root, "results", "final_benchmark_run3.json")
        if not os.path.exists(path):
            self.skipTest("run 3 report not present")
        with open(path, encoding="utf-8") as f:
            report = json.load(f)
        for model, blob in report.items():
            by_level = {k: v["entity_f1"]
                        for k, v in blob["metrics_by_degradation_level"].items()}
            r = calculate_rdi(by_level, base_level="L0")
            stored = blob["overall_summary"]
            self.assertAlmostEqual(r["rdi_l3"], stored["rdi_l3_f1"], places=9,
                                   msg="%s: rdi_l3 changed" % model)
            self.assertAlmostEqual(r["in_distribution_mean_rdi"],
                                   stored["rdi_in_distribution_f1"], places=9,
                                   msg="%s: in-distribution RDI changed" % model)


if __name__ == "__main__":
    unittest.main()
