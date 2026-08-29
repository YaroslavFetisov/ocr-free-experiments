"""
Unit and integration tests for Stage 2: Evaluation Metrics, JSON Repair, and Baseline Extractors.
"""

import os
import sys
import unittest
from typing import Dict, Any

# Ensure both experiments directory and project root are in sys.path
_this_dir = os.path.dirname(os.path.abspath(__file__))
_exp_dir = os.path.abspath(os.path.join(_this_dir, ".."))
_root_dir = os.path.abspath(os.path.join(_this_dir, "../.."))
for p in [_exp_dir, _root_dir]:
    if p not in sys.path:
        sys.path.insert(0, p)

try:
    from src.evaluation.metrics import (
        calculate_entity_f1,
        calculate_anls,
        calculate_ted,
        calculate_rdi,
        compute_document_sample_metrics,
        extract_json_from_response,
        normalize_text_value
    )
    from src.evaluation.evaluator import DocumentEvaluator
    from src.evaluation.baselines import (
        CascadePaddleOCRExtractor,
        DonutDocumentExtractor,
        Qwen2VLStandardLoRAExtractor
    )
except ImportError:
    from experiments.src.evaluation.metrics import (
        calculate_entity_f1,
        calculate_anls,
        calculate_ted,
        calculate_rdi,
        compute_document_sample_metrics,
        extract_json_from_response,
        normalize_text_value
    )
    from experiments.src.evaluation.evaluator import DocumentEvaluator
    from experiments.src.evaluation.baselines import (
        CascadePaddleOCRExtractor,
        DonutDocumentExtractor,
        Qwen2VLStandardLoRAExtractor
    )


class TestEvaluationMetrics(unittest.TestCase):

    def setUp(self):
        self.gt_sample = {
            "company": "BOOK KEEPER SDN BHD",
            "date": "27/12/2017",
            "address": "NO. 12, JALAN MEDAN IPOH 1B, IPOH",
            "total": "18.50"
        }

    def test_entity_f1_exact_and_soft(self):
        # Perfect match
        res_perfect = calculate_entity_f1(self.gt_sample, self.gt_sample)
        self.assertEqual(res_perfect["f1"], 1.0)
        self.assertEqual(res_perfect["precision"], 1.0)
        self.assertEqual(res_perfect["recall"], 1.0)

        # Soft match with different casing and extra whitespace
        pred_cased = {
            "company": "book keeper sdn bhd  ",
            "date": "27/12/2017",
            "address": "NO. 12, JALAN MEDAN IPOH 1B, IPOH",
            "total": "18.50"
        }
        res_soft = calculate_entity_f1(pred_cased, self.gt_sample, exact_match=False)
        self.assertEqual(res_soft["f1"], 1.0)

        # Exact match should fail on different casing
        res_exact = calculate_entity_f1(pred_cased, self.gt_sample, exact_match=True)
        self.assertLess(res_exact["f1"], 1.0)

        # Partial match (2 out of 4)
        pred_partial = {
            "company": "BOOK KEEPER SDN BHD",
            "date": "27/12/2017",
            "address": "WRONG ADDRESS",
            "total": "99.99"
        }
        res_part = calculate_entity_f1(pred_partial, self.gt_sample)
        self.assertEqual(res_part["f1"], 0.5)

    def test_anls_calculation(self):
        # Identical text -> ANLS = 1.0
        anls_perfect = calculate_anls(self.gt_sample, self.gt_sample)
        self.assertEqual(anls_perfect, 1.0)

        # Minor typos (within threshold tau=0.5)
        pred_typo = {
            "company": "BOK KEEPER SDN BHD",  # 1 deletion
            "date": "27/12/2017",
            "address": "NO. 12, JALAN MEDAN IPOH 1B, IPOH",
            "total": "18.50"
        }
        anls_typo = calculate_anls(pred_typo, self.gt_sample)
        self.assertGreater(anls_typo, 0.9)
        self.assertLess(anls_typo, 1.0)

        # Complete mismatch -> ANLS = 0.0
        pred_wrong = {
            "company": "XYZ COMPLETELY DIFFERENT",
            "date": "01/01/1990",
            "address": "NOWHERE",
            "total": "0.00"
        }
        anls_wrong = calculate_anls(pred_wrong, self.gt_sample)
        self.assertEqual(anls_wrong, 0.0)

    def test_ted_score(self):
        # Identical -> TED Score = 1.0
        ted_perfect = calculate_ted(self.gt_sample, self.gt_sample)
        self.assertEqual(ted_perfect, 1.0)

        # Nested / modified structure
        pred_mod = {
            "company": "BOOK KEEPER SDN BHD",
            "date": "27/12/2017"
        }
        ted_mod = calculate_ted(pred_mod, self.gt_sample)
        self.assertGreater(ted_mod, 0.0)
        self.assertLess(ted_mod, 1.0)

    def test_rdi_computation(self):
        # F1 across levels: L0=1.0, L1=0.9, L2=0.7, L3=0.5, L4=0.4, L5=0.3
        f1_levels = {
            "L0": 1.0,
            "L1": 0.9,
            "L2": 0.7,
            "L3": 0.5,
            "L4": 0.4,
            "L5": 0.3
        }
        rdi_res = calculate_rdi(f1_levels, base_level="L0")
        self.assertEqual(rdi_res["rdi_by_level"]["L0"], 100.0)
        self.assertEqual(rdi_res["rdi_by_level"]["L1"], 90.0)
        self.assertEqual(rdi_res["rdi_by_level"]["L3"], 50.0)
        self.assertEqual(rdi_res["relative_drop_by_level"]["L3"], 50.0)
        # Mean across L1..L5 = (90 + 70 + 50 + 40 + 30) / 5 = 56.0%
        self.assertAlmostEqual(rdi_res["mean_perturbed_rdi"], 56.0, places=1)


class TestJsonRepairAndExtraction(unittest.TestCase):

    def test_clean_json_parsing(self):
        raw = '{"company": "ACME", "total": "100.00"}'
        parsed = extract_json_from_response(raw)
        self.assertEqual(parsed.get("company"), "ACME")
        self.assertEqual(parsed.get("total"), "100.00")

    def test_markdown_codeblock_extraction(self):
        raw = (
            "Here is the extracted document data:\n"
            "```json\n"
            '{\n  "company": "TECH CORP",\n  "total": "50.00"\n}\n'
            "```\n"
            "Hope this helps!"
        )
        parsed = extract_json_from_response(raw)
        self.assertEqual(parsed.get("company"), "TECH CORP")
        self.assertEqual(parsed.get("total"), "50.00")

    def test_truncated_json_repair(self):
        # Truncated JSON without closing braces / quotes
        raw = '{"company": "TECH CORP", "total": "50.00", "items": [{"name": "item1"'
        parsed = extract_json_from_response(raw)
        self.assertIsInstance(parsed, dict)
        self.assertEqual(parsed.get("company"), "TECH CORP")
        self.assertEqual(parsed.get("total"), "50.00")


class TestDocumentEvaluator(unittest.TestCase):

    def test_evaluator_aggregation(self):
        evaluator = DocumentEvaluator()
        predictions = [
            {
                "id": "sample_0_L0",
                "degradation_level": "L0",
                "prediction": {"company": "ACME", "total": "10.00"},
                "target_json": {"company": "ACME", "total": "10.00"}
            },
            {
                "id": "sample_0_L1",
                "degradation_level": "L1",
                "prediction": {"company": "ACME", "total": "wrong"},
                "target_json": {"company": "ACME", "total": "10.00"}
            },
            {
                "id": "sample_0_L5",
                "degradation_level": "L5",
                "prediction": {},
                "target_json": {"company": "ACME", "total": "10.00"}
            }
        ]

        report = evaluator.evaluate_predictions(predictions)
        self.assertIn("metrics_by_degradation_level", report)
        self.assertIn("rdi_analysis", report)
        self.assertEqual(report["metrics_by_degradation_level"]["L0"]["entity_f1"], 1.0)
        self.assertEqual(report["metrics_by_degradation_level"]["L1"]["entity_f1"], 0.5)
        self.assertEqual(report["metrics_by_degradation_level"]["L5"]["entity_f1"], 0.0)


class TestBaselineInterfaces(unittest.TestCase):

    def test_baseline_instantiation(self):
        cascade = CascadePaddleOCRExtractor()
        self.assertIn("Cascade", cascade.model_name)

        donut = DonutDocumentExtractor()
        self.assertIn("Donut", donut.model_name)

        qwen = Qwen2VLStandardLoRAExtractor()
        self.assertIn("Qwen2-VL", qwen.model_name)


class TestNotebookAndCodeIntegrity(unittest.TestCase):
    """
    Automated regression guard to ensure production notebooks and scripts
    never accidentally commit simulation_mode=True or dry_run=True.
    """

    def test_production_notebooks_do_not_enable_simulation(self):
        import ast
        import json
        import os

        notebooks_dir = os.path.join(os.path.dirname(__file__), "..", "notebooks")
        for nb_file in os.listdir(notebooks_dir):
            if nb_file.endswith(".ipynb"):
                nb_path = os.path.join(notebooks_dir, nb_file)
                with open(nb_path, "r", encoding="utf-8") as f:
                    nb_json = json.load(f)

                for idx, cell in enumerate(nb_json.get("cells", [])):
                    if cell.get("cell_type") != "code":
                        continue
                    src = "".join(cell.get("source", []))
                    if not src.strip():
                        continue

                    # Filter out IPython magics (e.g. %load_ext, !pip) before parsing AST
                    clean_lines = [
                        line for line in src.splitlines()
                        if not line.strip().startswith(("%", "!", "?"))
                    ]
                    clean_src = "\n".join(clean_lines)

                    try:
                        tree = ast.parse(clean_src)
                    except SyntaxError:
                        continue

                    for node in ast.walk(tree):
                        # 1. Check keyword arguments in function calls
                        if isinstance(node, ast.Call):
                            for kw in node.keywords:
                                if kw.arg in ["simulation_mode", "dry_run", "is_mock"]:
                                    if isinstance(kw.value, ast.Constant) and kw.value.value is True:
                                        self.fail(
                                            f"Notebook {nb_file} Cell {idx} calls function with {kw.arg}=True!"
                                        )

                        # 2. Check variable assignments
                        elif isinstance(node, ast.Assign):
                            for target in node.targets:
                                if isinstance(target, ast.Name) and target.id in [
                                    "simulation_mode",
                                    "dry_run",
                                    "is_mock",
                                ]:
                                    if isinstance(node.value, ast.Constant) and node.value.value is True:
                                        self.fail(
                                            f"Notebook {nb_file} Cell {idx} assigns {target.id} = True!"
                                        )

    def test_run_baselines_defaults_to_non_simulated(self):
        import inspect
        from src.evaluation.run_baselines import run_baseline_benchmark

        sig = inspect.signature(run_baseline_benchmark)
        self.assertIn("simulation_mode", sig.parameters)
        self.assertIs(
            sig.parameters["simulation_mode"].default,
            False,
            "run_baseline_benchmark must default to simulation_mode=False!"
        )



if __name__ == "__main__":
    unittest.main()

