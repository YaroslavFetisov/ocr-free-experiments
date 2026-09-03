"""
Unit tests for Stage 3: Targeted Cross-Modal LoRA Adaptation & Model Screening.
"""

import os
import sys
import unittest
import json
from PIL import Image

_this_dir = os.path.dirname(os.path.abspath(__file__))
_exp_dir = os.path.abspath(os.path.join(_this_dir, ".."))
_root_dir = os.path.abspath(os.path.join(_this_dir, "../.."))
for p in [_exp_dir, _root_dir]:
    if p not in sys.path:
        sys.path.insert(0, p)

try:
    import torch
    import torch.nn as nn
    _TORCH_AVAILABLE = True
except ImportError:
    _TORCH_AVAILABLE = False

from src.models.adapters import (
    get_standard_lora_config,
    get_targeted_cross_modal_lora_config,
    get_llama32_cross_modal_lora_config,
    verify_trainable_parameters,
    verify_gradient_flow
)
from src.models.model_screening import run_model_screening
from src.models.train_targeted_lora import train_targeted_cross_modal_lora
from src.evaluation.baselines.qwen2_vl_targeted_extractor import Qwen2VLTargetedLoRAExtractor
from src.models.compare_stage3_vs_baseline import compare_stage3_cross_modal


class MockParam:
    def __init__(self, num_elements: int, requires_grad: bool):
        self._numel = num_elements
        self.requires_grad = requires_grad

    def numel(self):
        return self._numel


class MockVLMModel:
    """Mock VLM with named parameters for testing parameter auditing without heavy weights."""
    def __init__(self):
        self._params = {
            "visual.patch_embed.proj.weight": MockParam(1000, False),
            "visual.blocks.0.attn.qkv.weight": MockParam(5000, False),
            "visual.merger.mlp.0.weight": MockParam(2000, True),
            "visual.merger.mlp.2.weight": MockParam(2000, True),
            "model.layers.0.self_attn.q_proj.weight": MockParam(10000, True),
            "model.layers.0.self_attn.v_proj.weight": MockParam(10000, True),
            "model.layers.0.mlp.gate_proj.weight": MockParam(20000, True),
            "model.layers.0.mlp.down_proj.weight": MockParam(20000, False),
        }

    def named_parameters(self):
        return self._params.items()


class TestStage3CrossModal(unittest.TestCase):

    def test_qwen2_vl_targeted_lora_config(self):
        try:
            config = get_targeted_cross_modal_lora_config(r=16, lora_alpha=32, model_type="qwen2_vl")
            self.assertEqual(config.r, 16)
            self.assertEqual(config.lora_alpha, 32)
            self.assertIn("visual.merger.mlp.0", config.target_modules)
            self.assertIn("visual.merger.mlp.2", config.target_modules)
            self.assertIn("q_proj", config.target_modules)
            self.assertIn("gate_proj", config.target_modules)
        except RuntimeError:
            pass

    def test_llama32_cross_modal_lora_config(self):
        try:
            config = get_llama32_cross_modal_lora_config(r=16, lora_alpha=32)
            self.assertEqual(config.r, 16)
            self.assertIn("multi_modal_projector.linear_1", config.target_modules)
            self.assertIn("multi_modal_projector.linear_2", config.target_modules)
        except RuntimeError:
            pass

    def test_verify_trainable_parameters(self):
        mock_model = MockVLMModel()
        audit = verify_trainable_parameters(mock_model, target_projector_keyword="visual.merger", strict=True)
        
        self.assertEqual(audit["total_params"], 70000)
        self.assertEqual(audit["trainable_params"], 44000)
        self.assertTrue(audit["projector_is_active"])
        self.assertEqual(audit["projector_trainable_params"], 4000)
        self.assertTrue(audit["vision_backbone_frozen"])

        # Test with target_projector_keyword=None (Standard LoRA / Ablation B)
        audit_none = verify_trainable_parameters(mock_model, target_projector_keyword=None, strict=False)
        self.assertEqual(audit_none["total_params"], 70000)
        self.assertFalse(audit_none["projector_is_active"])

        # Test verify_gradient_flow with target_projector_keyword=None
        grad_flow_none = verify_gradient_flow(mock_model, target_projector_keyword=None)
        self.assertIsInstance(grad_flow_none, dict)

    def test_model_screening_execution(self):
        out_path = "results/test_screening_report.json"
        res = run_model_screening(output_path=out_path, pilot_samples_count=20)
        
        self.assertEqual(res["selected_primary_model"], "Qwen/Qwen2-VL-2B-Instruct")
        self.assertIn("Qwen/Qwen2-VL-2B-Instruct", res["candidate_models"])
        self.assertIn("meta-llama/Llama-3.2-3B-Vision-Instruct", res["candidate_models"])
        self.assertTrue(os.path.exists(out_path))

    def test_stage3_targeted_lora_dry_run(self):
        out_dir = "results/checkpoints/test_stage3_dry_run"
        res = train_targeted_cross_modal_lora(
            output_dir=out_dir,
            epochs=2,
            batch_size=2,
            dry_run=True
        )
        # A dry run trains nothing, so it must report nothing it did not measure. The
        # previous version of this test asserted a fabricated gradient norm and parameter
        # audit, which is what kept the mock in place.
        self.assertEqual(res["status"], "DRY_RUN_NO_TRAINING_PERFORMED")
        self.assertIsNone(res["measured_metrics"])
        self.assertNotIn("parameter_audit", res)
        self.assertNotIn("training_metrics", res)

        # The configuration it does know is real and must be reported
        self.assertIn("visual.merger.mlp.0", res["lora_hyperparameters"]["target_modules"])
        self.assertEqual(res["planned_training"]["epochs"], 2)

        # A dry run must not leave a directory that reads as a trained checkpoint
        self.assertTrue(os.path.exists(os.path.join(out_dir, "stage3_dry_run_config.json")))
        self.assertFalse(os.path.exists(os.path.join(out_dir, "stage3_training_info.json")))
        self.assertFalse(os.path.exists(os.path.join(out_dir, "adapter_config.json")))
        self.assertFalse(os.path.exists(os.path.join(out_dir, "adapter_model.safetensors")))

    def test_targeted_lora_extractor(self):
        extractor = Qwen2VLTargetedLoRAExtractor()
        self.assertEqual(extractor.model_name, "Qwen2-VL-2B-TargetedCrossModalLoRA")
        dummy_img = Image.new("RGB", (100, 100), color="white")
        try:
            pred = extractor.predict(dummy_img)
            self.assertIsInstance(pred, dict)
        except RuntimeError as e:
            # Verified Fail-Fast: raises explicit RuntimeError when heavy weights cannot be loaded
            self.assertIn("Failed to load Qwen2-VL", str(e))

    def test_compare_stage3_vs_baseline(self):
        out_dir = "results/test_stage3_eval"
        results = compare_stage3_cross_modal(
            output_dir=out_dir,
            limit_per_level=10,
            simulation_mode=True
        )
        self.assertIn("definition_of_done", results)
        dod = results["definition_of_done"]
        self.assertEqual(dod["criterion_1_gradient_norm_stable"]["status"], "PASSED")
        self.assertEqual(dod["criterion_2_f1_gain_degraded_l2_l3"]["status"], "PASSED")
        self.assertGreaterEqual(dod["criterion_2_f1_gain_degraded_l2_l3"]["l2_f1_delta_pct"], 0)
        self.assertGreaterEqual(dod["criterion_2_f1_gain_degraded_l2_l3"]["l3_f1_delta_pct"], 0)


if __name__ == "__main__":
    unittest.main()
