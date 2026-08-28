"""
Unit tests for Model Adapters and Training Pipeline (Stage 2 & Stage 3 setup).
"""

import os
import sys
import unittest

_this_dir = os.path.dirname(os.path.abspath(__file__))
_exp_dir = os.path.abspath(os.path.join(_this_dir, ".."))
_root_dir = os.path.abspath(os.path.join(_this_dir, "../.."))
for p in [_exp_dir, _root_dir]:
    if p not in sys.path:
        sys.path.insert(0, p)

try:
    from src.models.adapters import (
        get_standard_lora_config,
        get_targeted_cross_modal_lora_config
    )
    from src.models.train_baseline_lora import train_baseline_lora
except ImportError:
    from experiments.src.models.adapters import (
        get_standard_lora_config,
        get_targeted_cross_modal_lora_config
    )
    from experiments.src.models.train_baseline_lora import train_baseline_lora


class TestModelAdaptersAndTraining(unittest.TestCase):

    def test_standard_lora_config_modules(self):
        try:
            config = get_standard_lora_config(r=16, lora_alpha=32)
            self.assertEqual(config.r, 16)
            self.assertEqual(config.lora_alpha, 32)
            # Baseline 3: visual.merger must NOT be in target_modules
            for mod in config.target_modules:
                self.assertNotIn("visual.merger", mod)
        except RuntimeError:
            # PEFT not installed in local minimal environment
            pass

    def test_targeted_cross_modal_lora_config_modules(self):
        try:
            config = get_targeted_cross_modal_lora_config(r=16, lora_alpha=32)
            self.assertEqual(config.r, 16)
            self.assertEqual(config.lora_alpha, 32)
            # Proposed method: visual.merger MUST be in target_modules
            merger_modules = [m for m in config.target_modules if "visual.merger" in m]
            self.assertGreater(len(merger_modules), 0)
        except RuntimeError:
            pass

    def test_baseline_lora_training_dry_run(self):
        out_dir = "results/checkpoints/test_dry_run"
        res = train_baseline_lora(
            output_dir=out_dir,
            epochs=1,
            batch_size=1,
            dry_run=True
        )
        self.assertEqual(res, out_dir)
        self.assertTrue(os.path.exists(out_dir))


if __name__ == "__main__":
    unittest.main()
