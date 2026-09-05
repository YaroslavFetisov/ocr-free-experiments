"""
Unit tests for Model Adapters and Training Pipeline (Stage 2 & Stage 3 setup).
"""

import os
import sys
import unittest
from unittest import mock

import torch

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
    from src.models.memory_utils import maybe_trim_cuda_cache
except ImportError:
    from experiments.src.models.adapters import (
        get_standard_lora_config,
        get_targeted_cross_modal_lora_config
    )
    from experiments.src.models.train_baseline_lora import train_baseline_lora
    from experiments.src.models.memory_utils import maybe_trim_cuda_cache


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
        # A temporary directory, not results/checkpoints/. Tests that write into the
        # real checkpoint tree leave stub directories behind that look like trained
        # models until you check their size.
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = os.path.join(tmp, "baseline_dry_run")
            res = train_baseline_lora(
                output_dir=out_dir,
                epochs=1,
                batch_size=1,
                dry_run=True
            )
            self.assertEqual(res, out_dir)
            self.assertTrue(os.path.exists(out_dir))


class TestMemoryUtils(unittest.TestCase):
    """
    Unit tests for the shared maybe_trim_cuda_cache() helper (src/models/memory_utils.py),
    which centralizes the periodic VRAM-trimming logic previously duplicated across
    all training and validation loops in train_baseline_lora.py, train_targeted_lora.py,
    and train_full_method.py.
    """

    def test_no_op_when_cuda_unavailable(self):
        with mock.patch.object(torch.cuda, "is_available", return_value=False), \
             mock.patch.object(torch.cuda, "empty_cache") as mock_empty:
            maybe_trim_cuda_cache(step_idx=9, every_n_steps=10)
            mock_empty.assert_not_called()

    def test_trims_on_periodic_step(self):
        with mock.patch.object(torch.cuda, "is_available", return_value=True), \
             mock.patch.object(torch.cuda, "memory_reserved", return_value=1 * (1024 ** 3)), \
             mock.patch.object(torch.cuda, "empty_cache") as mock_empty:
            maybe_trim_cuda_cache(step_idx=9, every_n_steps=10)  # (9+1) % 10 == 0
            mock_empty.assert_called_once()

    def test_no_trim_between_periodic_steps_under_threshold(self):
        with mock.patch.object(torch.cuda, "is_available", return_value=True), \
             mock.patch.object(torch.cuda, "memory_reserved", return_value=1 * (1024 ** 3)), \
             mock.patch.object(torch.cuda, "empty_cache") as mock_empty:
            maybe_trim_cuda_cache(step_idx=3, every_n_steps=10)  # (3+1) % 10 != 0
            mock_empty.assert_not_called()

    def test_trims_when_reserved_exceeds_threshold(self):
        with mock.patch.object(torch.cuda, "is_available", return_value=True), \
             mock.patch.object(torch.cuda, "memory_reserved", return_value=7 * (1024 ** 3)), \
             mock.patch.object(torch.cuda, "empty_cache") as mock_empty:
            maybe_trim_cuda_cache(step_idx=2, every_n_steps=10, reserved_threshold_gb=6.5)
            mock_empty.assert_called_once()

    def test_defaults_do_not_fire_during_healthy_training(self):
        """
        With roundup_power2_divisions/garbage_collection_threshold configured, healthy training
        plateaus near 9.3GB reserved. The helper is an emergency backstop only -- firing at that
        level would release the cached blocks the allocator config relies on for reuse.
        """
        with mock.patch.object(torch.cuda, "is_available", return_value=True), \
             mock.patch.object(torch.cuda, "memory_reserved", return_value=int(9.3 * (1024 ** 3))), \
             mock.patch.object(torch.cuda, "empty_cache") as mock_empty:
            for step in range(150):
                maybe_trim_cuda_cache(step)
            mock_empty.assert_not_called()

    def test_defaults_fire_on_runaway_reserved_memory(self):
        with mock.patch.object(torch.cuda, "is_available", return_value=True), \
             mock.patch.object(torch.cuda, "memory_reserved", return_value=int(11.5 * (1024 ** 3))), \
             mock.patch.object(torch.cuda, "empty_cache") as mock_empty:
            maybe_trim_cuda_cache(step_idx=3)
            mock_empty.assert_called_once()


if __name__ == "__main__":
    unittest.main()
