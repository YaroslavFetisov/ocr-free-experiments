"""
The declared configuration must equal the code that runs.

configs/base_training.yaml is a record, not a runtime input: the trainers carry
their hyperparameters as function defaults and never read the file. That is a
perfectly reasonable arrangement, but only while the two agree -- and for as long
as the file existed they did not. It declared 8 epochs against 6, batch size 2
against 1, learning rate 2.0e-4 against 1e-4 and lora_dropout 0.05 against 0.10.
Four of the most consequential hyperparameters in the study were wrong in the one
file a reviewer would look at first, and nothing could notice.

These tests compare the file against inspect.signature() of the three training
functions, so a change to either side that is not mirrored fails here.
"""
import inspect
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import yaml

from src.models.train_baseline_lora import train_baseline_lora
from src.models.train_targeted_lora import train_targeted_cross_modal_lora
from src.models.train_full_method import train_full_method_with_geometry_loss
from src.models.training_schedule import bbox_head_learning_rate

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG = os.path.join(ROOT, "configs", "base_training.yaml")

TRAINERS = {
    "baseline": train_baseline_lora,
    "targeted": train_targeted_cross_modal_lora,
    "full_method": train_full_method_with_geometry_loss,
}


def defaults(fn):
    return {name: p.default for name, p in inspect.signature(fn).parameters.items()
            if p.default is not inspect.Parameter.empty}


class TestConfigMatchesCode(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        with open(CONFIG, encoding="utf-8") as f:
            cls.cfg = yaml.safe_load(f)

    def assert_all_trainers(self, param, expected, only=None):
        """Every trainer that takes `param` must default it to `expected`."""
        checked = 0
        for name, fn in TRAINERS.items():
            if only and name not in only:
                continue
            d = defaults(fn)
            if param not in d:
                continue
            self.assertAlmostEqual(
                d[param], expected,
                msg="%s: %s is %r in code, %r in base_training.yaml"
                    % (name, param, d[param], expected))
            checked += 1
        self.assertGreater(checked, 0, "no trainer takes %r" % param)

    # ---------------------------------------------------------------- training
    def test_epochs(self):
        self.assert_all_trainers("epochs", self.cfg["training"]["num_train_epochs"])

    def test_batch_size(self):
        self.assert_all_trainers(
            "batch_size", self.cfg["training"]["per_device_train_batch_size"])

    def test_gradient_accumulation(self):
        self.assert_all_trainers(
            "gradient_accumulation_steps",
            self.cfg["training"]["gradient_accumulation_steps"])

    def test_learning_rate(self):
        self.assert_all_trainers("learning_rate", self.cfg["training"]["learning_rate"])

    def test_max_length(self):
        self.assert_all_trainers("max_length", self.cfg["training"]["max_length"])

    def test_max_grad_norm(self):
        # baseline does not expose this parameter; see the divergence noted in
        # TRAINING_CONTRACT.md, section on the trainers
        self.assert_all_trainers("max_grad_norm", self.cfg["training"]["max_grad_norm"],
                                 only=("targeted", "full_method"))

    def test_company_balance_alpha(self):
        self.assert_all_trainers(
            "company_balance_alpha", self.cfg["training"]["company_balance_alpha"])

    def test_bbox_head_learning_rate_rule(self):
        lr = self.cfg["training"]["learning_rate"]
        expected = min(lr * self.cfg["training"]["bbox_head_lr_factor"],
                       self.cfg["training"]["bbox_head_lr_cap"])
        self.assertAlmostEqual(bbox_head_learning_rate(lr), expected)

    # -------------------------------------------------------------------- lora
    def test_lora_rank_alpha_dropout(self):
        self.assert_all_trainers("lora_r", self.cfg["lora"]["r"])
        self.assert_all_trainers("lora_alpha", self.cfg["lora"]["lora_alpha"])
        self.assert_all_trainers("lora_dropout", self.cfg["lora"]["lora_dropout"])

    def test_declared_target_modules_match_the_adapter_configs(self):
        from src.models.adapters import (
            get_standard_lora_config, get_targeted_cross_modal_lora_config)
        declared = self.cfg["lora"]["target_modules"]
        targeted = get_targeted_cross_modal_lora_config(
            r=16, lora_alpha=32, lora_dropout=0.10)
        self.assertEqual(set(declared), set(targeted.target_modules))

        # the baseline adapts the attention projections only, and the config says so
        standard = get_standard_lora_config(
            r=16, lora_alpha=32, lora_dropout=0.10,
            target_modules=["q_proj", "v_proj", "k_proj", "o_proj"])
        self.assertEqual(set(standard.target_modules), set(declared[:4]))

    # -------------------------------------------------------------------- loss
    def test_geometry_loss_coefficients(self):
        self.assert_all_trainers("lambda_max", self.cfg["loss"]["lambda_max"])
        self.assert_all_trainers("e_warmup", self.cfg["loss"]["e_warmup"])
        self.assert_all_trainers("mu_l1", self.cfg["loss"]["mu_l1"])

    # -------------------------------------------------------------------- data
    def test_training_levels_exclude_the_out_of_distribution_ones(self):
        train_levels = self.cfg["data"]["training_degradation_levels"]
        bench_levels = self.cfg["data"]["benchmark_degradation_levels"]
        self.assertEqual(train_levels, ["L0", "L1", "L2", "L3"])
        self.assertEqual(set(bench_levels) - set(train_levels), {"L4", "L5"})

        with open(os.path.join(ROOT, "src/data/dataset.py"), encoding="utf-8") as f:
            src = f.read()
        for level in train_levels:
            self.assertIn("DegradationLevel.%s" % level, src)
        for level in ("L4", "L5"):
            self.assertNotIn("DegradationLevel.%s" % level, src)

    def test_split_parameters(self):
        from src.data.split_utils import create_stratified_grouped_split
        d = defaults(create_stratified_grouped_split)
        self.assertAlmostEqual(d["val_ratio"], self.cfg["data"]["split"]["val_ratio"])
        self.assertEqual(d["seed"], self.cfg["data"]["split"]["seed"])
        self.assertEqual(d["giant_threshold"],
                         self.cfg["data"]["split"]["giant_threshold"])

    # ------------------------------------------------------------------ vision
    def test_vision_pixel_budget(self):
        from src.data.dataset import MultimodalDocumentDataset
        d = defaults(MultimodalDocumentDataset.__init__)
        self.assertEqual(d["max_pixels"], self.cfg["model"]["vision"]["max_pixels"])
        self.assertEqual(d["min_pixels"], self.cfg["model"]["vision"]["min_pixels"])


class TestDeclaredDatasetsAreTheDatasetsLoaded(unittest.TestCase):
    """A module header naming a dataset it never opens misdescribes the method.

    train_full_method.py declared "Datasets: SROIE Task 3 + FUNSD with bounding
    box supervision" while loading SROIE alone. FUNSD carries the multi-column
    form layouts, so the header claims a training distribution -- and therefore a
    scope of result -- that no run ever saw. It is the same drift as
    base_training.yaml declaring 8 epochs against 6, in the place a reader looks
    before the code.
    """

    PARSERS = {
        "SROIE": "SROIEParser",
        "FUNSD": "FUNSDParser",
        "WildReceipt": "WildReceiptParser",
    }

    TRAINER_FILES = [
        "src/models/train_baseline_lora.py",
        "src/models/train_targeted_lora.py",
        "src/models/train_full_method.py",
    ]

    @staticmethod
    def _declaration_lines(header):
        """The 'Dataset:' / 'Datasets:' lines -- the claim, not the prose.

        Only the declaration is checked, so a header may still discuss a dataset
        it does not train on (FUNSD is parsed for notebook 00 and is the open
        question for H2) without the rule mistaking commentary for a claim.
        """
        return [line for line in header.splitlines()
                if line.strip().lstrip("- ").lower().startswith(("dataset:", "datasets:"))]

    def test_each_trainer_loads_every_dataset_it_declares(self):
        import ast
        for rel in self.TRAINER_FILES:
            with open(os.path.join(ROOT, rel), encoding="utf-8") as f:
                source = f.read()
            tree = ast.parse(source)
            declared = " ".join(self._declaration_lines(ast.get_docstring(tree) or ""))
            imported = {n.name for node in ast.walk(tree)
                        if isinstance(node, (ast.Import, ast.ImportFrom))
                        for n in node.names}
            for dataset, parser in self.PARSERS.items():
                if dataset.lower() not in declared.lower():
                    continue
                self.assertIn(
                    parser, imported,
                    "%s declares %s but never imports %s -- the header names a "
                    "training distribution no run used" % (rel, dataset, parser))

    def test_every_trainer_declares_its_dataset(self):
        """A rule that only fires on a declaration needs the declaration present."""
        import ast
        for rel in self.TRAINER_FILES:
            with open(os.path.join(ROOT, rel), encoding="utf-8") as f:
                tree = ast.parse(f.read())
            lines = self._declaration_lines(ast.get_docstring(tree) or "")
            self.assertTrue(lines, "%s states no dataset at all" % rel)


class TestHeadersMatchTheDefaults(unittest.TestCase):
    """A hyperparameter written in a module header is a claim like any other.

    base_training.yaml was brought back in line with the code, but the same four
    numbers are also stated in the headers of the training scripts, and there
    they were never checked. train_baseline_lora.py declared "epochs=5..8,
    batch_size=4, lr=2e-4" against defaults of 6, 1 and 1e-4 -- a range where
    there is a value, the effective batch where there is the per-device batch,
    and the learning rate of a different study.
    """

    ALIASES = {
        "epochs": "epochs",
        "num_train_epochs": "epochs",
        "batch_size": "batch_size",
        "per_device_batch_size": "batch_size",
        "lr": "learning_rate",
        "learning_rate": "learning_rate",
        "dropout": "lora_dropout",
        "lora_dropout": "lora_dropout",
        "lora_alpha": "lora_alpha",
        "grad_accum": "gradient_accumulation_steps",
        "gradient_accumulation_steps": "gradient_accumulation_steps",
    }

    def test_no_header_states_a_hyperparameter_the_code_contradicts(self):
        import ast
        import re
        files = {
            "src/models/train_baseline_lora.py": train_baseline_lora,
            "src/models/train_targeted_lora.py": train_targeted_cross_modal_lora,
            "src/models/train_full_method.py": train_full_method_with_geometry_loss,
        }
        for rel, fn in files.items():
            with open(os.path.join(ROOT, rel), encoding="utf-8") as f:
                header = ast.get_docstring(ast.parse(f.read())) or ""
            actual = defaults(fn)
            for name, written in re.findall(r"\b(\w+)\s*=\s*([0-9][\w.\-+]*)", header):
                param = self.ALIASES.get(name.lower())
                if param is None or param not in actual:
                    continue
                try:
                    stated = float(written)
                except ValueError:
                    self.fail("%s: header states %s=%s, which is not a value; the "
                              "code runs %s=%r"
                              % (rel, name, written, param, actual[param]))
                self.assertAlmostEqual(
                    stated, float(actual[param]), places=7,
                    msg="%s: header states %s=%s, the code runs %s=%r"
                        % (rel, name, written, param, actual[param]))

    def test_no_header_calls_the_training_data_clean(self):
        """Training samples carry degradations L0-L3; only the benchmark is clean."""
        import ast
        for rel in ["src/models/train_baseline_lora.py",
                    "src/models/train_targeted_lora.py",
                    "src/models/train_full_method.py"]:
            with open(os.path.join(ROOT, rel), encoding="utf-8") as f:
                source = f.read()
            header = (ast.get_docstring(ast.parse(source)) or "").lower()
            if "clean" not in header:
                continue
            self.assertNotIn(
                'degradation_level="random"', source,
                "%s calls its training set clean while building it with "
                'degradation_level="random"' % rel)


if __name__ == "__main__":
    unittest.main()
