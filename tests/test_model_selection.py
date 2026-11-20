# -*- coding: utf-8 -*-
"""
Choosing which benchmark models run, and whether Qwen2-VL is quantised.

The absolute-score diagnostic showed 4-bit quantisation halves zero-shot
accuracy on clean receipts. To check that the method's advantage does not
depend on it, the benchmark must be able to run a subset of models in bf16
without touching the default (all models, 4-bit) that runs 1-5 used.
"""
import os
import sys
import unittest
from functools import partial

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.evaluation.model_selection import select_models


class Quantisable:
    def __init__(self, adapter_path="a", load_in_4bit=True):
        self.adapter_path = adapter_path
        self.load_in_4bit = load_in_4bit


class NotQuantisable:          # Donut, the OCR cascade
    def __init__(self):
        self.load_in_4bit = None


MODELS = [
    ("0_zero", Quantisable),
    ("2_donut", NotQuantisable),
    ("7_run5", partial(Quantisable, adapter_path="b")),
]


class TestSelectModels(unittest.TestCase):

    def test_default_changes_nothing(self):
        self.assertEqual(select_models(MODELS), MODELS)
        self.assertEqual(select_models(MODELS, only="", load_in_4bit=True), MODELS)

    def test_only_keeps_the_named_models_in_order(self):
        keys = [k for k, _ in select_models(MODELS, only="7_run5,0_zero")]
        self.assertEqual(keys, ["0_zero", "7_run5"])

    def test_unknown_model_name_fails(self):
        with self.assertRaises(ValueError):
            select_models(MODELS, only="0_zero,9_typo")

    def test_bf16_reaches_every_quantisable_model(self):
        chosen = dict(select_models(MODELS, load_in_4bit=False))
        self.assertFalse(chosen["0_zero"]().load_in_4bit)
        run5 = chosen["7_run5"]()
        self.assertFalse(run5.load_in_4bit)
        self.assertEqual(run5.adapter_path, "b")        # earlier arguments kept

    def test_bf16_leaves_other_models_alone(self):
        chosen = dict(select_models(MODELS, load_in_4bit=False))
        self.assertIs(chosen["2_donut"], NotQuantisable)


if __name__ == "__main__":
    unittest.main()
