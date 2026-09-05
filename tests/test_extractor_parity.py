"""
The four Qwen2-VL extractors must differ only in which adapter they load.

They exist to be compared against one another: Standard LoRA, Cross-Modal LoRA,
GeoLoss and the Full Method are one ablation matrix, and a difference between
them that is not the adapter is a confound in the result, not a detail.

Each is a separate class with its own copy of load_model and predict, so a fix
applied to one does not reach the others. That has already happened twice.
Qwen2VLGeoLossExtractor was loading the base model without
`attn_implementation="sdpa"` while the other three set it, so Ablation B ran its
inference on a different attention kernel from the models it is measured against.
And the None-check on the tokenizer was added to three of the four.

These tests compare the loading arguments and the generation arguments across all
four by parsing the source, because instantiating them downloads a 2B model.
"""
import ast
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASELINES = os.path.join(ROOT, "src", "evaluation", "baselines")

# class -> file it lives in
EXTRACTORS = {
    "Qwen2VLStandardLoRAExtractor": "qwen2_vl_baseline.py",
    "Qwen2VLTargetedLoRAExtractor": "qwen2_vl_targeted_extractor.py",
    "Qwen2VLGeoLossExtractor": "qwen2_vl_full_method_extractor.py",
    "Qwen2VLFullMethodExtractor": "qwen2_vl_full_method_extractor.py",
}


def _class_node(filename, class_name):
    with open(os.path.join(BASELINES, filename), encoding="utf-8") as f:
        tree = ast.parse(f.read())
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            return node
    raise AssertionError("%s not found in %s" % (class_name, filename))


def _call_keywords(class_node, func_name):
    """Keyword argument names of the named call inside this class."""
    found = []
    for node in ast.walk(class_node):
        if not isinstance(node, ast.Call):
            continue
        name = None
        if isinstance(node.func, ast.Attribute):
            name = node.func.attr
        elif isinstance(node.func, ast.Name):
            name = node.func.id
        if name != func_name:
            continue
        kwargs = {k.arg for k in node.keywords if k.arg is not None}
        found.append(kwargs)
    return found


class TestExtractorsLoadTheModelIdentically(unittest.TestCase):
    """Anything but the adapter path must be the same for all four."""

    def setUp(self):
        self.load_kwargs = {}
        for cls, filename in EXTRACTORS.items():
            node = _class_node(filename, cls)
            calls = _call_keywords(node, "from_pretrained")
            # the processor is loaded with from_pretrained too; the model call is the
            # one carrying torch_dtype
            model_calls = [c for c in calls if "torch_dtype" in c]
            self.assertEqual(len(model_calls), 1,
                             "%s: expected one model load, found %d" % (cls, len(model_calls)))
            self.load_kwargs[cls] = model_calls[0]

    def test_every_extractor_sets_the_same_loading_arguments(self):
        reference_cls = "Qwen2VLStandardLoRAExtractor"
        reference = self.load_kwargs[reference_cls]
        for cls, kwargs in self.load_kwargs.items():
            self.assertEqual(
                kwargs, reference,
                "%s loads the base model with %s, %s with %s -- a difference that is "
                "not the adapter is a confound in the ablation"
                % (cls, sorted(kwargs), reference_cls, sorted(reference)))

    def test_every_extractor_pins_the_attention_implementation(self):
        """SDPA on one model and the default on another is not a fair comparison."""
        for cls, kwargs in self.load_kwargs.items():
            self.assertIn("attn_implementation", kwargs,
                          "%s does not pin the attention implementation" % cls)

    def test_every_extractor_pins_dtype_and_device_map(self):
        for cls, kwargs in self.load_kwargs.items():
            self.assertIn("torch_dtype", kwargs, cls)
            self.assertIn("device_map", kwargs, cls)


class TestExtractorsGenerateIdentically(unittest.TestCase):
    """Decoding settings decide the output; they must not vary between models."""

    def test_generation_arguments_are_the_same_for_all_four(self):
        seen = {}
        for cls, filename in EXTRACTORS.items():
            node = _class_node(filename, cls)
            calls = _call_keywords(node, "generate")
            self.assertEqual(len(calls), 1, "%s: expected one generate call" % cls)
            seen[cls] = calls[0]
        reference = seen["Qwen2VLStandardLoRAExtractor"]
        for cls, kwargs in seen.items():
            self.assertEqual(kwargs, reference,
                             "%s generates with %s against %s"
                             % (cls, sorted(kwargs), sorted(reference)))

    def test_greedy_decoding_everywhere(self):
        """do_sample=False, or the benchmark is not reproducible."""
        for cls, filename in EXTRACTORS.items():
            node = _class_node(filename, cls)
            for call in ast.walk(node):
                if not (isinstance(call, ast.Call)
                        and isinstance(call.func, ast.Attribute)
                        and call.func.attr == "generate"):
                    continue
                sampling = [k for k in call.keywords if k.arg == "do_sample"]
                self.assertEqual(len(sampling), 1, "%s: do_sample not set" % cls)
                self.assertIs(sampling[0].value.value, False,
                              "%s samples instead of decoding greedily" % cls)


class TestExtractorsGuardTheirCheckpoints(unittest.TestCase):
    """Every one must verify real weights, not just a directory."""

    def test_each_checks_for_the_weight_file(self):
        for cls, filename in EXTRACTORS.items():
            with open(os.path.join(BASELINES, filename), encoding="utf-8") as f:
                src = f.read()
            self.assertIn("adapter_model.safetensors", src,
                          "%s does not verify the weight file" % cls)

    def test_each_guards_the_tokenizer_against_none(self):
        """Added to three of the four; the fourth was left behind."""
        for cls, filename in EXTRACTORS.items():
            node = _class_node(filename, cls)
            src = ast.unparse(node)
            if "hasattr(self.processor, 'tokenizer')" not in src:
                continue
            self.assertIn("self.processor.tokenizer is not None", src,
                          "%s checks hasattr but not None" % cls)


if __name__ == "__main__":
    unittest.main()
