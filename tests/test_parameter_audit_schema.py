"""
The parameter audit reports each quantity under exactly one name.

verify_trainable_parameters returned four quantities twice, under two names each:
total_params / total_parameters, trainable_params / trainable_parameters,
trainable_pct / trainable_percentage, projector_is_active / projector_trainable.
Both consumers then read both names defensively --
`audit.get("total_params", audit.get("total_parameters", 0))` -- eight times over
two files. That is a rename that was started and never finished, papered over on
both sides so that neither side could be wrong and neither could be right either.

The cost is not cosmetic. A reader of a training_info.json cannot tell which name
is authoritative, a third consumer has to guess, and a typo in one alias is
invisible because the other one answers.
"""
import ast
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.models.adapters import verify_trainable_parameters

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# the name each quantity is reported under, and the alias that must be gone
CANONICAL = {
    "total_params": "total_parameters",
    "trainable_params": "trainable_parameters",
    "trainable_pct": "trainable_percentage",
    "projector_is_active": "projector_trainable",
}

TRAINERS = [
    "src/models/train_baseline_lora.py",
    "src/models/train_targeted_lora.py",
    "src/models/train_full_method.py",
]


class _TinyModel:
    """Two parameters, one of them inside a 'visual.merger' module."""

    class _P:
        def __init__(self, n, grad):
            self._n = n
            self.requires_grad = grad

        def numel(self):
            return self._n

    def __init__(self):
        self._named = [
            ("visual.merger.mlp.0.weight", self._P(1000, True)),
            ("model.layers.0.self_attn.q_proj.weight", self._P(9000, False)),
        ]

    def named_parameters(self):
        return iter(self._named)

    def parameters(self):
        return (p for _n, p in self._named)


class TestAuditReportsEachQuantityOnce(unittest.TestCase):

    def setUp(self):
        self.audit = verify_trainable_parameters(
            _TinyModel(), target_projector_keyword="visual.merger", strict=False)

    def test_canonical_names_are_present(self):
        for name in CANONICAL:
            self.assertIn(name, self.audit)

    def test_aliases_are_gone(self):
        for canonical, alias in CANONICAL.items():
            self.assertNotIn(
                alias, self.audit,
                "%r duplicates %r; one quantity, one name" % (alias, canonical))

    def test_no_new_alias_pair_can_appear(self):
        """A guard against the same rename being abandoned again.

        Checks the shape of the names, not their values. An earlier version of this
        test flagged any two numeric keys sharing a value, which is wrong: on this
        fixture projector_params and projector_trainable_params are both 1000 because
        every projector parameter happens to be trainable, and that is a legitimate
        coincidence rather than a duplicated field.
        """
        synonyms = [("_params", "_parameters"), ("_pct", "_percentage"),
                    ("projector_is_active", "projector_trainable")]
        keys = set(self.audit)
        for key in keys:
            for short, long in synonyms:
                for a, b in ((short, long), (long, short)):
                    if key.endswith(a) or key == a:
                        twin = key[:-len(a)] + b if key.endswith(a) else b
                        self.assertNotIn(
                            twin, keys - {key},
                            "%r and %r are two spellings of one field" % (key, twin))

    def test_the_numbers_are_still_right(self):
        self.assertEqual(self.audit["total_params"], 10000)
        self.assertEqual(self.audit["trainable_params"], 1000)
        self.assertAlmostEqual(self.audit["trainable_pct"], 10.0)
        self.assertTrue(self.audit["projector_is_active"])


class TestConsumersReadOneName(unittest.TestCase):
    """No caller may hedge between two spellings of the same field."""

    def test_no_trainer_reads_an_alias(self):
        for rel in TRAINERS:
            with open(os.path.join(ROOT, rel), encoding="utf-8") as f:
                tree = ast.parse(f.read())
            for node in ast.walk(tree):
                if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                        and node.func.attr == "get"):
                    continue
                for arg in node.args:
                    if isinstance(arg, ast.Constant) and arg.value in CANONICAL.values():
                        self.fail("%s reads the alias %r" % (rel, arg.value))

    def test_no_trainer_nests_a_get_inside_a_get(self):
        """`audit.get(a, audit.get(b, 0))` is the shape the rename left behind."""
        for rel in TRAINERS:
            with open(os.path.join(ROOT, rel), encoding="utf-8") as f:
                tree = ast.parse(f.read())
            for node in ast.walk(tree):
                if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                        and node.func.attr == "get"):
                    continue
                for arg in node.args[1:]:
                    if (isinstance(arg, ast.Call) and isinstance(arg.func, ast.Attribute)
                            and arg.func.attr == "get"):
                        self.fail("%s hedges between two field names at line %d"
                                  % (rel, node.lineno))


if __name__ == "__main__":
    unittest.main()
