"""
Nothing may write a metrics file it did not measure.

`run_baseline_benchmark` carried a `simulation_mode` switch that skipped the
extractor entirely and built predictions from a hardcoded table of per-level F1
probabilities "matching published literature baselines", then wrote them to
`results/baseline_metrics.json` -- the same filename, the same schema and the
same summary tables a real run produces. The only thing separating a measurement
from an invention was a boolean inside the file.

The existing guard against this was a test asserting the flag *defaults* to
False. That pins a default one keystroke from being flipped while leaving the
fabrication in place; it protects the call site, not the artifact. The same
defect was already removed from the trainers, where a dry run used to write
`training_info.json` with a fabricated gradient norm.

The rule here is stronger: the switch must not exist, the score tables must not
exist, and no artifact in results/ may be marked simulated.
"""
import ast
import inspect
import json
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

LEVELS = {"L0", "L1", "L2", "L3", "L4", "L5"}

# Names that have meant "produce output without doing the work" in this project.
FABRICATION_SWITCHES = {"simulation_mode", "simulate", "is_mock", "mock_mode",
                        "placeholder_mode", "fake_metrics"}


def _walk(bases):
    for base in bases:
        for dirpath, _dirnames, filenames in os.walk(os.path.join(ROOT, base)):
            if "__pycache__" in dirpath:
                continue
            for name in sorted(filenames):
                if name.endswith(".py"):
                    full = os.path.join(dirpath, name)
                    yield os.path.relpath(full, ROOT).replace("\\", "/"), full


def _source_files():
    """Everything shipped as part of the pipeline."""
    return _walk(("src", "runners"))


def _string_bindings(tree):
    """Names bound to a string literal anywhere in the module.

    The scripts under audit never pass the path inline -- they assign
    `info_path = "results/.../full_method_training_info.json"` first and open
    the name. A detector that only reads literals inside the open() call passes
    on both of them, which is how this test first came out green.
    """
    bound = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant) \
                and isinstance(node.value.value, str):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    bound[target.id] = node.value.value
    return bound


def _write_targets(tree):
    """Paths handed to open(..., 'w'), resolving simple string variables."""
    bound = _string_bindings(tree)
    targets = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        name = None
        if isinstance(node.func, ast.Name):
            name = node.func.id
        elif isinstance(node.func, ast.Attribute):
            name = node.func.attr
        if name != "open" or not node.args:
            continue
        mode = ""
        for kw in node.keywords:
            if kw.arg == "mode" and isinstance(kw.value, ast.Constant):
                mode = str(kw.value.value)
        if len(node.args) > 1 and isinstance(node.args[1], ast.Constant):
            mode = str(node.args[1].value)
        if "w" not in mode and "a" not in mode:
            continue
        for sub in ast.walk(node.args[0]):
            if isinstance(sub, ast.Constant) and isinstance(sub.value, str):
                targets.append((node.lineno, sub.value))
            elif isinstance(sub, ast.Name) and sub.id in bound:
                targets.append((node.lineno, bound[sub.id]))
    return targets


def is_simulated(payload):
    """True if a loaded results payload admits it was not measured.

    Kept as a plain function so the rule can be exercised against a synthetic
    payload as well as against the real artifacts -- a guard that only ever sees
    honest files never demonstrates that it can fail.
    """
    if not isinstance(payload, dict):
        return False
    if payload.get("is_simulated") is True:
        return True
    mode = payload.get("evaluation_mode")
    if isinstance(mode, str) and ("placeholder" in mode.lower()
                                  or "simulat" in mode.lower()):
        return True
    status = payload.get("status")
    if isinstance(status, str) and "DRY_RUN" in status.upper():
        return True
    return False


class TestNoFabricationSwitch(unittest.TestCase):
    """A parameter that skips inference is the defect, not its default value."""

    def test_run_baseline_benchmark_has_no_simulation_switch(self):
        from src.evaluation.run_baselines import run_baseline_benchmark
        params = set(inspect.signature(run_baseline_benchmark).parameters)
        found = params & FABRICATION_SWITCHES
        self.assertEqual(
            found, set(),
            "run_baseline_benchmark still accepts %s: a benchmark that can "
            "invent its own predictions writes them to the same file, with the "
            "same schema, as a real run" % sorted(found))

    def test_no_benchmark_entry_point_offers_a_simulate_flag(self):
        offenders = []
        for rel, full in _source_files():
            with open(full, encoding="utf-8") as f:
                tree = ast.parse(f.read())
            for node in ast.walk(tree):
                if not (isinstance(node, ast.Call)
                        and isinstance(node.func, ast.Attribute)
                        and node.func.attr == "add_argument"):
                    continue
                for arg in node.args:
                    if not (isinstance(arg, ast.Constant)
                            and isinstance(arg.value, str)):
                        continue
                    flag = arg.value.lstrip("-").replace("-", "_")
                    if flag in FABRICATION_SWITCHES:
                        offenders.append("%s:%d --%s" % (rel, node.lineno, flag))
        self.assertEqual(
            offenders, [],
            "a command-line switch for fabricated output:\n  "
            + "\n  ".join(offenders))


class TestNoHardcodedScoreTables(unittest.TestCase):
    """The score table is the fabrication; without it nothing can be invented."""

    def test_no_module_holds_a_per_level_score_table(self):
        offenders = []
        for rel, full in _source_files():
            with open(full, encoding="utf-8") as f:
                tree = ast.parse(f.read())
            for node in ast.walk(tree):
                if not isinstance(node, ast.Dict):
                    continue
                keys = {k.value for k in node.keys
                        if isinstance(k, ast.Constant) and isinstance(k.value, str)}
                if not keys or not keys <= LEVELS or len(keys) < 3:
                    continue
                numeric = [v for v in node.values
                           if isinstance(v, ast.Constant)
                           and isinstance(v.value, float)]
                if len(numeric) == len(node.values):
                    offenders.append("%s:%d %s" % (rel, node.lineno, sorted(keys)))
        self.assertEqual(
            offenders, [],
            "a literal table of per-level scores -- the only reason to write one "
            "is to emit numbers nothing measured:\n  " + "\n  ".join(offenders))


class TestNothingRewritesArtifactsFromLiterals(unittest.TestCase):
    """A script that types a result out by hand is the same defect by another route.

    src/tools/ collected one-off scripts from a single debugging day.
    `sync_real_training_info.py` wrote a hand-typed full_method_training_info.json
    -- epoch losses, geometry losses and hyperparameters as literals -- over the
    file the trainer produces, declaring learning_rate 2e-4 and dropout 0.05
    against the 1e-4 and 0.10 the code actually trains with. `fix_nb01.py`
    rewrote a notebook cell from a hardcoded list of source lines, including the
    `simulation_mode=False` argument that no longer exists.

    Both write into the record. Only the run that measured something may write
    what it measured.
    """

    TRAINERS = {
        "src/models/train_baseline_lora.py",
        "src/models/train_targeted_lora.py",
        "src/models/train_full_method.py",
    }

    def test_only_the_trainers_write_a_training_info_file(self):
        offenders = []
        for rel, full in _walk(("src", "runners")):
            if rel in self.TRAINERS:
                continue
            with open(full, encoding="utf-8") as f:
                tree = ast.parse(f.read())
            for lineno, target in _write_targets(tree):
                if "training_info" in target:
                    offenders.append("%s:%d %s" % (rel, lineno, target))
        self.assertEqual(
            offenders, [],
            "writes a training record it did not produce:\n  " + "\n  ".join(offenders))

    def test_no_script_rewrites_a_notebook(self):
        offenders = []
        for rel, full in _walk(("src", "runners")):
            with open(full, encoding="utf-8") as f:
                tree = ast.parse(f.read())
            for lineno, target in _write_targets(tree):
                if target.endswith(".ipynb"):
                    offenders.append("%s:%d %s" % (rel, lineno, target))
        self.assertEqual(
            offenders, [],
            "rewrites a notebook from hardcoded source lines, which silently "
            "reverts whatever the notebook actually says:\n  " + "\n  ".join(offenders))


class TestSimulatedArtifactsAreRecognised(unittest.TestCase):
    """The detector itself, exercised on payloads that are known simulated."""

    def test_flags_an_explicitly_simulated_payload(self):
        self.assertTrue(is_simulated({"is_simulated": True, "models": {}}))

    def test_flags_a_placeholder_evaluation_mode(self):
        self.assertTrue(is_simulated(
            {"evaluation_mode": "pre_gpu_verification_placeholder"}))

    def test_flags_a_dry_run_payload(self):
        self.assertTrue(is_simulated(
            {"status": "DRY_RUN_NO_TRAINING_PERFORMED"}))

    def test_accepts_a_measured_payload(self):
        self.assertFalse(is_simulated(
            {"evaluation_mode": "physical_gpu_inference", "is_simulated": False}))


class TestNoStoredArtifactIsSimulated(unittest.TestCase):
    """And the same rule applied to what is actually on disk."""

    def test_no_results_file_is_marked_simulated(self):
        results_dir = os.path.join(ROOT, "results")
        if not os.path.isdir(results_dir):
            self.skipTest("no results directory")
        offenders = []
        for name in sorted(os.listdir(results_dir)):
            if not name.endswith(".json"):
                continue
            path = os.path.join(results_dir, name)
            try:
                with open(path, encoding="utf-8") as f:
                    payload = json.load(f)
            except (ValueError, OSError):
                continue
            if is_simulated(payload):
                offenders.append(name)
        self.assertEqual(
            offenders, [],
            "reported results that were never measured:\n  " + "\n  ".join(offenders))


if __name__ == "__main__":
    unittest.main()
