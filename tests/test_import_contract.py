"""
The project must have exactly one import root, and every entry point must run.

Three separate bootstrap dialects grew here. Newer files put the experiments
directory on sys.path and import `src.*`. Older ones put *two* directories on
sys.path -- the experiments directory and its parent -- and then wrap their
framework imports in `try: from src.X import Y / except ImportError: from
experiments.src.X import Y`. And `train_baseline_lora.py` carries the fallback
without any bootstrap at all, so running it as a script fails twice over:
`No module named 'src'`, then `No module named 'experiments'`.

Two things are wrong with the fallback, beyond the noise:

1. It makes two import roots reachable at once. `src.data.dataset` and
   `experiments.src.data.dataset` are different module objects holding different
   class objects and different copies of every module-level constant. A dataset
   built through one root fails an isinstance check in the other, and a test that
   patches SHARPNESS_FLOOR patches only one of the two copies.

2. It converts a real failure into a misleading one. If `src.augmentations`
   raises ImportError because cv2 is missing, the handler fires and reports a
   missing `experiments` package instead -- the genuine cause is discarded.

These tests fix the rule: one root (the experiments directory), no aliased
re-import, and every entry point actually starts.
"""
import ast
import json
import os
import re
import subprocess
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

# Every script meant to be launched directly. Tests are launched by pytest and
# are checked by the source rules below, not by being executed here.
ENTRY_POINTS = [
    "src/models/train_baseline_lora.py",
    "src/models/train_targeted_lora.py",
    "src/models/train_full_method.py",
    "src/data/generate_benchmark.py",
    "src/evaluation/run_baselines.py",
    "src/augmentations/visualize_degradations.py",
    "runners/make_publication_plots.py",
]


def _python_files():
    for base in ("src", "runners", "tests"):
        for dirpath, _dirnames, filenames in os.walk(os.path.join(ROOT, base)):
            if "__pycache__" in dirpath:
                continue
            for name in sorted(filenames):
                if name.endswith(".py"):
                    full = os.path.join(dirpath, name)
                    yield os.path.relpath(full, ROOT).replace("\\", "/"), full


def _read(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


def _bound_imports(body):
    """{bound name: module it came from} for the Import/ImportFrom in a body."""
    bound = {}
    for stmt in body:
        if isinstance(stmt, ast.ImportFrom):
            for alias in stmt.names:
                bound[alias.asname or alias.name] = stmt.module or ""
        elif isinstance(stmt, ast.Import):
            for alias in stmt.names:
                bound[alias.asname or alias.name.split(".")[0]] = alias.name
    return bound


def _uses_relative_imports(src):
    return any(isinstance(n, ast.ImportFrom) and n.level and n.level > 0
               for n in ast.walk(ast.parse(src)))


class TestOneImportRoot(unittest.TestCase):
    """`src.*` is the only spelling; `experiments.src.*` is a second copy."""

    def test_nothing_imports_the_experiments_package(self):
        offenders = []
        for rel, full in _python_files():
            tree = ast.parse(_read(full))
            for node in ast.walk(tree):
                module = None
                if isinstance(node, ast.ImportFrom):
                    module = node.module or ""
                elif isinstance(node, ast.Import):
                    module = node.names[0].name
                if module and (module == "experiments"
                               or module.startswith("experiments.")):
                    offenders.append("%s:%d %s" % (rel, node.lineno, module))
        self.assertEqual(
            offenders, [],
            "these import through a second root, giving duplicate module objects "
            "and duplicate module-level constants:\n  " + "\n  ".join(offenders))

    def test_no_import_is_retried_from_a_different_module_path(self):
        """The fallback shape itself, whatever the alias root happens to be.

        A `try: import X from A / except ImportError: import X from B` hides the
        real error behind a second one and leaves it undecided which module the
        name actually came from. Guards that set a flag instead of rebinding the
        name (`except ImportError: _TORCH_AVAILABLE = False`) are untouched by
        this rule -- they bind a different name.
        """
        offenders = []
        for rel, full in _python_files():
            tree = ast.parse(_read(full))
            for node in ast.walk(tree):
                if not isinstance(node, ast.Try):
                    continue
                body = _bound_imports(node.body)
                for handler in node.handlers:
                    fallback = _bound_imports(handler.body)
                    for name, module in fallback.items():
                        if name in body and body[name] != module:
                            offenders.append(
                                "%s:%d %s from %s, retried from %s"
                                % (rel, node.lineno, name, body[name], module))
        self.assertEqual(
            offenders, [],
            "an import retried from a second path:\n  " + "\n  ".join(offenders))


class TestBootstrapIsUniform(unittest.TestCase):
    """Every entry point reaches the root, in one of two legitimate ways.

    A file using relative imports (`from .schemas import ...`) is a module entry
    point: it is launched with `python -m src.data.generate_benchmark` from the
    project root, and Python supplies the package context. A file using absolute
    `src.*` imports is a path entry point: it is launched by filename from any
    directory, and must put the root on sys.path itself.

    What must not happen is a file mixing the two -- relative imports plus a
    bootstrap reads as a path script and fails the moment someone launches it
    that way.
    """

    def test_path_entry_points_prepare_sys_path(self):
        missing = []
        for rel in ENTRY_POINTS:
            src = _read(os.path.join(ROOT, rel))
            if _uses_relative_imports(src):
                continue
            if "sys.path.insert" not in src:
                missing.append(rel)
        self.assertEqual(
            missing, [],
            "launched by filename but sys.path is never prepared:\n  "
            + "\n  ".join(missing))

    def test_module_entry_points_do_not_fake_a_bootstrap(self):
        """A bootstrap in a relative-import module cannot help and misleads."""
        offenders = []
        for rel in ENTRY_POINTS:
            src = _read(os.path.join(ROOT, rel))
            if _uses_relative_imports(src) and "sys.path.insert" in src:
                offenders.append(rel)
        self.assertEqual(offenders, [], "\n  ".join(offenders))

    def test_no_entry_point_also_adds_the_parent_of_the_project_root(self):
        """Adding the parent is what makes `experiments.src` importable at all."""
        offenders = []
        for rel in ENTRY_POINTS:
            tree = ast.parse(_read(os.path.join(ROOT, rel)))
            for node in ast.walk(tree):
                if not isinstance(node, ast.Call):
                    continue
                if not (isinstance(node.func, ast.Attribute)
                        and node.func.attr == "join"):
                    continue
                parts = [a.value for a in node.args
                         if isinstance(a, ast.Constant) and isinstance(a.value, str)]
                if parts.count("..") >= 3:
                    offenders.append("%s:%d %s" % (rel, node.lineno, parts))
        self.assertEqual(
            offenders, [],
            "walks above the project root, exposing a second import root:\n  "
            + "\n  ".join(offenders))


class TestScriptsTheNotebooksLaunch(unittest.TestCase):
    """The runners a notebook starts as a subprocess are entry points too.

    ENTRY_POINTS above lists the files with a `__main__` guard, which is what
    made them safe to smoke-launch with --help. The heavy runners have no such
    guard: `runners/run_prefiltered_benchmark.py` does its work at module level,
    so importing it starts a ten-hour benchmark. They were therefore covered by
    nothing -- including the one script the overnight run depends on.

    They still get the static rules, and the list is read out of the notebooks
    rather than written here, so a runner that is renamed or added is picked up
    without anyone remembering to update a list.
    """

    SCRIPT = re.compile(r"(?:runners|src)/[A-Za-z0-9_/]+\.py")

    @classmethod
    def _launched(cls):
        found = {}
        nb_dir = os.path.join(ROOT, "notebooks")
        if not os.path.isdir(nb_dir):
            return found
        for name in sorted(os.listdir(nb_dir)):
            if not name.endswith(".ipynb"):
                continue
            with open(os.path.join(nb_dir, name), encoding="utf-8") as f:
                nb = json.load(f)
            for cell in nb.get("cells", []):
                for path in cls.SCRIPT.findall("".join(cell.get("source", []))):
                    found.setdefault(path, name)
        return found

    def test_every_launched_script_exists(self):
        missing = ["%s (launched by %s)" % (p, nb)
                   for p, nb in sorted(self._launched().items())
                   if not os.path.isfile(os.path.join(ROOT, p))]
        self.assertEqual(
            missing, [],
            "a notebook launches a script that is not there:\n  " + "\n  ".join(missing))

    def test_every_launched_script_prepares_sys_path(self):
        launched = self._launched()
        self.assertTrue(launched, "no launched scripts found -- the rule is inert")
        missing = []
        for path in sorted(launched):
            full = os.path.join(ROOT, path)
            if not os.path.isfile(full):
                continue
            src = _read(full)
            if _uses_relative_imports(src):
                continue
            if "sys.path.insert" not in src:
                missing.append(path)
        self.assertEqual(
            missing, [],
            "launched as a subprocess but never prepares sys.path:\n  "
            + "\n  ".join(missing))

    def test_the_smoke_test_never_launches_a_script_without_a_main_guard(self):
        """Guarding the guard: a runner in ENTRY_POINTS would start a real job.

        `--help` is harmless only because argparse exits inside a `__main__`
        block. Put a module-level runner in that list and the suite kicks off a
        ten-hour benchmark instead of testing anything.
        """
        for rel in ENTRY_POINTS:
            src = _read(os.path.join(ROOT, rel))
            self.assertIn(
                '__name__ == "__main__"', src,
                "%s does its work at module level; launching it with --help "
                "would run the job, not test the import" % rel)


class TestEntryPointsActuallyStart(unittest.TestCase):
    """The rules above are static; this one launches every entry point.

    Path scripts are started from an unrelated working directory, because that
    is the case the fallback pretended to cover and the case that was broken.
    """

    def _launch(self, rel):
        src = _read(os.path.join(ROOT, rel))
        if _uses_relative_imports(src):
            module = rel[:-3].replace("/", ".")
            return subprocess.run(
                [sys.executable, "-m", module, "--help"],
                cwd=ROOT, capture_output=True, text=True, timeout=600)
        return subprocess.run(
            [sys.executable, os.path.join(ROOT, rel), "--help"],
            cwd=os.path.dirname(ROOT),
            capture_output=True, text=True, timeout=600)

    def test_every_entry_point_starts(self):
        for rel in ENTRY_POINTS:
            with self.subTest(script=rel):
                result = self._launch(rel)
                self.assertNotIn("ModuleNotFoundError", result.stderr,
                                 "%s: %s" % (rel, result.stderr[-800:]))
                self.assertEqual(result.returncode, 0,
                                 "%s exited %d: %s"
                                 % (rel, result.returncode, result.stderr[-800:]))


if __name__ == "__main__":
    unittest.main()
