"""
A notebook's stored output must correspond to the source above it.

A committed .ipynb is two records at once: the code, and a claim about what that
code produced. They drift apart silently -- editing a cell leaves the previous
run's output sitting underneath it, and the notebook then asserts something that
did not happen.

Notebook 01 did exactly this. Its training cell was redirected to
`results/checkpoints/nb01_baseline_exploration` so that re-running it could not
overwrite the checkpoint notebook 02 benchmarks, but the stored output still
read `[SUCCESS] Standard LoRA baseline weights saved to:
results/checkpoints/qwen2_vl_standard_lora` -- naming the very directory the
change existed to protect, at a learning rate the code no longer uses.

An output that no longer matches its source is not a record, and clearing it is
not a loss: git holds the original, and the notebook's own banner explains the
history.
"""
import json
import os
import re
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NOTEBOOKS = os.path.join(ROOT, "notebooks")

CHECKPOINT_DIR = re.compile(r"results/checkpoints/[A-Za-z0-9_]+")

# Spellings this project has retired. An output still showing one is a record of
# a run that today's code cannot reproduce.
RETIRED = ["experiments.src", "simulation_mode"]


def _notebooks():
    if not os.path.isdir(NOTEBOOKS):
        return
    for name in sorted(os.listdir(NOTEBOOKS)):
        if name.endswith(".ipynb"):
            with open(os.path.join(NOTEBOOKS, name), encoding="utf-8") as f:
                yield name, json.load(f)


def _normalise(text):
    return text.replace("\\\\", "/").replace("\\", "/")


def _cell_text(cell):
    source = "".join(cell.get("source", []))
    output = ""
    for item in cell.get("outputs", []):
        output += "".join(item.get("text", []))
        for mime, payload in (item.get("data") or {}).items():
            if mime == "text/plain":
                output += "".join(payload)
    return _normalise(source), _normalise(output)


class TestStoredOutputsMatchTheirSource(unittest.TestCase):

    def test_no_output_claims_a_checkpoint_its_cell_does_not_write(self):
        offenders = []
        for name, nb in _notebooks():
            for index, cell in enumerate(nb.get("cells", [])):
                if cell.get("cell_type") != "code":
                    continue
                source, output = _cell_text(cell)
                stale = set(CHECKPOINT_DIR.findall(output)) - set(CHECKPOINT_DIR.findall(source))
                for directory in sorted(stale):
                    offenders.append("%s cell %d: output claims %s, source writes %s"
                                     % (name, index, directory,
                                        sorted(set(CHECKPOINT_DIR.findall(source))) or "nothing"))
        self.assertEqual(
            offenders, [],
            "a stored output records a run the cell above it cannot produce:\n  "
            + "\n  ".join(offenders))

    def test_no_output_echoes_a_setting_the_source_has_changed(self):
        """The stale echo of a config constant reads as the current value.

        Notebook 02's cell prints `Runner helper ready. RUN_TAG = 'run3'` while
        its source sets RUN_TAG = "run4". RUN_TAG names the benchmark's resume
        directory, and the runner treats an existing one as work already done --
        so the difference between the two spellings is the difference between a
        real overnight run and one that recomputes nothing and re-emits the
        previous run's numbers. Reading the output instead of the source is the
        obvious mistake, and this one is printed for exactly that purpose.
        """
        assignment = re.compile(r"^\s*([A-Z][A-Z0-9_]{2,})\s*=\s*[\"']([^\"']*)[\"']",
                                re.MULTILINE)
        offenders = []
        for name, nb in _notebooks():
            for index, cell in enumerate(nb.get("cells", [])):
                if cell.get("cell_type") != "code":
                    continue
                source, output = _cell_text(cell)
                for const, value in assignment.findall(source):
                    echoed = re.findall(r"\b%s\s*=\s*[\"']([^\"']*)[\"']" % const, output)
                    for shown in echoed:
                        if shown != value:
                            offenders.append(
                                "%s cell %d: source sets %s=%r, output shows %r"
                                % (name, index, const, value, shown))
        self.assertEqual(
            offenders, [],
            "a stored output shows a setting the source has since changed:\n  "
            + "\n  ".join(offenders))

    def test_no_output_shows_a_retired_spelling(self):
        offenders = []
        for name, nb in _notebooks():
            for index, cell in enumerate(nb.get("cells", [])):
                if cell.get("cell_type") != "code":
                    continue
                _source, output = _cell_text(cell)
                for retired in RETIRED:
                    if retired in output:
                        offenders.append("%s cell %d: %s" % (name, index, retired))
        self.assertEqual(
            offenders, [],
            "a stored output was produced by code that no longer exists:\n  "
            + "\n  ".join(offenders))


class TestNotebooksCannotDestroyCheckpoints(unittest.TestCase):
    """Checkpoints are outside git: Run All must not train over them."""

    TRAIN_CALL = re.compile(
        r"\b(train_baseline_lora|train_targeted_cross_modal_lora|"
        r"train_full_method_with_geometry_loss)\(")

    def test_every_training_call_goes_through_load_or_train(self):
        offenders = []
        seen = 0
        for name, nb in _notebooks():
            for index, cell in enumerate(nb.get("cells", [])):
                if cell.get("cell_type") != "code":
                    continue
                source = "".join(cell.get("source", []))
                if self.TRAIN_CALL.search(source):
                    seen += 1
                    if "load_or_train(" not in source:
                        offenders.append("%s cell %d" % (name, index))
        self.assertGreater(seen, 0, "no training cells found -- the rule is inert")
        self.assertEqual(offenders, [], "\n  ".join(offenders))

    def test_no_training_cell_can_fall_back_to_a_dry_run(self):
        offenders = []
        for name, nb in _notebooks():
            for index, cell in enumerate(nb.get("cells", [])):
                if cell.get("cell_type") == "code" and "dry_run" in "".join(cell.get("source", [])):
                    offenders.append("%s cell %d" % (name, index))
        self.assertEqual(offenders, [], "\n  ".join(offenders))


class TestNotebooksAreEnglishOnly(unittest.TestCase):
    """Chat and the .md documents are Ukrainian; nothing inside a notebook is."""

    CYRILLIC = re.compile(r"[Ѐ-ӿ]")

    def test_no_cell_contains_cyrillic(self):
        offenders = []
        for name, nb in _notebooks():
            for index, cell in enumerate(nb.get("cells", [])):
                source = "".join(cell.get("source", []))
                if self.CYRILLIC.search(source):
                    offenders.append("%s cell %d" % (name, index))
        self.assertEqual(offenders, [], "\n  ".join(offenders))


if __name__ == "__main__":
    unittest.main()
