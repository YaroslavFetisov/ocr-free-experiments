"""
The hypotheses must be stated in one place, and the code must test what is stated.

They were stated in five, and no two agreed. README.md and
METHOD_DEFINITION_AUDIT.md claimed an RDI_L3 improvement of 10-15 and >=15
percentage points; ROADMAP.md and AGENTS.md claimed a reduction in the L0->L3
Entity F1 drop with no effect size at all; and the code tested the drop with a
one-sided Wilcoxon that no document mentioned, which halves every p-value it
reports. Under the README formulation the experiment could not confirm H1 even
at p < 0.001, because nothing anywhere checked an effect size.

H2 was worse: README.md tied it to TED on FUNSD, the audit tied it to TED in
Ablation B against Baseline 3, and the code contained no H2 test, no TED test
and no FUNSD benchmark. The comparison that isolates the geometry loss --
GeoLoss against StandardLoRA at identical LoRA placement -- was absent from the
list of comparisons entirely.

HYPOTHESES.md is now the only place the criteria live. These tests pin the
declaration to the code that runs it, and stop the numbers from being restated
elsewhere where they can drift.
"""
import os
import re
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# The working documents live in notes/, which is git-ignored.
DOCS = os.path.join(ROOT, "notes")
if not os.path.isdir(DOCS):  # a public clone has no working documents; nothing to check
    raise unittest.SkipTest("notes/ is local-only (.gitignore)")
CANON = os.path.join(DOCS, "HYPOTHESES.md")

# Files that discuss the hypotheses but must not restate their numeric criteria.
OTHER_DOCS = ["README.md", "ROADMAP.md", "AGENTS.md", "METHOD_CRITERIA.md",
              "DECISIONS.md", "TRAINING_CONTRACT.md"]

FIELDS = ["primary_metric", "primary_levels", "test", "sidedness", "alpha",
          "parameter_budget_pct", "effect_size_floor"]


def _read(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


def _declaration():
    """The machine-readable block inside HYPOTHESES.md, as a dict of strings."""
    text = _read(CANON)
    match = re.search(r"```yaml\s*\n(.*?)```", text, re.DOTALL)
    if not match:
        raise AssertionError("HYPOTHESES.md has no ```yaml declaration block")
    fields = {}
    for line in match.group(1).splitlines():
        line = line.split("#")[0].strip()
        if not line or ":" not in line:
            continue
        key, _sep, value = line.partition(":")
        fields[key.strip()] = value.strip().strip('"').strip("'")
    return fields


class TestOneCanonicalStatement(unittest.TestCase):

    def test_the_canonical_file_exists(self):
        self.assertTrue(os.path.isfile(CANON),
                        "HYPOTHESES.md is the single source for H0, H1 and H2")

    def test_it_declares_every_field_a_reader_needs(self):
        fields = _declaration()
        missing = [f for f in FIELDS if f not in fields]
        self.assertEqual(
            missing, [],
            "a hypothesis without these is not falsifiable: " + ", ".join(missing))

    def test_no_other_document_restates_a_numeric_criterion(self):
        """Five documents each carrying their own numbers is how they diverged.

        A criterion counts as restated when a number appears within a few lines
        of a hypothesis marker -- in README.md the marker and the threshold sat
        on consecutive lines, which a same-line rule walked straight past.
        """
        marker = re.compile(r"\bH[012]\b|\$H_[012]\$|гіпотез", re.IGNORECASE)
        criterion = re.compile(
            r"(p\s*[<≤]\s*0\.\d+"                      # significance threshold
            r"|\d+\s*[-–]\s*\d+\s*(?:в\.?\s*)?п\.?\s*п\.?"   # "10-15 п.п."
            r"|\d+\s*[-–]?\s*\d*\s*відсоткови\w*\s+пункт\w*)")  # spelled out
        offenders = []
        for name in OTHER_DOCS:
            path = os.path.join(DOCS, name)
            if not os.path.isfile(path):
                continue
            lines = _read(path).splitlines()
            for lineno, line in enumerate(lines, 1):
                found = criterion.search(line)
                if not found:
                    continue
                window = lines[max(0, lineno - 4):lineno + 1]
                if any(marker.search(w) for w in window):
                    offenders.append("%s:%d %s" % (name, lineno, found.group(0).strip()))
        self.assertEqual(
            offenders, [],
            "the criteria belong in HYPOTHESES.md only; these restate them and "
            "will drift:\n  " + "\n  ".join(offenders))


class TestTheCodeTestsWhatIsDeclared(unittest.TestCase):

    def setUp(self):
        self.fields = _declaration()
        self.stats = _read(os.path.join(ROOT, "src", "evaluation",
                                        "statistical_testing.py"))

    def test_sidedness_matches_the_wilcoxon_call(self):
        declared = self.fields["sidedness"]
        one_sided = 'alternative="greater"' in self.stats or \
                    "alternative='greater'" in self.stats
        if declared == "one-sided":
            self.assertTrue(one_sided,
                            "declared one-sided but the code does not pass "
                            'alternative="greater"')
        else:
            self.assertFalse(one_sided,
                             "declared %s but the code runs a one-sided test, "
                             "which halves every p-value" % declared)

    def test_the_primary_degraded_level_matches_the_code_default(self):
        match = re.search(r'level_degraded:\s*str\s*=\s*"([^"]+)"', self.stats)
        self.assertIsNotNone(match, "cannot find level_degraded in the test code")
        self.assertIn(match.group(1), self.fields["primary_levels"],
                      "the code tests %s, the declaration names %s"
                      % (match.group(1), self.fields["primary_levels"]))

    def test_the_code_can_test_the_declared_endpoint(self):
        """A declaration the code cannot run is a wish, not a pre-specification.

        compute_paired_wilcoxon_test reads entity_f1 unconditionally and compares
        drops. The declaration names ANLS and absolute quality on the degraded
        levels, so there must be a function that takes the metric and the levels
        and compares the values themselves.
        """
        import inspect

        sys.path.insert(0, ROOT)
        from src.evaluation import statistical_testing as st

        self.assertTrue(
            hasattr(st, "compute_paired_quality_test"),
            "no function tests absolute quality; only the drop test exists, so "
            "HYPOTHESES.md declares an analysis nothing can run")
        params = inspect.signature(st.compute_paired_quality_test).parameters
        for needed in ("metric", "levels"):
            self.assertIn(needed, params,
                          "compute_paired_quality_test must take %r" % needed)

    def test_the_comparison_that_isolates_the_geometry_loss_exists(self):
        """H2 is about the loss, so something must vary only the loss.

        FullMethod vs GeoLoss varies the LoRA placement; FullMethod vs
        CrossModalLoRA varies the loss but on top of cross-modal adaptation.
        Isolating the loss alone means GeoLoss against StandardLoRA, which was
        missing from the runner.
        """
        runner = _read(os.path.join(ROOT, "runners", "compare_all_models.py"))
        pairs = re.findall(r'\(\s*"[^"]*",\s*"([^"]+)",\s*"([^"]+)"\s*\)', runner)
        self.assertIn(
            ("3_Qwen2VL_StandardLoRA", "5_Qwen2VL_GeoLoss"), pairs,
            "no comparison varies only the geometry-aware loss; H2 has no test. "
            "Found: %s" % pairs)

    def test_no_document_presents_rdi_as_a_criterion(self):
        """RDI must not be offered as proof anywhere.

        HYPOTHESES.md excludes RDI from the criteria: the evaluator reports
        rdi_denominator_valid = false on this data, because L1 reads better
        than L0 and the denominator F1(L0) is depressed by vision dropout.
        Reporting RDI descriptively is fine and the roadmap does it. Naming it
        as the metric that proves the hypotheses is not, and the top of
        ROADMAP.md was still promising exactly that while its own Stage 5
        section said the denominator is invalid.
        """
        proof = re.compile(
            r"доведенн|довести|критері[йїєю]|підтвердженн|підтвердити|"
            r"proves|criterion|criteria", re.IGNORECASE)
        # A line may name RDI and "criterion" together in order to deny the link.
        denial = re.compile(
            r"не входить|не є критері|не інтерпретов|не презентувати|"
            r"НЕ можна|спирал|переформульован|не визначен|"
            r"not a criterion|do not present", re.IGNORECASE)
        offenders = []
        for name in OTHER_DOCS:
            lines = _read(os.path.join(DOCS, name)).splitlines()
            for index, line in enumerate(lines):
                if "RDI" not in line or not proof.search(line):
                    continue
                # A disclaimer may sit in the neighbouring lines of the same
                # paragraph, so judge the sentence, not the physical line.
                window = " ".join(lines[max(0, index - 2):index + 3])
                if denial.search(window):
                    continue
                offenders.append("%s:%d: %s" % (name, index + 1, line.strip()[:120]))
        self.assertEqual(
            [], offenders,
            "RDI is named as proof of the hypotheses, but HYPOTHESES.md "
            "excludes it and the evaluator flags the denominator invalid:\n%s"
            % "\n".join(offenders))


if __name__ == "__main__":
    unittest.main()
