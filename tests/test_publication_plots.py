"""
The publication figures must describe the run they were built from, not a
hardcoded number left over from an earlier one.

Both robustness_curves_f1.png and rdi_l3_bootstrap_ci.png printed a caption
claiming "p = 0.083 for H1" no matter which STATS file was passed in. That was
run 3's pilot number for the old Entity-F1 drop test. Run 4's declared test
(one-sided Wilcoxon on ANLS, per HYPOTHESES.md) gives p = 0.00025, and the
figures kept citing 0.083 regardless, because the caption was a literal string
with no path back to the JSON it claimed to summarise. A figure sent to the
supervisor would have contradicted its own underlying data (panel C already
showed the method ahead at every level).
"""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from runners.make_publication_plots import format_h1_caption, format_sample_caption

H1_KEY = "H1: FullMethod vs StandardLoRA [ANLS]"


def _stats(p_value):
    return {H1_KEY: {"p_value": p_value, "improvement": 0.02, "effective_n": 148}}


class TestH1CaptionReadsTheStatsFile(unittest.TestCase):

    def test_the_p_value_in_the_caption_is_read_from_stats(self):
        """Two different stats dicts must produce two different captions.

        A hardcoded caption produces the same text regardless of input; this is
        the shape of the bug, not just its symptom, so the test is written
        against exactly that shape rather than against one fixed number.
        """
        low = format_h1_caption(_stats(0.00025))
        high = format_h1_caption(_stats(0.42))
        self.assertNotEqual(low, high,
            "the caption does not change when the p-value does; it is reading "
            "a literal, not the stats file")

    def test_a_significant_result_is_not_reported_as_small_or_insignificant(self):
        caption = format_h1_caption(_stats(0.00025))
        self.assertIn("0.00025", caption)
        for phrase in ("розрив малий", "не значущ", "не роздільна"):
            self.assertNotIn(phrase, caption,
                "p = 0.00025 is significant at any conventional threshold; "
                "the caption must not call it small or insignificant")

    def test_an_insignificant_result_is_not_reported_as_confirmed(self):
        caption = format_h1_caption(_stats(0.42))
        self.assertIn("0.42", caption)
        self.assertNotIn("значущий ефект", caption)

    def test_old_run3_pilot_number_is_gone_from_the_captions(self):
        """The literal that caused the bug must not simply move to a new spot.

        The docstring may still mention 0.083 as history; no *_caption string
        built inside the two figure functions may contain it as a literal.
        """
        import ast
        path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                            "runners", "make_publication_plots.py")
        with open(path, encoding="utf-8") as handle:
            tree = ast.parse(handle.read(), filename=path)
        offenders = []
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name in (
                    "fig_degradation_curves", "fig_rdi_ci"):
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Constant) and isinstance(sub.value, str) \
                            and "0.083" in sub.value:
                        offenders.append("%s:%d" % (node.name, sub.lineno))
        self.assertEqual([], offenders,
            "a hardcoded 0.083 is still built into a figure caption: %s" % offenders)


class TestSampleCaptionReadsTheReport(unittest.TestCase):
    """The curves figure said "900 samples" on a 2082-image report."""

    @staticmethod
    def _bench(per_level):
        levels = {"L%d" % i: {"count": per_level} for i in range(6)}
        return {"6_Ours_FullMethod": {"metrics_by_degradation_level": levels}}

    def test_counts_come_from_the_report(self):
        caption = format_sample_caption(self._bench(347))
        self.assertIn("2082", caption)
        self.assertIn("347", caption)
        self.assertNotIn("900", caption)

    def test_a_smaller_run_gets_its_own_counts(self):
        caption = format_sample_caption(self._bench(150))
        self.assertIn("900", caption)
        self.assertIn("150", caption)

    def test_unequal_levels_are_an_error(self):
        bench = self._bench(150)
        bench["6_Ours_FullMethod"]["metrics_by_degradation_level"]["L3"]["count"] = 149
        with self.assertRaises(ValueError):
            format_sample_caption(bench)


if __name__ == "__main__":
    unittest.main()
