"""
Guards on the signals that drive checkpoint selection.

Two defects found while auditing run 3 live here as regression tests. Both were
invisible from the outside: the run completed, wrote checkpoints, and produced a
plausible-looking report while selecting on the wrong thing.
"""
import os
import re
import sys
import random
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.augmentations.degradations import DegradationLevel

TRAINERS = [
    "src/models/train_baseline_lora.py",
    "src/models/train_targeted_lora.py",
    "src/models/train_full_method.py",
]

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _source(rel):
    with open(os.path.join(ROOT, rel), encoding="utf-8") as f:
        return f.read()


def _level_for(idx, seed=42, epoch=0):
    """The level MultimodalDocumentDataset picks for one item, reproduced."""
    item_seed = (int(seed) * 1000003 + int(epoch) * 10007 + int(idx)) & 0x7FFFFFFF
    levels = [DegradationLevel.L0, DegradationLevel.L1,
              DegradationLevel.L2, DegradationLevel.L3]
    return random.Random(item_seed).choice(levels)


class TestValidationLossIsDegradationAware(unittest.TestCase):
    """val_loss is the primary selection signal, so it must see degradations.

    It was built with degradation_level=None, measuring clean scans only, while
    training sampled L0-L3 and the reported metric averages L0-L5. Selecting on
    clean-document loss in a robustness study optimises for the wrong thing.
    """

    def test_every_trainer_degrades_its_validation_set(self):
        for rel in TRAINERS:
            src = _source(rel)
            m = re.search(r"val_dataset = MultimodalDocumentDataset\(([^)]*)\)", src)
            self.assertIsNotNone(m, "%s: no val_dataset construction found" % rel)
            args = m.group(1)
            self.assertIn('degradation_level="random"', args,
                          "%s: validation set is not degradation-aware" % rel)

    def test_validation_levels_are_stable_while_epoch_stays_zero(self):
        a = [_level_for(i) for i in range(91)]
        b = [_level_for(i) for i in range(91)]
        self.assertEqual(a, b)

    def test_bumping_the_epoch_would_reshuffle_validation(self):
        """Why set_epoch must never be called on the validation dataset.

        The level depends on the epoch, so bumping it would hand every epoch a
        different validation set and make the losses incomparable -- exactly the
        noise the switch away from generative F1 was meant to remove.
        """
        self.assertNotEqual([_level_for(i) for i in range(91)],
                            [_level_for(i, epoch=3) for i in range(91)])

    def test_no_trainer_calls_set_epoch_on_the_validation_dataset(self):
        for rel in TRAINERS:
            src = _source(rel)
            self.assertNotIn("val_dataset.set_epoch", src, rel)
            self.assertNotIn('hasattr(val_dataset, "set_epoch")', src, rel)


class TestGenerativeValidationMatchesTheServedPipeline(unittest.TestCase):
    """The generative slice must see what training and the benchmark see.

    It applied the degradation but not the reading prefilter, so the guard on
    checkpoint selection was scored on images no other stage of the pipeline
    uses. On validation that prefilter is worth +0.088 mean Entity F1 across the
    four levels this slice cycles through, and unevenly by level, so it biased
    the signal rather than merely lowering it.
    """

    def test_every_trainer_prefilters_the_generative_slice(self):
        for rel in TRAINERS:
            src = _source(rel)
            self.assertIn("apply_reading_prefilter(g_img)", src,
                          "%s: generative validation does not prefilter" % rel)

    def test_prefilter_is_applied_after_degradation(self):
        for rel in TRAINERS:
            src = _source(rel)
            deg = src.index("apply_degradation(g_img")
            pre = src.index("apply_reading_prefilter(g_img)")
            self.assertLess(deg, pre,
                            "%s: prefilter must come after the degradation, as it "
                            "does in the dataset and the benchmark" % rel)


if __name__ == "__main__":
    unittest.main()
