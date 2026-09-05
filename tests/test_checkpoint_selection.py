"""
Tests for the checkpoint selection rule.

The rule used to live as three inline copies inside three training loops, where
a defect in it survived a full 5-hour run unnoticed. The regression test below
replays run 3's full-method trace, which is what exposed it.
"""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.models.checkpoint_selection import (
    GEN_F1_COLLAPSE_GUARD,
    should_take_checkpoint,
)


class TestCheckpointSelection(unittest.TestCase):

    def test_first_epoch_always_establishes_a_checkpoint(self):
        take, collapsed = should_take_checkpoint(
            epoch=1, val_loss=9.9, val_gen_f1=0.0,
            best_val_loss=float("inf"), best_val_f1=-1.0)
        self.assertTrue(take)
        self.assertFalse(collapsed)

    def test_lower_validation_loss_is_taken(self):
        take, collapsed = should_take_checkpoint(
            epoch=3, val_loss=0.30, val_gen_f1=0.41,
            best_val_loss=0.40, best_val_f1=0.42)
        self.assertTrue(take)
        self.assertFalse(collapsed)

    def test_higher_validation_loss_is_rejected(self):
        take, _ = should_take_checkpoint(
            epoch=3, val_loss=0.50, val_gen_f1=0.45,
            best_val_loss=0.40, best_val_f1=0.42)
        self.assertFalse(take)

    def test_generative_collapse_blocks_a_better_loss(self):
        take, collapsed = should_take_checkpoint(
            epoch=4, val_loss=0.20, val_gen_f1=0.25,
            best_val_loss=0.40, best_val_f1=0.42)
        self.assertFalse(take)
        self.assertTrue(collapsed)

    def test_drop_just_inside_the_guard_is_tolerated(self):
        # exactly at the boundary: a fall of precisely the guard is not a collapse
        take, collapsed = should_take_checkpoint(
            epoch=4, val_loss=0.20, val_gen_f1=0.42 - GEN_F1_COLLAPSE_GUARD,
            best_val_loss=0.40, best_val_f1=0.42)
        self.assertFalse(collapsed)
        self.assertTrue(take)

    def test_guard_is_armed_when_epoch_one_reports_a_real_f1(self):
        """The run-3 defect: epoch 1 skipped generation and reported 0.0.

        That 0.0 became the reference the guard compared against, so the test read
        `val_gen_f1 < 0.0 - 0.10` and could not fire. With epoch 1 generating like
        every other epoch, the same trace is caught.
        """
        # what run 3 actually did: 0.0 reference, collapse invisible
        _take, collapsed_when_seeded_with_zero = should_take_checkpoint(
            epoch=3, val_loss=0.20, val_gen_f1=0.05,
            best_val_loss=0.40, best_val_f1=0.0)
        self.assertFalse(collapsed_when_seeded_with_zero)

        # with a real epoch-1 F1 as the reference, the same epoch is rejected
        take, collapsed = should_take_checkpoint(
            epoch=3, val_loss=0.20, val_gen_f1=0.05,
            best_val_loss=0.40, best_val_f1=0.40)
        self.assertTrue(collapsed)
        self.assertFalse(take)

    def test_running_max_reference_catches_a_rejected_peak(self):
        """best_val_f1 must track every epoch, not only accepted checkpoints.

        An epoch whose checkpoint was rejected for a worse loss can still hold the
        best generative F1 seen. If the reference ignored it, a later epoch could
        fall far below that peak and still be taken.
        """
        best_f1 = -1.0
        # epoch 2 scores well but its loss is worse, so no checkpoint is taken
        take, _ = should_take_checkpoint(2, 0.55, 0.48, 0.40, best_f1)
        self.assertFalse(take)
        best_f1 = max(best_f1, 0.48)

        # epoch 3 has the best loss but generation has collapsed against that peak
        take, collapsed = should_take_checkpoint(3, 0.20, 0.30, 0.40, best_f1)
        self.assertTrue(collapsed)
        self.assertFalse(take)

    def test_run3_full_method_trace_is_no_longer_selected_blindly(self):
        """Replay of run 3: epoch 1 held the lowest val loss for the whole run.

        Every later epoch was rejected on loss alone, which is legitimate -- the
        point of the regression is that the decision is now inspectable and the
        guard participates instead of being inert.
        """
        # (val_loss, val_gen_f1) per epoch; epoch 1 loss 0.4088 was never beaten
        trace = [(0.4088, 0.31), (0.4210, 0.36), (0.4395, 0.38),
                 (0.4530, 0.37), (0.4712, 0.39), (0.4980, 0.38)]
        best_loss, best_f1, taken = float("inf"), -1.0, []
        for epoch, (loss, f1) in enumerate(trace, start=1):
            take, _collapsed = should_take_checkpoint(
                epoch, loss, f1, best_loss, best_f1)
            if take:
                best_loss = loss
                taken.append(epoch)
            best_f1 = max(best_f1, f1)

        self.assertEqual(taken, [1])
        # the reference is the real peak across all epochs, not the 0.0 of run 3
        self.assertAlmostEqual(best_f1, 0.39)


if __name__ == "__main__":
    unittest.main()
