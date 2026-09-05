"""
Checkpoint selection rule, shared by the three trainers.

It lives in its own module because the previous version was three inline copies
inside three training loops, where it could not be tested and a defect in it
stayed invisible for a whole run. Run 3 selected the full method at epoch 1 with
the collapse guard disarmed, and nothing in the artifacts said so.

The rule: take the epoch with the lowest validation NLL, unless generative
Entity F1 on the held-out slice has fallen more than `collapse_guard` below the
best value seen so far. Validation loss is continuous and computed over every
validation sample, so it does not have the sampling noise that made generative
F1 unusable as the primary signal -- resampled from the benchmark's own
per-document F1, a 40-sample slice has a standard error of 0.047, so two epochs
of an equally good model differ by 0.053 on average and a bare F1 rule fires on
noise 37% of the time. The guard exists only to reject the case where the loss
keeps improving while the model stops producing usable JSON.
"""
from typing import Tuple

# How far generative Entity F1 may fall below the best epoch before a lower
# validation loss stops being reason enough to take the checkpoint.
GEN_F1_COLLAPSE_GUARD = 0.10


def should_take_checkpoint(
    epoch: int,
    val_loss: float,
    val_gen_f1: float,
    best_val_loss: float,
    best_val_f1: float,
    collapse_guard: float = GEN_F1_COLLAPSE_GUARD,
) -> Tuple[bool, bool]:
    """
    Decide whether this epoch's weights replace the stored checkpoint.

    `best_val_f1` must be the running maximum over every epoch evaluated so far,
    including epochs whose checkpoints were rejected. Tying it to accepted
    checkpoints is what disarmed the guard in run 3: epoch 1 skipped generative
    validation and reported 0.0, that 0.0 became the reference, and the test read
    `val_gen_f1 < -0.10`, which cannot be true.

    Returns (take_checkpoint, generation_collapsed).
    """
    if epoch <= 1:
        # Nothing to compare against yet; the first epoch always establishes the
        # baseline so that a run always leaves a usable checkpoint behind.
        return True, False

    collapsed = val_gen_f1 < best_val_f1 - collapse_guard
    return (val_loss < best_val_loss) and not collapsed, collapsed
