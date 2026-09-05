"""
Optimisation schedule arithmetic, shared by the three trainers.

These four numbers decide how long training runs, how the learning rate moves,
and how many gradients reach the optimiser. They were three inline copies of the
same expressions, so nothing checked that the scheduler's step budget matches the
number of steps the loop actually takes -- and a mismatch there is silent: the
cosine schedule either finishes early and trains the tail at a learning rate of
zero, or never reaches its end and stops mid-curve.

Gradient accumulation is the subtle one. The loop steps on
`(batch_idx + 1) % gradient_accumulation_steps == 0`, so batches left over at the
end of an epoch accumulate gradients that are never applied: the next epoch opens
with optimizer.zero_grad() and discards them. That is deliberate -- it keeps every
optimiser step built from exactly the same number of samples -- and it is why the
budget uses floor division rather than ceiling.
"""
from typing import Any


def optimizer_steps_per_epoch(num_batches: int, gradient_accumulation_steps: int) -> int:
    """How many optimiser steps one epoch produces.

    Floor division, because a partial accumulation group at the end of an epoch is
    dropped rather than applied. With 535 batches and 4 accumulation steps that is
    133 steps and 3 discarded batches per epoch.
    """
    if gradient_accumulation_steps < 1:
        raise ValueError("gradient_accumulation_steps must be at least 1, got %r"
                         % (gradient_accumulation_steps,))
    if num_batches < 0:
        raise ValueError("num_batches must not be negative, got %r" % (num_batches,))
    return num_batches // gradient_accumulation_steps


def total_optimizer_steps(num_batches: int, gradient_accumulation_steps: int,
                          epochs: int) -> int:
    """The scheduler's step budget. Must equal the steps the loop actually takes."""
    if epochs < 0:
        raise ValueError("epochs must not be negative, got %r" % (epochs,))
    return optimizer_steps_per_epoch(num_batches, gradient_accumulation_steps) * epochs


def warmup_steps(total_steps: int, warmup_ratio: float = 0.05) -> int:
    """Linear warmup length, 5% of the budget, truncated toward zero."""
    if not 0.0 <= warmup_ratio <= 1.0:
        raise ValueError("warmup_ratio must lie in [0, 1], got %r" % (warmup_ratio,))
    return int(total_steps * warmup_ratio)


def bbox_head_learning_rate(base_lr: float, factor: float = 0.25,
                            cap: float = 5e-5) -> float:
    """Learning rate for the auxiliary box-regression head.

    The head is trained from scratch while the LoRA adapters start from a
    pretrained model, so it runs slower than the adapters and is capped outright.
    At the project's base rate of 1e-4 the factor binds and gives 2.5e-5.
    """
    if base_lr < 0:
        raise ValueError("base_lr must not be negative, got %r" % (base_lr,))
    return min(base_lr * factor, cap)


def should_step(batch_idx: int, gradient_accumulation_steps: int) -> bool:
    """Whether the optimiser steps after this batch, given its zero-based index.

    The loop's own condition, named so a test can hold it to the step budget above
    instead of restating the expression and agreeing with itself.
    """
    if gradient_accumulation_steps < 1:
        raise ValueError("gradient_accumulation_steps must be at least 1, got %r"
                         % (gradient_accumulation_steps,))
    return (batch_idx + 1) % gradient_accumulation_steps == 0


def describe(num_batches: int, gradient_accumulation_steps: int, epochs: int,
             base_lr: float) -> "dict[str, Any]":
    """The whole schedule as one dict, for logging and for training_info.json."""
    total = total_optimizer_steps(num_batches, gradient_accumulation_steps, epochs)
    return {
        "num_batches_per_epoch": num_batches,
        "gradient_accumulation_steps": gradient_accumulation_steps,
        "optimizer_steps_per_epoch": optimizer_steps_per_epoch(
            num_batches, gradient_accumulation_steps),
        "total_optimizer_steps": total,
        "warmup_steps": warmup_steps(total),
        "discarded_batches_per_epoch": num_batches % gradient_accumulation_steps,
        "base_lr": base_lr,
        "bbox_head_lr": bbox_head_learning_rate(base_lr),
    }
