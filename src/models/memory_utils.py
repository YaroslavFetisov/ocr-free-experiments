"""
Shared CUDA memory management helper for training and validation loops.

Root-cause fix for VRAM fragmentation lives in PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
(set once in the training notebook's environment setup), which lets the caching allocator grow
virtual memory segments instead of hoarding disjoint fixed-size blocks when tensor shapes vary
step to step (Qwen2-VL's dynamic image resolution + online degradation augmentation mean every
step's activation tensors are a different shape). This helper is the defensive backstop on top
of that: previously this exact threshold check was copy-pasted into 6 places (3 training scripts
x train loop + validation loop each), so a fix applied to one loop silently never reached the
others -- most recently the validation loop, added after the last VRAM fix round, shipped with
none of this at all.
"""

import torch


def maybe_trim_cuda_cache(
    step_idx: int,
    every_n_steps: int = 10,
    reserved_threshold_gb: float = 6.5
) -> None:
    """
    Releases cached-but-unused CUDA memory back to the driver when the reserved pool
    exceeds reserved_threshold_gb, or unconditionally every every_n_steps steps.
    Call this once per training or validation step, right after freeing per-step tensors.
    """
    if not torch.cuda.is_available():
        return
    if torch.cuda.memory_reserved() > reserved_threshold_gb * (1024 ** 3) or (step_idx + 1) % every_n_steps == 0:
        torch.cuda.empty_cache()
