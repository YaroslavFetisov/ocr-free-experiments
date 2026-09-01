"""
Shared CUDA memory management helper for training and validation loops.

Qwen2-VL's dynamic image resolution plus online degradation augmentation mean every step's
activation tensors are a different shape, which fragments PyTorch's caching allocator (peak
reserved memory observed at 2x+ the physical 12GB card). PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
would address this at the root but is NOT supported on the official Windows PyTorch build (silently
ignored with a UserWarning as of torch 2.5.1+cu121) -- max_split_size_mb:128 is the config that
actually takes effect here. This helper is the periodic/threshold defensive backstop on top of
that: previously this exact check was copy-pasted into 6 places (3 training scripts x train loop
+ validation loop each), so a fix applied to one loop silently never reached the others -- most
recently the validation loop, added after the last VRAM fix round, shipped with none of this at all.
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
