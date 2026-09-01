"""
Shared CUDA memory management helper for training and validation loops.

Qwen2-VL's dynamic image resolution means every step's activation tensors are a different
shape (measured: 1496-2944 visual tokens across real SROIE scans), which fragments PyTorch's
caching allocator badly -- measured on this RTX 4070 Ti over 40 real training steps, reserved
memory grew 6.2GB -> 28.3GB while actually-allocated memory stayed flat at ~2.3GB. On a 12GB
card the excess spills into Windows shared memory (system RAM), which is what made training
feel hung.

The fix is the allocator config set in the training notebook:
    PYTORCH_CUDA_ALLOC_CONF=roundup_power2_divisions:8,garbage_collection_threshold:0.8
which buckets allocation sizes so blocks become reusable and reclaims above 80% of VRAM.
Measured under identical conditions: peak reserved 28.3GB -> 9.3GB, and it plateaus instead
of growing. (expandable_segments:True would also address this but is NOT supported on the
official Windows PyTorch build -- it is silently ignored with a UserWarning on 2.5.1+cu121.)

This helper is therefore only an EMERGENCY backstop, deliberately tuned NOT to fire during
healthy training: calling empty_cache() often would release the very cached blocks the
allocator config depends on for reuse, undoing the fix. It exists in one place because this
check was previously copy-pasted into 6 sites (3 training scripts x train loop + validation
loop each), so a fix applied to one loop silently never reached the others -- most recently
the validation loop, added after the last VRAM fix round, shipped with none of it at all.
"""

import torch


def maybe_trim_cuda_cache(
    step_idx: int,
    every_n_steps: int = 200,
    reserved_threshold_gb: float = 10.5
) -> None:
    """
    Emergency release of cached-but-unused CUDA memory when the reserved pool exceeds
    reserved_threshold_gb (default 10.5GB, just under this 12GB card's physical limit),
    or as rare periodic hygiene every every_n_steps steps.

    Defaults are deliberately high: with roundup_power2_divisions + garbage_collection_threshold
    configured, healthy training plateaus around 9.3GB reserved and should never trip this.
    Frequent trimming would fight the allocator's block reuse rather than help it.
    """
    if not torch.cuda.is_available():
        return
    if torch.cuda.memory_reserved() > reserved_threshold_gb * (1024 ** 3) or (step_idx + 1) % every_n_steps == 0:
        torch.cuda.empty_cache()
