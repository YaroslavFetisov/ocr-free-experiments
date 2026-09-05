"""
LoRA Adapter Configuration and Model Setup for Document AI VLMs.
Supports:
1. Standard Language-only LoRA (Baseline 3: q_proj, v_proj, k_proj, o_proj)
2. Targeted Cross-Modal LoRA (Proposed Method / Stage 3: projector merger + attention + MLP)
3. Parameter verification and gradient flow checks for multimodal layers
"""

import math
from typing import List, Optional, Dict, Any, Tuple

try:
    import torch
    import torch.nn as nn
    _TORCH_AVAILABLE = True
except ImportError:
    _TORCH_AVAILABLE = False

try:
    from peft import LoraConfig, get_peft_model, TaskType, PeftModel
    _PEFT_AVAILABLE = True
except ImportError:
    _PEFT_AVAILABLE = False


def get_standard_lora_config(
    r: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.05,
    target_modules: Optional[List[str]] = None
) -> Any:
    """
    Standard Language-only LoRA configuration (Baseline 3).
    Attaches adapters ONLY to LLM attention projections (q_proj, v_proj, k_proj, o_proj).
    Keeps vision encoder and modal projector (visual.merger) frozen.
    """
    if not _PEFT_AVAILABLE:
        raise RuntimeError("PEFT library is required to build LoRA configs.")

    if target_modules is None:
        target_modules = ["q_proj", "v_proj", "k_proj", "o_proj"]

    return LoraConfig(
        r=r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        target_modules=target_modules,
        bias="none",
        task_type="CAUSAL_LM"
    )


def get_targeted_cross_modal_lora_config(
    r: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.05,
    target_modules: Optional[List[str]] = None,
    model_type: str = "qwen2_vl"
) -> Any:
    """
    Targeted Cross-Modal LoRA configuration (Proposed Novelty Method - Stage 3).
    Attaches adapters to both LLM layers (attention + MLP) AND the modal projector (visual.merger).

    Parameters:
    - r: LoRA rank (default: 16)
    - lora_alpha: LoRA scaling factor (default: 32)
    - lora_dropout: Dropout probability for LoRA layers (default: 0.05)
    - target_modules: Explicit list of target modules or None for automatic defaults.
    - model_type: "qwen2_vl" or "llama32_vision"
    """
    if not _PEFT_AVAILABLE:
        raise RuntimeError("PEFT library is required to build LoRA configs.")

    if target_modules is None:
        if model_type.lower() in ["qwen2_vl", "qwen2-vl", "qwen"]:
            target_modules = [
                "q_proj", "k_proj", "v_proj", "o_proj",
                "gate_proj", "up_proj", "down_proj",
                "visual.merger.mlp.0", "visual.merger.mlp.2"
            ]
        elif model_type.lower() in ["llama32_vision", "llama-3.2-vision", "llama"]:
            target_modules = [
                "q_proj", "k_proj", "v_proj", "o_proj",
                "gate_proj", "up_proj", "down_proj",
                "multi_modal_projector.linear_1", "multi_modal_projector.linear_2"
            ]
        else:
            target_modules = [
                "q_proj", "k_proj", "v_proj", "o_proj",
                "gate_proj", "up_proj", "down_proj",
                "visual.merger.mlp.0", "visual.merger.mlp.2"
            ]

    return LoraConfig(
        r=r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        target_modules=target_modules,
        bias="none",
        task_type="CAUSAL_LM"
    )


def get_llama32_cross_modal_lora_config(
    r: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.05
) -> Any:
    """
    Cross-Modal LoRA configuration for Llama-3.2-Vision.

    Not used by any experiment in this work: the Llama-3.2 family has no 3B
    vision variant, and the smallest vision model (11B) does not fit the 12 GB
    VRAM budget. Kept as a documented extension point for the same method on a
    gated cross-attention backbone.
    """
    return get_targeted_cross_modal_lora_config(
        r=r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        model_type="llama32_vision"
    )


def verify_trainable_parameters(
    model: Any,
    target_projector_keyword: str = "visual.merger",
    strict: bool = False
) -> Dict[str, Any]:
    """
    Analyzes model parameters and verifies the Stage 3 parameter isolation rules:
    1. Total parameters and trainable parameters count (~1.2% target).
    2. Explicit verification that projector parameters have requires_grad == True.
    3. Explicit verification that vision encoder backbone has requires_grad == False.

    Returns a summary dictionary with detailed audit metrics.
    """
    total_params = 0
    trainable_params = 0
    projector_params = 0
    projector_trainable_params = 0
    projector_modules_trainable = []
    vision_backbone_unfrozen = []

    # If PEFT model, use PEFT's native uncompressed parameter calculation
    if hasattr(model, "get_nb_trainable_parameters"):
        peft_trainable, peft_total = model.get_nb_trainable_parameters()
        total_params = peft_total
        trainable_params = peft_trainable
    else:
        for name, param in model.named_parameters():
            numel = param.numel()
            # If 4-bit quantized uint8 weights in bitsandbytes, unpack true parameter count (2 weights per byte)
            p_dtype = getattr(param, "dtype", None)
            if _TORCH_AVAILABLE and p_dtype == torch.uint8 and "weight" in name:
                numel = numel * 2
            total_params += numel
            if getattr(param, "requires_grad", False):
                trainable_params += numel

    for name, param in model.named_parameters():
        numel = param.numel()
        # Check projector modules
        if target_projector_keyword and target_projector_keyword in name:
            projector_params += numel
            if getattr(param, "requires_grad", False):
                projector_trainable_params += numel
                projector_modules_trainable.append(name)

        # Check vision backbone (e.g. visual.patch_embed, visual.blocks)
        if "visual" in name and (not target_projector_keyword or target_projector_keyword not in name):
            if getattr(param, "requires_grad", False):
                vision_backbone_unfrozen.append(name)

    trainable_pct = (trainable_params / max(1, total_params)) * 100.0
    projector_active = projector_trainable_params > 0

    # One quantity, one name. Four of these were reported twice -- total_parameters
    # beside total_params, trainable_parameters beside trainable_params,
    # trainable_percentage beside trainable_pct, projector_trainable beside
    # projector_is_active -- and both callers hedged by reading whichever answered
    # first. That is a rename begun and abandoned: with two spellings live, a typo in
    # one is invisible because the other covers it, and a reader of a written
    # training_info.json cannot tell which is authoritative.
    audit_result = {
        "total_params": total_params,
        "trainable_params": trainable_params,
        "trainable_pct": round(trainable_pct, 4),
        "target_projector_keyword": target_projector_keyword,
        "projector_params": projector_params,
        "projector_trainable_params": projector_trainable_params,
        "projector_is_active": projector_active,
        "projector_trainable_modules_count": len(projector_modules_trainable),
        "vision_backbone_frozen": len(vision_backbone_unfrozen) == 0,
        "unfrozen_vision_modules": vision_backbone_unfrozen
    }


    if strict and not projector_active and projector_params > 0:
        raise AssertionError(
            f"Stage 3 requirement violation: No trainable parameters found matching "
            f"projector keyword '{target_projector_keyword}'."
        )

    return audit_result


def verify_gradient_flow(
    model: Any,
    target_projector_keyword: str = "visual.merger"
) -> Dict[str, Any]:
    """
    Checks that gradients actually flow through the model's trainable parameters after backward(),
    specifically validating that the cross-modal projector receives non-zero gradients.
    """
    grad_stats = {
        "total_trainable_tensors": 0,
        "tensors_with_grad": 0,
        "projector_tensors_with_grad": 0,
        "max_grad_norm": 0.0,
        "mean_grad_norm": 0.0,
        "all_gradients_valid": True
    }

    norms = []
    for name, param in model.named_parameters():
        if getattr(param, "requires_grad", False):
            grad_stats["total_trainable_tensors"] += 1
            p_grad = getattr(param, "grad", None)
            if p_grad is not None:
                grad_stats["tensors_with_grad"] += 1
                g_norm = p_grad.detach().norm(2).item() if hasattr(p_grad, "detach") else 0.0
                norms.append(g_norm)
                if target_projector_keyword and target_projector_keyword in name:
                    grad_stats["projector_tensors_with_grad"] += 1
            else:
                grad_stats["all_gradients_valid"] = False

    if norms:
        grad_stats["max_grad_norm"] = round(float(max(norms)), 6)
        grad_stats["mean_grad_norm"] = round(float(sum(norms) / len(norms)), 6)

    return grad_stats


def prepare_model_for_qlora(
    model: Any,
    lora_config: Any,
    use_gradient_checkpointing: bool = True
) -> Any:
    """
    Prepares a quantized VLM for QLoRA training with gradient checkpointing.
    Handles both quantized (4-bit/8-bit NF4) and non-quantized models cleanly.
    """
    if not _PEFT_AVAILABLE:
        raise RuntimeError("PEFT library is required to prepare model for QLoRA.")

    # 1. Enable k-bit preparation for quantized models or gradient checkpointing
    is_quantized = getattr(model, "is_loaded_in_4bit", False) or getattr(model, "is_loaded_in_8bit", False)
    if is_quantized:
        from peft import prepare_model_for_kbit_training
        model = prepare_model_for_kbit_training(
            model,
            use_gradient_checkpointing=use_gradient_checkpointing
        )
    else:
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
        if use_gradient_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable()

    # 2. Attach PEFT adapter
    peft_model = get_peft_model(model, lora_config)

    # 3. Print audit summary if available
    if hasattr(peft_model, "print_trainable_parameters"):
        peft_model.print_trainable_parameters()

    return peft_model

