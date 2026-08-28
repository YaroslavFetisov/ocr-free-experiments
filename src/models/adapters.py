"""
LoRA Adapter Configuration and Model Setup for Document AI VLMs.
Supports:
1. Standard Language-only LoRA (Baseline 3: q_proj, v_proj, k_proj, o_proj)
2. Targeted Cross-Modal LoRA (Proposed Method / Stage 3: projector merger + attention + MLP)
"""

from typing import List, Optional, Dict, Any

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
    target_modules: Optional[List[str]] = None
) -> Any:
    """
    Targeted Cross-Modal LoRA configuration (Proposed Novelty Method).
    Attaches adapters to both LLM layers (attention + MLP) AND the modal projector (visual.merger).
    """
    if not _PEFT_AVAILABLE:
        raise RuntimeError("PEFT library is required to build LoRA configs.")

    if target_modules is None:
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


def prepare_model_for_qlora(
    model: Any,
    lora_config: Any
) -> Any:
    """
    Prepares a quantized VLM for QLoRA training.
    """
    if not _PEFT_AVAILABLE:
        raise RuntimeError("PEFT library is required to prepare model for QLoRA.")

    # Enable gradient checkpointing and prepare model for k-bit training
    try:
        from peft import prepare_model_for_kbit_training
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    except Exception:
        pass

    peft_model = get_peft_model(model, lora_config)
    peft_model.print_trainable_parameters()
    return peft_model
