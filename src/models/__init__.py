"""
Models, Adapters, and Screening Package for OCR-Free Document AI.
"""

from .adapters import (
    get_standard_lora_config,
    get_targeted_cross_modal_lora_config,
    get_llama32_cross_modal_lora_config,
    prepare_model_for_qlora,
    verify_trainable_parameters,
    verify_gradient_flow
)
from .train_baseline_lora import train_baseline_lora
from .train_targeted_lora import train_targeted_cross_modal_lora
from .train_full_method import train_full_method_with_geometry_loss
from .model_screening import run_model_screening

__all__ = [
    "get_standard_lora_config",
    "get_targeted_cross_modal_lora_config",
    "get_llama32_cross_modal_lora_config",
    "prepare_model_for_qlora",
    "verify_trainable_parameters",
    "verify_gradient_flow",
    "train_baseline_lora",
    "train_targeted_cross_modal_lora",
    "train_full_method_with_geometry_loss",
    "run_model_screening"
]
