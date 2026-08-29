"""
Evaluation Module for OCR-Free Document AI.
Contains:
- Metrics: Entity F1, Tree Edit Distance (TED), ANLS, Robustness Degradation Index (RDI)
- DocumentEvaluator: Comprehensive evaluator across L0-L5 benchmark
- Baseline models: Cascade, Donut, Qwen2-VL
"""

from .metrics import (
    calculate_entity_f1,
    calculate_anls,
    calculate_ted,
    calculate_rdi,
    compute_document_sample_metrics,
    extract_json_from_response,
    normalize_text_value
)
from .evaluator import DocumentEvaluator
from .baselines import (
    BaseDocumentExtractor,
    CascadeOCRExtractor,
    CascadePaddleOCRExtractor,
    DonutDocumentExtractor,
    Qwen2VLStandardLoRAExtractor
)

__all__ = [
    "calculate_entity_f1",
    "calculate_anls",
    "calculate_ted",
    "calculate_rdi",
    "compute_document_sample_metrics",
    "extract_json_from_response",
    "normalize_text_value",
    "DocumentEvaluator",
    "BaseDocumentExtractor",
    "CascadeOCRExtractor",
    "CascadePaddleOCRExtractor",
    "DonutDocumentExtractor",
    "Qwen2VLStandardLoRAExtractor",
]

