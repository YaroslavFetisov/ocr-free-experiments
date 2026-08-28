"""
Losses Package for OCR-Free Document AI Framework.
"""

from .geometry_loss import (
    GeometryAwareLoss,
    DocumentBBoxRegressionHead,
    extract_grounding_bbox_tensor,
    compute_loss_warmup_lambda,
    generalized_box_iou,
    giou_loss,
    bbox_l1_loss,
    topological_order_penalty
)

__all__ = [
    "GeometryAwareLoss",
    "DocumentBBoxRegressionHead",
    "extract_grounding_bbox_tensor",
    "compute_loss_warmup_lambda",
    "generalized_box_iou",
    "giou_loss",
    "bbox_l1_loss",
    "topological_order_penalty"
]
