"""
Losses Package for OCR-Free Document AI Framework.
"""

from .geometry_loss import (
    GeometryAwareLoss,
    compute_loss_warmup_lambda,
    generalized_box_iou,
    giou_loss,
    bbox_l1_loss,
    topological_order_penalty
)

__all__ = [
    "GeometryAwareLoss",
    "compute_loss_warmup_lambda",
    "generalized_box_iou",
    "giou_loss",
    "bbox_l1_loss",
    "topological_order_penalty"
]
