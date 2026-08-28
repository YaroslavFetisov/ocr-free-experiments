"""
Geometry-Aware Loss Module for OCR-Free Document AI (Stage 4 Novelty Implementation).
Mathematical formulation:
    L_total = L_NLL + lambda(e) * [ L_GIoU(B_pred, B_gt) + mu * ||B_pred - B_gt||_1 ]

Components:
1. L_NLL: Autoregressive text generation cross-entropy loss.
2. L_GIoU: Generalized Intersection over Union loss on 2D coordinates [0, 1000).
3. L_L1 / Smooth L1: Coordinate regression penalty scaled by mu (default: 1.0).
4. Dynamic Loss Warmup: lambda(e) = lambda_max * min(1.0, e / e_warmup).
5. Topological Order Penalty: Optional component penalizing spatial layout inversions.
"""

import math
from typing import Dict, Any, List, Optional, Tuple, Union

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    _TORCH_AVAILABLE = True
except ImportError:
    _TORCH_AVAILABLE = False


def compute_loss_warmup_lambda(
    epoch: float,
    lambda_max: float = 0.1,
    e_warmup: float = 2.0
) -> float:
    """
    Computes dynamic loss warmup coefficient lambda(e).
    lambda(e) = lambda_max * min(1.0, epoch / e_warmup)
    """
    if e_warmup <= 0:
        return float(lambda_max)
    ratio = max(0.0, float(epoch)) / float(e_warmup)
    return float(lambda_max * min(1.0, ratio))


def generalized_box_iou(
    boxes1: Any,
    boxes2: Any,
    eps: float = 1e-7
) -> Any:
    """
    Calculates Generalized IoU (GIoU) between two sets of 2D bounding boxes.
    Boxes format: [x1, y1, x2, y2] in range [0, 1] or [0, 1000].
    
    GIoU = IoU - (Area_C - Area_Union) / Area_C
    where Area_C is the area of the smallest enclosing bounding box.
    """
    if not _TORCH_AVAILABLE or not isinstance(boxes1, torch.Tensor):
        # Python / NumPy fallback calculation
        b1 = list(boxes1)
        b2 = list(boxes2)
        
        # Ensure x1 < x2 and y1 < y2
        b1_x1, b1_y1, b1_x2, b1_y2 = min(b1[0], b1[2]), min(b1[1], b1[3]), max(b1[0], b1[2]), max(b1[1], b1[3])
        b2_x1, b2_y1, b2_x2, b2_y2 = min(b2[0], b2[2]), min(b2[1], b2[3]), max(b2[0], b2[2]), max(b2[1], b2[3])
        
        inter_x1 = max(b1_x1, b2_x1)
        inter_y1 = max(b1_y1, b2_y1)
        inter_x2 = min(b1_x2, b2_x2)
        inter_y2 = min(b1_y2, b2_y2)
        
        inter_area = max(0.0, inter_x2 - inter_x1) * max(0.0, inter_y2 - inter_y1)
        area1 = (b1_x2 - b1_x1) * (b1_y2 - b1_y1)
        area2 = (b2_x2 - b2_x1) * (b2_y2 - b2_y1)
        union_area = area1 + area2 - inter_area
        
        iou = inter_area / (union_area + eps)
        
        # Enclosing box C
        enc_x1 = min(b1_x1, b2_x1)
        enc_y1 = min(b1_y1, b2_y1)
        enc_x2 = max(b1_x2, b2_x2)
        enc_y2 = max(b1_y2, b2_y2)
        enc_area = (enc_x2 - enc_x1) * (enc_y2 - enc_y1)
        
        if enc_area <= eps:
            return 1.0
        
        giou = iou - (enc_area - union_area) / (enc_area + eps)
        return giou

    # PyTorch Tensor vectorized implementation
    b1_x1, b1_y1 = torch.min(boxes1[..., 0], boxes1[..., 2]), torch.min(boxes1[..., 1], boxes1[..., 3])
    b1_x2, b1_y2 = torch.max(boxes1[..., 0], boxes1[..., 2]), torch.max(boxes1[..., 1], boxes1[..., 3])

    b2_x1, b2_y1 = torch.min(boxes2[..., 0], boxes2[..., 2]), torch.min(boxes2[..., 1], boxes2[..., 3])
    b2_x2, b2_y2 = torch.max(boxes2[..., 0], boxes2[..., 2]), torch.max(boxes2[..., 1], boxes2[..., 3])

    inter_x1 = torch.max(b1_x1, b2_x1)
    inter_y1 = torch.max(b1_y1, b2_y1)
    inter_x2 = torch.min(b1_x2, b2_x2)
    inter_y2 = torch.min(b1_y2, b2_y2)

    inter_w = (inter_x2 - inter_x1).clamp(min=0)
    inter_h = (inter_y2 - inter_y1).clamp(min=0)
    inter_area = inter_w * inter_h

    area1 = (b1_x2 - b1_x1) * (b1_y2 - b1_y1)
    area2 = (b2_x2 - b2_x1) * (b2_y2 - b2_y1)
    union_area = area1 + area2 - inter_area

    iou = inter_area / (union_area + eps)

    # Smallest enclosing box
    enc_x1 = torch.min(b1_x1, b2_x1)
    enc_y1 = torch.min(b1_y1, b2_y1)
    enc_x2 = torch.max(b1_x2, b2_x2)
    enc_y2 = torch.max(b1_y2, b2_y2)

    enc_w = (enc_x2 - enc_x1).clamp(min=0)
    enc_h = (enc_y2 - enc_y1).clamp(min=0)
    enc_area = enc_w * enc_h

    giou = iou - (enc_area - union_area) / (enc_area + eps)
    return giou


def giou_loss(
    pred_boxes: Any,
    gt_boxes: Any,
    reduction: str = "mean"
) -> Any:
    """
    Computes Generalized IoU Loss: L_GIoU = 1 - GIoU.
    """
    giou = generalized_box_iou(pred_boxes, gt_boxes)
    if not _TORCH_AVAILABLE or not isinstance(giou, torch.Tensor):
        return 1.0 - float(giou)

    loss = 1.0 - giou
    if reduction == "mean":
        return loss.mean()
    elif reduction == "sum":
        return loss.sum()
    return loss


def bbox_l1_loss(
    pred_boxes: Any,
    gt_boxes: Any,
    smooth: bool = True,
    beta: float = 0.01,
    reduction: str = "mean"
) -> Any:
    """
    Computes L1 or Smooth L1 coordinate loss for 2D Bounding Boxes.
    When coordinates are in normalized [0, 1] range, beta=0.01 corresponds to
    a 10-pixel smoothing threshold on a 1000-pixel document coordinate scale.
    """
    if not _TORCH_AVAILABLE or not isinstance(pred_boxes, torch.Tensor):
        diffs = [abs(p - g) for p, g in zip(pred_boxes, gt_boxes)]
        return sum(diffs) / max(1, len(diffs))

    if smooth:
        loss = F.smooth_l1_loss(pred_boxes, gt_boxes, beta=beta, reduction=reduction)
    else:
        loss = F.l1_loss(pred_boxes, gt_boxes, reduction=reduction)
    return loss


def topological_order_penalty(
    pred_boxes: Any,
    gt_boxes: Any,
    coord_index: int = 1  # 1 for y_top (vertical reading order)
) -> Any:
    """
    Topological Order Penalty: Penalizes vertical reading order inversions between entities.
    Vectorized implementation with O(1) PyTorch broadcasting and upper-triangular masking.
    If gt_box_i is above gt_box_j (y_i < y_j), penalizes pred_y_i > pred_y_j.
    """
    if not _TORCH_AVAILABLE or not isinstance(pred_boxes, torch.Tensor):
        if isinstance(pred_boxes, (list, tuple)) and len(pred_boxes) >= 2 and isinstance(gt_boxes, (list, tuple)):
            penalty = 0.0
            count = 0
            n = len(pred_boxes)
            for i in range(n):
                for j in range(i + 1, n):
                    gt_diff = gt_boxes[j][coord_index] - gt_boxes[i][coord_index]
                    gt_order = 1.0 if gt_diff > 0 else (-1.0 if gt_diff < 0 else 0.0)
                    pred_diff = pred_boxes[j][coord_index] - pred_boxes[i][coord_index]
                    inv = max(0.0, -gt_order * pred_diff)
                    penalty += inv
                    count += 1
            return penalty / max(1, count)
        return 0.0

    if pred_boxes.dim() < 2 or pred_boxes.size(0) < 2:
        return torch.tensor(0.0, device=pred_boxes.device if isinstance(pred_boxes, torch.Tensor) else "cpu")

    y_pred = pred_boxes[:, coord_index]  # [N]
    y_gt = gt_boxes[:, coord_index]      # [N]
    n = y_pred.size(0)

    # Vectorized pairwise differences: shape (N, N) where [i, j] is item[j] - item[i]
    gt_diff = y_gt.unsqueeze(0) - y_gt.unsqueeze(1)       # gt_diff[i, j] = y_gt[j] - y_gt[i]
    pred_diff = y_pred.unsqueeze(0) - y_pred.unsqueeze(1) # pred_diff[i, j] = y_pred[j] - y_pred[i]

    gt_order = torch.sign(gt_diff)  # +1 if j is below i, -1 if j is above i
    inv_penalty = F.relu(-gt_order * pred_diff)

    # Strictly upper-triangular mask for all pairs (i < j)
    mask = torch.triu(torch.ones(n, n, dtype=torch.bool, device=pred_boxes.device), diagonal=1)
    if mask.sum() == 0:
        return torch.tensor(0.0, device=pred_boxes.device, dtype=pred_boxes.dtype)

    return inv_penalty[mask].mean()


def extract_grounding_bbox_tensor(
    grounding_bboxes_list: List[Dict[str, List[int]]],
    target_keys: Optional[List[str]] = None,
    default_bbox: Optional[List[float]] = None,
    device: Optional[Any] = None
) -> Any:
    """
    Extracts and tensorizes representative 2D bounding boxes from a batch of grounding dictionaries.
    Returns: Tensor of shape [batch_size, 4] in [0, 1000] scale.
    """
    if default_bbox is None:
        default_bbox = [50.0, 50.0, 500.0, 500.0]

    keys_to_search = target_keys or ["company", "total", "date", "address", "question", "answer"]
    extracted = []

    for item in grounding_bboxes_list:
        found_box = None
        if isinstance(item, dict):
            for k in keys_to_search:
                if k in item and isinstance(item[k], (list, tuple)) and len(item[k]) == 4:
                    if sum(item[k]) > 0:  # Non-zero bounding box
                        found_box = [float(v) for v in item[k]]
                        break
            if found_box is None and len(item) > 0:
                first_val = next(iter(item.values()))
                if isinstance(first_val, (list, tuple)) and len(first_val) == 4:
                    found_box = [float(v) for v in first_val]

        if found_box is None:
            found_box = list(default_bbox)

        extracted.append(found_box)

    if _TORCH_AVAILABLE:
        return torch.tensor(extracted, dtype=torch.float32, device=device or "cpu")
    return extracted


class DocumentBBoxRegressionHead(nn.Module if _TORCH_AVAILABLE else object):
    """
    Differentiable Spatial Bounding Box Regression Head for OCR-Free Document VLMs.
    
    Connects LLM decoder token hidden states / multimodal representations to 
    continuous 2D bounding box coordinates [x1, y1, x2, y2] in normalized [0, 1] range.
    Enables full end-to-end backpropagation for Geometry-Aware Loss (L_GIoU + L1).
    """

    def __init__(
        self,
        hidden_size: int = 1536,
        intermediate_size: int = 256,
        num_coords: int = 4
    ):
        if _TORCH_AVAILABLE:
            super().__init__()
            self.mlp = nn.Sequential(
                nn.Linear(hidden_size, intermediate_size),
                nn.GELU(),
                nn.Linear(intermediate_size, num_coords),
                nn.Sigmoid()  # Restricts bounding box predictions to [0, 1]
            )
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_coords = num_coords

    def __call__(self, *args, **kwargs) -> Any:
        if not _TORCH_AVAILABLE:
            return self.forward(*args, **kwargs)
        return super().__call__(*args, **kwargs)

    def forward(self, hidden_states: Any) -> Any:
        """
        Args:
            hidden_states: Tensor of shape [batch_size, hidden_size]
        Returns:
            Tensor of shape [batch_size, 4] with coordinates in [0, 1]
        """
        if not _TORCH_AVAILABLE or not isinstance(hidden_states, torch.Tensor):
            return [[0.05, 0.05, 0.50, 0.50]]
        return self.mlp(hidden_states)


class GeometryAwareLoss(nn.Module if _TORCH_AVAILABLE else object):
    """
    Integrated Geometry-Aware Loss Module for OCR-Free Document VLM Fine-Tuning.
    
    L_total = L_NLL + lambda(e) * [ L_GIoU(B_pred, B_gt) + mu * L1(B_pred, B_gt) ]
    """

    def __init__(
        self,
        lambda_max: float = 0.1,
        e_warmup: float = 2.0,
        mu_l1: float = 1.0,
        coord_scale: float = 1000.0,
        use_smooth_l1: bool = True,
        use_topological_loss: bool = False,
        topo_weight: float = 0.05
    ):
        if _TORCH_AVAILABLE:
            super().__init__()
        self.lambda_max = lambda_max
        self.e_warmup = e_warmup
        self.mu_l1 = mu_l1
        self.coord_scale = coord_scale
        self.use_smooth_l1 = use_smooth_l1
        self.use_topological_loss = use_topological_loss
        self.topo_weight = topo_weight

    def get_warmup_factor(self, epoch: float) -> float:
        """Calculates current lambda(e) based on epoch."""
        return compute_loss_warmup_lambda(
            epoch=epoch,
            lambda_max=self.lambda_max,
            e_warmup=self.e_warmup
        )

    def __call__(self, *args, **kwargs) -> Dict[str, Any]:
        if not _TORCH_AVAILABLE:
            return self.forward(*args, **kwargs)
        return super().__call__(*args, **kwargs)

    def forward(
        self,
        nll_loss: Any,
        pred_boxes: Optional[Any] = None,
        gt_boxes: Optional[Any] = None,
        current_epoch: float = 0.0
    ) -> Dict[str, Any]:
        """
        Computes composite loss and returns detailed loss breakdown dict.
        """
        current_lambda = self.get_warmup_factor(current_epoch)

        if pred_boxes is None or gt_boxes is None or (isinstance(pred_boxes, (list, tuple)) and len(pred_boxes) == 0):
            # No bounding boxes provided: return pure NLL loss
            return {
                "loss": nll_loss,
                "nll_loss": nll_loss.item() if hasattr(nll_loss, "item") else float(nll_loss),
                "geo_loss": 0.0,
                "giou_loss": 0.0,
                "l1_loss": 0.0,
                "topo_loss": 0.0,
                "lambda_weight": current_lambda
            }

        # 1. Normalize coordinates to [0, 1] if given in [0, 1000] scale
        norm_pred = pred_boxes / self.coord_scale if hasattr(pred_boxes, "div") else [p / self.coord_scale for p in pred_boxes]
        norm_gt = gt_boxes / self.coord_scale if hasattr(gt_boxes, "div") else [g / self.coord_scale for g in gt_boxes]

        # 2. Compute Generalized IoU Loss
        l_giou = giou_loss(norm_pred, norm_gt)

        # 3. Compute L1 / Smooth L1 Coordinate Regression Loss
        l_l1 = bbox_l1_loss(norm_pred, norm_gt, smooth=self.use_smooth_l1)

        # 4. Optional Topological Order Penalty
        l_topo = 0.0
        if self.use_topological_loss:
            l_topo = topological_order_penalty(norm_pred, norm_gt)

        # 5. Composite Geometry Loss: L_geo = L_GIoU + mu * L_L1 + topo_weight * L_topo
        if _TORCH_AVAILABLE and isinstance(l_giou, torch.Tensor):
            l_geo = l_giou + (self.mu_l1 * l_l1)
            if self.use_topological_loss and isinstance(l_topo, torch.Tensor):
                l_geo = l_geo + (self.topo_weight * l_topo)
            total_loss = nll_loss + (current_lambda * l_geo)
        else:
            l_geo = float(l_giou) + float(self.mu_l1 * l_l1) + float(self.topo_weight * l_topo)
            total_loss = float(nll_loss) + float(current_lambda * l_geo)

        return {
            "loss": total_loss,
            "nll_loss": nll_loss.item() if hasattr(nll_loss, "item") else float(nll_loss),
            "geo_loss": l_geo.item() if hasattr(l_geo, "item") else float(l_geo),
            "giou_loss": l_giou.item() if hasattr(l_giou, "item") else float(l_giou),
            "l1_loss": l_l1.item() if hasattr(l_l1, "item") else float(l_l1),
            "topo_loss": l_topo.item() if hasattr(l_topo, "item") else float(l_topo),
            "lambda_weight": current_lambda
        }
