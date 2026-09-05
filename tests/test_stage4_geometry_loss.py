"""
Unit tests for Stage 4: Geometry-Aware Loss (NLL + GIoU + L1 + Warmup) and Loss Screening.
"""

import os
import sys
import unittest
import json
from PIL import Image

_this_dir = os.path.dirname(os.path.abspath(__file__))
_exp_dir = os.path.abspath(os.path.join(_this_dir, ".."))
_root_dir = os.path.abspath(os.path.join(_this_dir, "../.."))
for p in [_exp_dir, _root_dir]:
    if p not in sys.path:
        sys.path.insert(0, p)

try:
    import torch
    import torch.nn as nn
    _TORCH_AVAILABLE = True
except ImportError:
    _TORCH_AVAILABLE = False

from src.losses.geometry_loss import (
    GeometryAwareLoss,
    DocumentBBoxRegressionHead,
    extract_grounding_bbox_tensor,
    compute_loss_warmup_lambda,
    generalized_box_iou,
    giou_loss,
    bbox_l1_loss,
    topological_order_penalty
)
from src.models.train_full_method import train_full_method_with_geometry_loss
from src.evaluation.baselines.qwen2_vl_full_method_extractor import (
    Qwen2VLGeoLossExtractor,
    Qwen2VLFullMethodExtractor
)


class TestStage4GeometryLoss(unittest.TestCase):

    def test_loss_warmup_lambda_schedule(self):
        # lambda_max = 0.1, e_warmup = 2.0
        self.assertAlmostEqual(compute_loss_warmup_lambda(0.0, 0.1, 2.0), 0.0)
        self.assertAlmostEqual(compute_loss_warmup_lambda(1.0, 0.1, 2.0), 0.05)
        self.assertAlmostEqual(compute_loss_warmup_lambda(2.0, 0.1, 2.0), 0.10)
        self.assertAlmostEqual(compute_loss_warmup_lambda(5.0, 0.1, 2.0), 0.10)
        self.assertAlmostEqual(compute_loss_warmup_lambda(8.0, 0.1, 2.0), 0.10)

    def test_generalized_box_iou_identical_boxes(self):
        if _TORCH_AVAILABLE:
            b1 = torch.tensor([[100.0, 100.0, 200.0, 200.0]])
            b2 = torch.tensor([[100.0, 100.0, 200.0, 200.0]])
            giou = generalized_box_iou(b1, b2)
            self.assertAlmostEqual(giou.item(), 1.0, places=4)
            loss = giou_loss(b1, b2)
            self.assertAlmostEqual(loss.item(), 0.0, places=4)
        else:
            b1 = [100.0, 100.0, 200.0, 200.0]
            b2 = [100.0, 100.0, 200.0, 200.0]
            giou = generalized_box_iou(b1, b2)
            self.assertAlmostEqual(float(giou), 1.0, places=4)

    def test_generalized_box_iou_disjoint_boxes(self):
        if _TORCH_AVAILABLE:
            b1 = torch.tensor([[0.0, 0.0, 10.0, 10.0]])
            b2 = torch.tensor([[50.0, 50.0, 60.0, 60.0]])
            giou = generalized_box_iou(b1, b2)
            # For disjoint boxes, GIoU is negative
            self.assertLess(giou.item(), 0.0)
            loss = giou_loss(b1, b2)
            self.assertGreater(loss.item(), 1.0)
        else:
            b1 = [0.0, 0.0, 10.0, 10.0]
            b2 = [50.0, 50.0, 60.0, 60.0]
            giou = generalized_box_iou(b1, b2)
            self.assertLess(float(giou), 0.0)

    def test_bbox_l1_loss(self):
        if _TORCH_AVAILABLE:
            b1 = torch.tensor([[10.0, 20.0, 30.0, 40.0]])
            b2 = torch.tensor([[12.0, 22.0, 32.0, 42.0]])
            l1 = bbox_l1_loss(b1, b2, smooth=False)
            self.assertAlmostEqual(l1.item(), 2.0, places=4)
        else:
            b1 = [10.0, 20.0, 30.0, 40.0]
            b2 = [12.0, 22.0, 32.0, 42.0]
            l1 = bbox_l1_loss(b1, b2, smooth=False)
            self.assertAlmostEqual(float(l1), 2.0, places=4)

    def test_topological_order_penalty(self):
        if _TORCH_AVAILABLE:
            # Correct vertical order: box 0 is top (y=100), box 1 is bottom (y=300)
            gt_boxes = torch.tensor([[50.0, 100.0, 150.0, 150.0], [50.0, 300.0, 150.0, 350.0]])
            pred_correct = torch.tensor([[50.0, 110.0, 150.0, 160.0], [50.0, 310.0, 150.0, 360.0]])
            p_zero = topological_order_penalty(pred_correct, gt_boxes)
            self.assertEqual(p_zero.item(), 0.0)

            # Inverted order: pred 0 is below pred 1
            pred_inverted = torch.tensor([[50.0, 350.0, 150.0, 400.0], [50.0, 100.0, 150.0, 150.0]])
            p_pos = topological_order_penalty(pred_inverted, gt_boxes)
            self.assertGreater(p_pos.item(), 0.0)

    def test_document_bbox_regression_head(self):
        head = DocumentBBoxRegressionHead(hidden_size=64, intermediate_size=32, num_coords=4)
        if _TORCH_AVAILABLE:
            dummy_hidden = torch.randn(2, 64, requires_grad=True)
            pred = head(dummy_hidden)
            self.assertEqual(pred.shape, (2, 4))
            # Check Sigmoid bound [0, 1]
            self.assertTrue((pred >= 0.0).all())
            self.assertTrue((pred <= 1.0).all())
            # Check backward pass
            loss = pred.sum()
            loss.backward()
            self.assertIsNotNone(dummy_hidden.grad)
            self.assertGreater(dummy_hidden.grad.norm().item(), 0.0)
        else:
            pred = head([[0.1] * 64])
            self.assertEqual(len(pred[0]), 4)

    def test_extract_grounding_bbox_tensor(self):
        sample_groundings = [
            {"company": [100, 50, 300, 200], "total": [800, 600, 900, 700]},
            {"question": [150, 120, 250, 220]}
        ]
        t = extract_grounding_bbox_tensor(sample_groundings)
        if _TORCH_AVAILABLE:
            self.assertEqual(t.shape, (2, 4))
            self.assertEqual(t[0].tolist(), [100.0, 50.0, 300.0, 200.0])
            self.assertEqual(t[1].tolist(), [150.0, 120.0, 250.0, 220.0])
        else:
            self.assertEqual(len(t), 2)
            self.assertEqual(t[0], [100.0, 50.0, 300.0, 200.0])

    def test_end_to_end_spatial_gradient_flow(self):
        if not _TORCH_AVAILABLE:
            return

        head = DocumentBBoxRegressionHead(hidden_size=128, intermediate_size=64, num_coords=4)
        loss_mod = GeometryAwareLoss(
            lambda_max=0.1,
            e_warmup=2.0,
            mu_l1=1.0,
            coord_scale=1000.0
        )

        dummy_hidden = torch.randn(4, 128, requires_grad=True)
        pred_boxes_norm = head(dummy_hidden)
        pred_boxes = pred_boxes_norm * 1000.0

        gt_boxes = torch.tensor([
            [100.0, 100.0, 300.0, 300.0],
            [150.0, 150.0, 350.0, 350.0],
            [200.0, 200.0, 400.0, 400.0],
            [250.0, 250.0, 450.0, 450.0]
        ])
        dummy_nll = torch.tensor(1.2, requires_grad=True)

        res = loss_mod(dummy_nll, pred_boxes=pred_boxes, gt_boxes=gt_boxes, current_epoch=2.0)
        self.assertGreater(res["geo_loss"], 0.0)
        self.assertGreater(res["giou_loss"], 0.0)
        self.assertGreater(res["l1_loss"], 0.0)

        # Backpropagation
        res["loss"].backward()

        # Gradients must flow into upstream hidden states!
        self.assertIsNotNone(dummy_hidden.grad)
        self.assertGreater(dummy_hidden.grad.norm().item(), 0.0)
        # Gradients must flow into BBoxRegressionHead parameters!
        for p in head.parameters():
            self.assertIsNotNone(p.grad)
            self.assertGreater(p.grad.norm().item(), 0.0)

    def test_geometry_aware_loss_forward_and_backward(self):
        loss_mod = GeometryAwareLoss(
            lambda_max=0.1,
            e_warmup=2.0,
            mu_l1=1.0,
            coord_scale=1000.0,
            use_smooth_l1=True
        )

        if _TORCH_AVAILABLE:
            pred_b = nn.Parameter(torch.tensor([[100.0, 100.0, 200.0, 200.0]], requires_grad=True))
            gt_b = torch.tensor([[120.0, 110.0, 210.0, 205.0]])
            dummy_nll = nn.Parameter(torch.tensor(1.5, requires_grad=True))

            # Epoch 0 (lambda = 0)
            res_e0 = loss_mod(dummy_nll, pred_b, gt_b, current_epoch=0.0)
            self.assertEqual(res_e0["lambda_weight"], 0.0)
            self.assertAlmostEqual(res_e0["loss"].item(), 1.5, places=4)

            # Epoch 2 (lambda = 0.10)
            res_e2 = loss_mod(dummy_nll, pred_b, gt_b, current_epoch=2.0)
            self.assertEqual(res_e2["lambda_weight"], 0.10)
            self.assertGreater(res_e2["loss"].item(), 1.5)

            # Backward pass check
            res_e2["loss"].backward()
            self.assertIsNotNone(pred_b.grad)
            self.assertGreater(pred_b.grad.norm().item(), 0.0)
        else:
            res = loss_mod(1.5, [100, 100, 200, 200], [120, 110, 210, 205], current_epoch=2.0)
            self.assertIn("loss", res)
            self.assertIn("giou_loss", res)

    def test_full_method_training_dry_run(self):
        """A dry run trains nothing, so it must report nothing it did not measure.

        The previous version asserted `training_metrics.gradient_norm_max < 1.0` on a
        run that performs no backward pass: the value was a hardcoded 0.81, alongside
        an invented parameter audit claiming 27.8M trainable parameters at 1.25% --
        against the real 18,735,104 at 0.841%, and contradicting this project's own
        sub-1% adaptation budget claim. The test passed, which is what kept the
        fabrication in place. It now asserts the opposite: that no measurement is
        reported, and that no filename belonging to a real run is produced.
        """
        # Temporary directory: a dry run writes stubs, and stubs left in
        # results/checkpoints/ are indistinguishable from trained models by name alone.
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = os.path.join(tmp, "full_method_dry_run")
            res = train_full_method_with_geometry_loss(
                output_dir=out_dir,
                epochs=2,
                batch_size=2,
                lambda_max=0.1,
                e_warmup=2.0,
                dry_run=True
            )
            # configuration is known without running anything, so it may be reported
            self.assertEqual(res["loss_configuration"]["lambda_max"], 0.1)
            self.assertEqual(res["planned_training"]["epochs"], 2)

            # nothing measured may be reported
            self.assertEqual(res["status"], "DRY_RUN_NO_TRAINING_PERFORMED")
            self.assertIsNone(res["measured_metrics"])
            self.assertNotIn("training_metrics", res)
            self.assertNotIn("parameter_audit", res)

            # and the dry run must not be mistakable for a trained checkpoint
            self.assertTrue(os.path.exists(
                os.path.join(out_dir, "full_method_dry_run_config.json")))
            self.assertFalse(os.path.exists(
                os.path.join(out_dir, "full_method_training_info.json")))
            self.assertFalse(os.path.exists(
                os.path.join(out_dir, "adapter_model.safetensors")))

    def test_extractors(self):
        extractor_geo = Qwen2VLGeoLossExtractor()
        self.assertEqual(extractor_geo.model_name, "Qwen2-VL-2B-AblationB-GeoLoss")
        
        extractor_full = Qwen2VLFullMethodExtractor()
        self.assertEqual(extractor_full.model_name, "Qwen2-VL-2B-FullMethod-CrossModalGeoLoss")

        dummy_img = Image.new("RGB", (100, 100), color="white")
        try:
            p_geo = extractor_geo.predict(dummy_img)
            self.assertIsInstance(p_geo, dict)
        except RuntimeError as e:
            self.assertIn("Failed to load Qwen2-VL", str(e))

        try:
            p_full = extractor_full.predict(dummy_img)
            self.assertIsInstance(p_full, dict)
        except RuntimeError as e:
            self.assertIn("Failed to load Qwen2-VL", str(e))



if __name__ == "__main__":
    unittest.main()
