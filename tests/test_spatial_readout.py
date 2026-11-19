# -*- coding: utf-8 -*-
"""
Token-level spatial readout for the skip-connection diagnostic.

Run 4 showed that a box head fed one pooled vector cannot beat a blind head:
pooling destroys the layout. The supervisor asked whether a skip connection
could carry the spatial signal instead. The head tested here reads the visual
tokens themselves -- one attention query per field -- and takes the box centre
from the known grid position of the tokens it attends to.

A null result from runners/diagnose_geometry_head.py only means something if
this head CAN locate a field when the information is there. The synthetic test
below is that guarantee: if it fails, the head is broken, not the model.
"""
import os
import sys
import unittest

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.models.spatial_readout import (
    AttentionBoxHead, GEO_READOUTS, merged_token_centres, predict_field_boxes)


class TestMergedTokenCentres(unittest.TestCase):

    def test_row_major_centres_of_the_merged_grid(self):
        # 4 x 6 patches, merged 2 x 2 -> 2 rows x 3 columns of tokens.
        c = merged_token_centres(torch.tensor([[1, 4, 6]]))
        self.assertEqual(tuple(c.shape), (6, 2))
        expected = torch.tensor([[1 / 6, 1 / 4], [3 / 6, 1 / 4], [5 / 6, 1 / 4],
                                 [1 / 6, 3 / 4], [3 / 6, 3 / 4], [5 / 6, 3 / 4]])
        self.assertTrue(torch.allclose(c, expected))

    def test_token_count_matches_qwen2vl(self):
        """t*h*w/4 tokens, the number of image tokens Qwen2-VL inserts."""
        c = merged_token_centres(torch.tensor([[1, 38, 54]]))
        self.assertEqual(c.shape[0], 38 * 54 // 4)


class TestAttentionBoxHead(unittest.TestCase):

    def test_boxes_are_ordered_and_inside_the_image(self):
        torch.manual_seed(0)
        head = AttentionBoxHead(in_dim=16, num_fields=4)
        centres = merged_token_centres(torch.tensor([[1, 8, 12]]))
        out = head(torch.randn(centres.shape[0], 16), centres)
        self.assertEqual(tuple(out.shape), (1, 4, 4))
        self.assertTrue(bool((out >= 0).all() and (out <= 1).all()))
        self.assertTrue(bool((out[..., 2] >= out[..., 0]).all()))
        self.assertTrue(bool((out[..., 3] >= out[..., 1]).all()))

    def test_mean_box_seeds_the_initial_size(self):
        head = AttentionBoxHead(in_dim=8, num_fields=2,
                                mean_box=torch.tensor([0.2, 0.3, 0.6, 0.4]))
        centres = merged_token_centres(torch.tensor([[1, 4, 4]]))
        out = head(torch.zeros(centres.shape[0], 8), centres)
        w = out[0, :, 2] - out[0, :, 0]
        h = out[0, :, 3] - out[0, :, 1]
        self.assertTrue(torch.allclose(w, torch.full_like(w, 0.4), atol=0.02))
        self.assertTrue(torch.allclose(h, torch.full_like(h, 0.1), atol=0.02))

    def test_locates_a_marked_token_on_documents_it_never_saw(self):
        """The head must find a field when one token says where it is."""
        torch.manual_seed(0)
        dim, size = 16, 0.1
        centres = merged_token_centres(torch.tensor([[1, 12, 16]]))   # 48 tokens
        marker = torch.randn(dim)

        def document():
            feats = torch.randn(centres.shape[0], dim)
            idx = int(torch.randint(0, centres.shape[0], (1,)))
            feats[idx] += 3 * marker
            cx, cy = centres[idx]
            box = torch.tensor([cx - size / 2, cy - size / 2, cx + size / 2, cy + size / 2])
            return feats, box

        head = AttentionBoxHead(in_dim=dim, num_fields=1)
        opt = torch.optim.AdamW(head.parameters(), lr=1e-2)
        for _ in range(400):
            feats, box = document()
            loss = (head(feats, centres)[0, 0] - box).abs().sum()
            opt.zero_grad()
            loss.backward()
            opt.step()

        errors = []
        with torch.no_grad():
            for _ in range(50):
                feats, box = document()
                pred = head(feats, centres)[0, 0]
                errors.append(float(((pred[:2] + pred[2:]) / 2 - (box[:2] + box[2:]) / 2).abs().mean()))
        # A head that ignores the input sits near the grid centre: ~0.25 off.
        self.assertLess(sum(errors) / len(errors), 0.05)



class TestPredictFieldBoxes(unittest.TestCase):
    """The trainer's switch between the run-4 readout and the skip connection."""

    def setUp(self):
        torch.manual_seed(0)
        self.grid = torch.tensor([[1, 4, 6]])               # 6 visual tokens
        self.hidden = torch.randn(1, 10, 8)
        self.mask = torch.ones(1, 10, dtype=torch.long)
        self.merger = torch.randn(6, 8, requires_grad=True)

    def test_known_readouts(self):
        self.assertEqual(set(GEO_READOUTS), {"pooled", "merger_attention"})

    def test_pooled_is_the_run4_computation(self):
        from src.losses.geometry_loss import DocumentBBoxRegressionHead
        head = DocumentBBoxRegressionHead(hidden_size=8, num_fields=4)
        got = predict_field_boxes("pooled", head, self.hidden, self.mask, None, self.grid)
        pooled = self.hidden.sum(1) / 10
        self.assertTrue(torch.allclose(got, head(pooled) * 1000.0))

    def test_merger_attention_reads_the_projector_and_trains_it(self):
        head = AttentionBoxHead(8, 4)
        got = predict_field_boxes("merger_attention", head, self.hidden, self.mask,
                                  self.merger, self.grid)
        self.assertEqual(tuple(got.shape), (1, 4, 4))
        self.assertTrue(bool((got >= 0).all() and (got <= 1000).all()))
        got.sum().backward()
        # The gradient must reach the projector output: that is the point of the
        # skip connection -- the geometry loss trains visual.merger's adapters.
        self.assertIsNotNone(self.merger.grad)
        self.assertGreater(float(self.merger.grad.abs().sum()), 0.0)

    def test_merger_attention_refuses_a_batch(self):
        head = AttentionBoxHead(8, 4)
        with self.assertRaises(ValueError):
            predict_field_boxes("merger_attention", head, self.hidden.repeat(2, 1, 1),
                                self.mask.repeat(2, 1), self.merger, self.grid)

    def test_merger_attention_without_captured_tokens_fails(self):
        head = AttentionBoxHead(8, 4)
        with self.assertRaises(RuntimeError):
            predict_field_boxes("merger_attention", head, self.hidden, self.mask, None, self.grid)

    def test_token_count_mismatch_fails(self):
        head = AttentionBoxHead(8, 4)
        with self.assertRaises(RuntimeError):
            predict_field_boxes("merger_attention", head, self.hidden, self.mask,
                                torch.randn(5, 8), self.grid)

    def test_unknown_readout_fails(self):
        with self.assertRaises(ValueError):
            predict_field_boxes("magic", None, self.hidden, self.mask, None, self.grid)

if __name__ == "__main__":
    unittest.main()
