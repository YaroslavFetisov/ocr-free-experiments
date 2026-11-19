# -*- coding: utf-8 -*-
"""
Field boxes must move with the pixels.

Runs 1-4 trained the geometry head on degraded images whose boxes were never
transformed: L1 tilts and shifts the receipt, L3 crumples and warps it, and the
clean jitter rotates it by up to a degree, while the target boxes stayed where
they were on the original scan. Part of the regression targets were therefore
wrong, which is one of the two measured reasons the geometry term never fell.

The *_with_boxes functions push each box through the same random transform as
the image, as a mask, and read the box back off the transformed mask. The image
they return must be pixel-identical to the old functions for the same seed, so
nothing else about training changes.
"""
import os
import sys
import unittest

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.augmentations.degradations import (
    apply_clean_jitter, apply_clean_jitter_with_boxes,
    apply_degradation, apply_degradation_with_boxes)

LEVELS = ["L0", "L1", "L2", "L3", "L4", "L5"]
# 0-1000 normalised, the format SROIEParser produces
# Blocks kept well apart so that locating one block's ink never picks up another.
BOXES = {"company": [100, 50, 900, 120], "date": [80, 450, 400, 490],
         "address": [100, 250, 900, 330], "total": [600, 800, 900, 850]}


def receipt_with_ink_at_boxes(w=600, h=900, only=None):
    """White page, a solid black block exactly where each box is (or one box)."""
    img = np.full((h, w, 3), 255, dtype=np.uint8)
    for key, (x1, y1, x2, y2) in BOXES.items():
        if only is not None and key != only:
            continue
        img[int(y1 * h / 1000):int(y2 * h / 1000), int(x1 * w / 1000):int(x2 * w / 1000)] = 0
    return Image.fromarray(img)


def ink_box(img):
    """Bounding box (0-1000) of all dark pixels."""
    a = np.asarray(img.convert("L"))
    h, w = a.shape
    ys, xs = np.nonzero(a < 128)
    return [xs.min() * 1000 / w, ys.min() * 1000 / h,
            (xs.max() + 1) * 1000 / w, (ys.max() + 1) * 1000 / h]


class TestImageIsUnchanged(unittest.TestCase):

    def test_same_pixels_as_apply_degradation_on_every_level(self):
        img = receipt_with_ink_at_boxes()
        for level in LEVELS:
            old = np.asarray(apply_degradation(img, level=level, seed=7))
            new, _ = apply_degradation_with_boxes(img, BOXES, level=level, seed=7)
            self.assertTrue(np.array_equal(old, np.asarray(new)), level)

    def test_clean_jitter_is_deterministic_for_a_seed(self):
        img = receipt_with_ink_at_boxes()
        a = np.asarray(apply_clean_jitter(img, seed=11))
        b = np.asarray(apply_clean_jitter(img, seed=11))
        self.assertTrue(np.array_equal(a, b))

    def test_same_pixels_as_apply_clean_jitter(self):
        img = receipt_with_ink_at_boxes()
        old = np.asarray(apply_clean_jitter(img, seed=11))
        new, _ = apply_clean_jitter_with_boxes(img, BOXES, seed=11)
        self.assertTrue(np.array_equal(old, np.asarray(new)))


class TestBoxesFollowThePixels(unittest.TestCase):

    def assert_boxes_on_ink(self, level, seed, tol=15):
        """Each field rendered alone and put through the same transform (same seed,
        same image size, so the same random draw): its ink is where the box says."""
        _, boxes = apply_degradation_with_boxes(
            receipt_with_ink_at_boxes(), BOXES, level=level, seed=seed)
        for key in BOXES:
            alone, _ = apply_degradation_with_boxes(
                receipt_with_ink_at_boxes(only=key), BOXES, level=level, seed=seed)
            found = ink_box(alone)
            for got, want in zip(boxes[key], found):
                self.assertLess(abs(got - want), tol,
                                "%s %s: box %s, ink at %s" % (level, key, boxes[key], found))

    def test_tilt_and_shift_L1(self):
        for seed in (1, 2, 3):
            self.assert_boxes_on_ink("L1", seed)

    def test_crumple_and_warp_L3(self):
        for seed in (1, 2, 3):
            self.assert_boxes_on_ink("L3", seed)

    def test_the_transform_actually_moves_boxes(self):
        """Otherwise the tests above would pass on the old, untransformed boxes."""
        img = receipt_with_ink_at_boxes()
        _, boxes = apply_degradation_with_boxes(img, BOXES, level="L3", seed=1)
        shift = max(abs(a - b) for k in BOXES for a, b in zip(BOXES[k], boxes[k]))
        self.assertGreater(shift, 15)

    def test_photometric_levels_leave_boxes_alone(self):
        img = receipt_with_ink_at_boxes()
        for level in ("L0", "L2", "L4"):
            _, boxes = apply_degradation_with_boxes(img, BOXES, level=level, seed=5)
            for k in BOXES:
                for a, b in zip(BOXES[k], boxes[k]):
                    self.assertLessEqual(abs(a - b), 2, (level, k))

    def test_missing_field_stays_missing(self):
        img = receipt_with_ink_at_boxes()
        given = dict(BOXES, total=[0, 0, 0, 0])
        _, boxes = apply_degradation_with_boxes(img, given, level="L1", seed=1)
        self.assertEqual(boxes["total"], [0, 0, 0, 0])
        _, boxes = apply_clean_jitter_with_boxes(img, given, seed=1)
        self.assertEqual(boxes["total"], [0, 0, 0, 0])



class TestDatasetCarriesTransformedBoxes(unittest.TestCase):

    def _sample(self):
        from src.data.schemas import DocumentSample
        return DocumentSample(id="s0", image=receipt_with_ink_at_boxes(),
                              target_json={"company": "X"}, grounding_bboxes=dict(BOXES))

    def test_default_keeps_the_boxes_of_the_original_scan(self):
        from src.data.dataset import MultimodalDocumentDataset
        ds = MultimodalDocumentDataset([self._sample()], degradation_level="L3", seed=42)
        self.assertEqual(ds[0]["grounding_bboxes"], BOXES)

    def test_transform_boxes_returns_the_moved_boxes(self):
        from src.data.dataset import MultimodalDocumentDataset
        ds = MultimodalDocumentDataset([self._sample()], degradation_level="L3", seed=42,
                                       transform_boxes=True)
        _, expected = apply_degradation_with_boxes(
            receipt_with_ink_at_boxes(), BOXES, level="L3", seed=42 + 0)
        self.assertEqual(ds[0]["grounding_bboxes"], expected)
        self.assertNotEqual(expected, BOXES)

    def test_random_levels_with_transform_boxes_run(self):
        from src.data.dataset import MultimodalDocumentDataset
        ds = MultimodalDocumentDataset([self._sample()] * 8, degradation_level="random",
                                       seed=42, transform_boxes=True)
        for i in range(8):
            boxes = ds[i]["grounding_bboxes"]
            self.assertEqual(set(boxes), set(BOXES))

if __name__ == "__main__":
    unittest.main()
