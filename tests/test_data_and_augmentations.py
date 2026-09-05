"""
Unit and integration tests for Stage 1: Data pipeline and degradation suite.
Includes rigorous tests for BoundingBox boundaries, SROIE union boxes,
FUNSD QA pairing, and WildReceipt parsing.
"""

import os
import sys
import unittest
import numpy as np
from PIL import Image
from pydantic import ValidationError

# Ensure both experiments directory and project root are in sys.path
_this_dir = os.path.dirname(os.path.abspath(__file__))
_exp_dir = os.path.abspath(os.path.join(_this_dir, ".."))
_root_dir = os.path.abspath(os.path.join(_this_dir, "../.."))
for p in [_exp_dir, _root_dir]:
    if p not in sys.path:
        sys.path.insert(0, p)

try:
    from src.augmentations.degradations import (
        DegradationLevel,
        apply_degradation,
        build_degradation_pipeline
    )
    from src.augmentations.visualize_degradations import (
        create_synthetic_document_sample,
        generate_degradation_grid
    )
    from src.data.schemas import BoundingBox, DocumentSample
    from src.data.sroie_parser import SROIEParser, sanitize_text
    from src.data.funsd_parser import FUNSDParser
    from src.data.wildreceipt_parser import WildReceiptParser
    from src.data.dataset import MultimodalDocumentDataset
except ImportError:
    from experiments.src.augmentations.degradations import (
        DegradationLevel,
        apply_degradation,
        build_degradation_pipeline
    )
    from experiments.src.augmentations.visualize_degradations import (
        create_synthetic_document_sample,
        generate_degradation_grid
    )
    from experiments.src.data.schemas import BoundingBox, DocumentSample
    from experiments.src.data.sroie_parser import SROIEParser, sanitize_text
    from experiments.src.data.funsd_parser import FUNSDParser
    from experiments.src.data.wildreceipt_parser import WildReceiptParser
    from experiments.src.data.dataset import MultimodalDocumentDataset


class TestBoundingBoxAndSchemas(unittest.TestCase):

    def test_bbox_normalization(self):
        # 1000x1000 image, rect from (100, 200) to (500, 600) [xmin, ymin, xmax, ymax]
        bbox = BoundingBox.from_xyxy_absolute(100, 200, 500, 600, img_w=1000, img_h=1000)
        self.assertEqual(bbox.ymin, 200)
        self.assertEqual(bbox.xmin, 100)
        self.assertEqual(bbox.ymax, 600)
        self.assertEqual(bbox.xmax, 500)
        self.assertEqual(bbox.to_list(), [200, 100, 600, 500])

    def test_bbox_strict_boundary_validation(self):
        # Coordinates must be strictly in [0, 999] for [0, 1000) integer coordinate system
        valid_box = BoundingBox(ymin=0, xmin=0, ymax=999, xmax=999)
        self.assertEqual(valid_box.ymax, 999)

        with self.assertRaises(ValidationError):
            BoundingBox(ymin=0, xmin=0, ymax=1000, xmax=500)

    def test_document_sample_prompt(self):
        sample = DocumentSample(
            id="test_01",
            target_json={"company": "ACME CORP", "total": "100.00"},
            grounding_bboxes={"company": [10, 10, 50, 200], "total": [800, 400, 850, 500]}
        )
        prompt = sample.get_prompt_text()
        self.assertIn('"company"', prompt)
        self.assertIn('"total"', prompt)
        self.assertIn("OCR-free Document AI", prompt)


class TestDegradationPipeline(unittest.TestCase):

    def setUp(self):
        self.test_img = create_synthetic_document_sample(seed=42)

    def test_all_degradation_levels(self):
        for level in DegradationLevel:
            res = apply_degradation(self.test_img, level=level, seed=42)
            self.assertIsInstance(res, Image.Image)
            self.assertEqual(res.size, self.test_img.size)

    def test_deterministic_seeding(self):
        res1 = apply_degradation(self.test_img, level=DegradationLevel.L3, seed=42)
        res2 = apply_degradation(self.test_img, level=DegradationLevel.L3, seed=42)
        np.testing.assert_array_equal(np.array(res1), np.array(res2))

    def test_grid_generation(self):
        # A temporary directory, not a path inside the repository. This wrote to
        # "experiments/results/" -- a path left from when the working directory was
        # the parent of the project -- and since the project root IS experiments/,
        # every run recreated a stray experiments/experiments/results/ tree. The file
        # was cleaned up; the directories were not.
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            grid_path = os.path.join(tmp, "test_grid.png")
            saved = generate_degradation_grid(self.test_img, output_path=grid_path)
            self.assertTrue(os.path.exists(saved))


class TestDatasetAndParsers(unittest.TestCase):

    def test_sroie_union_box_parsing(self):
        parser = SROIEParser()
        img = create_synthetic_document_sample(seed=42)
        kv = {"company": "BOOK KEEPER SDN BHD", "date": "01/01/2026", "address": "KYIV", "total": "50.00"}
        # Multiple tokens making up the company name at different coordinates
        ocr_boxes = [
            {"box": [100, 50, 180, 70], "text": "BOOK"},
            {"box": [190, 50, 270, 70], "text": "KEEPER"},
            {"box": [280, 50, 360, 70], "text": "SDN BHD"},
        ]
        
        sample = parser.parse_sample_from_dict("sample_sroie_1", img, kv, ocr_boxes=ocr_boxes)
        self.assertEqual(sample.id, "sample_sroie_1")
        self.assertEqual(sample.target_json["company"], "BOOK KEEPER SDN BHD")
        
        # Bounding box should span the union from x=100 to x=360
        comp_box = sample.grounding_bboxes["company"]
        self.assertNotEqual(comp_box, [0, 0, 0, 0])
        # Check ymin, xmin, ymax, xmax
        self.assertTrue(comp_box[1] < comp_box[3])

    def test_funsd_parser_qa_pairing(self):
        parser = FUNSDParser()
        img = create_synthetic_document_sample(seed=42)
        blocks = [
            {"id": 0, "label": "question", "text": "Invoice Number:", "box": [50, 100, 150, 120], "linking": []},
            {"id": 1, "label": "answer", "text": "INV-2026-99", "box": [160, 100, 260, 120], "linking": []},
        ]
        sample = parser.parse_sample_from_dict("sample_funsd_1", img, form_blocks=blocks)
        self.assertIn("Invoice Number:", sample.target_json)
        self.assertEqual(sample.target_json["Invoice Number:"], "INV-2026-99")
        self.assertNotEqual(sample.grounding_bboxes["Invoice Number:"], [0, 0, 0, 0])

    def test_wildreceipt_parser(self):
        parser = WildReceiptParser()
        img = create_synthetic_document_sample(seed=42)
        annotations = [
            {"label_name": "Store_Name", "text": "MEGA STORE", "box": [20, 20, 200, 50]},
            {"label_name": "Total", "text": "150.00", "box": [300, 500, 380, 530]}
        ]
        sample = parser.parse_sample_from_dict("sample_wr_1", img, annotations=annotations)
        self.assertEqual(sample.target_json["Store_Name"], "MEGA STORE")
        self.assertEqual(sample.target_json["Total"], "150.00")

    def test_multimodal_dataset_indexing(self):
        sample = DocumentSample(
            id="s1",
            image=Image.new("RGB", (100, 100)),
            target_json={"company": "TEST"},
            grounding_bboxes={"company": [0, 0, 10, 10]}
        )
        ds = MultimodalDocumentDataset(samples=[sample], degradation_level=DegradationLevel.L1)
        self.assertEqual(len(ds), 1)
        item = ds[0]
        self.assertEqual(item["id"], "s1")
        self.assertIsInstance(item["image"], Image.Image)
        self.assertIn("prompt_text", item)


if __name__ == "__main__":
    unittest.main()
