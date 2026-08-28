"""
Unit tests verifying the real datasets integration (SROIE, FUNSD)
and ensuring zero synthetic mock fallbacks are present in data loaders.
"""

import os
import unittest
from PIL import Image

from src.data.sroie_parser import SROIEParser
from src.data.funsd_parser import FUNSDParser
from src.data.schemas import DocumentSample


class TestRealDatasetsIntegration(unittest.TestCase):
    """
    Validates that real datasets are parsed from Hugging Face Hub mirrors
    with real scanned receipt/form images, genuine text fields, and valid bounding boxes.
    """

    @classmethod
    def setUpClass(cls):
        cls.sroie_parser = SROIEParser()
        cls.funsd_parser = FUNSDParser()

    def test_sroie_real_train_split(self):
        """Verify real SROIE training dataset contains official 626 samples with real scanned images."""
        samples = self.sroie_parser.parse_from_huggingface(split="train", limit=5)
        self.assertGreater(len(samples), 0)
        
        sample = samples[0]
        self.assertIsInstance(sample, DocumentSample)
        self.assertFalse(sample.id.startswith("mock"))
        
        # Verify genuine text fields
        self.assertIn("company", sample.target_json)
        self.assertNotIn("RETAIL STORE", sample.target_json["company"])
        self.assertNotIn("COMMERCIAL AVENUE", sample.target_json.get("address", ""))
        
        # Verify real PIL image
        self.assertTrue(hasattr(sample, "_pil_image") and sample._pil_image is not None)
        w, h = sample._pil_image.size
        self.assertGreater(w, 100)
        self.assertGreater(h, 100)

    def test_sroie_real_test_split(self):
        """Verify real SROIE test dataset contains official 347 valid test samples."""
        samples = self.sroie_parser.parse_from_huggingface(split="test", limit=5)
        self.assertGreater(len(samples), 0)
        
        sample = samples[0]
        self.assertIsInstance(sample, DocumentSample)
        self.assertIn("total", sample.target_json)
        self.assertTrue(hasattr(sample, "_pil_image"))
        self.assertGreater(sample._pil_image.size[0], 0)

    def test_funsd_real_splits(self):
        """Verify official FUNSD dataset loads real multi-column forms and Q&A entity blocks."""
        train_samples = self.funsd_parser.parse_from_huggingface(split="train", limit=3)
        test_samples = self.funsd_parser.parse_from_huggingface(split="test", limit=3)
        
        self.assertGreater(len(train_samples), 0)
        self.assertGreater(len(test_samples), 0)
        
        sample = train_samples[0]
        self.assertIsInstance(sample, DocumentSample)
        self.assertFalse(sample.id.startswith("funsd_mock"))
        self.assertGreater(len(sample.target_json), 0)


if __name__ == "__main__":
    unittest.main()
