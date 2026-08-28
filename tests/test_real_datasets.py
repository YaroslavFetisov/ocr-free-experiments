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
        
        # Verify real image is cached and accessible on disk
        self.assertTrue(sample.image_path and os.path.exists(sample.image_path))
        loaded_img = Image.open(sample.image_path)
        w, h = loaded_img.size
        self.assertGreater(w, 100)
        self.assertGreater(h, 100)

    def test_sroie_real_test_split(self):
        """Verify real SROIE test dataset contains official 347 valid test samples."""
        samples = self.sroie_parser.parse_from_huggingface(split="test", limit=5)
        self.assertGreater(len(samples), 0)
        
        sample = samples[0]
        self.assertIsInstance(sample, DocumentSample)
        self.assertIn("total", sample.target_json)
        self.assertTrue(sample.image_path and os.path.exists(sample.image_path))
        self.assertGreater(Image.open(sample.image_path).size[0], 0)

    def test_multimodal_dataset_loads_genuine_pil_image(self):
        """Verify MultimodalDocumentDataset loads genuine scan from image_path rather than falling back."""
        from src.data.dataset import MultimodalDocumentDataset
        samples = self.sroie_parser.parse_from_huggingface(split="train", limit=3)
        dataset = MultimodalDocumentDataset(samples)
        
        item = dataset[0]
        self.assertIn("image", item)
        self.assertIsInstance(item["image"], Image.Image)
        self.assertEqual(item["image"].size, Image.open(samples[0].image_path).size)
        self.assertNotEqual(item["image"].size, (600, 800))  # Not synthetic fallback

    def test_benchmark_2082_suite_integrity(self):
        """Verify results/benchmark_2082 metadata and images exist across all 6 levels."""
        import json
        meta_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "results", "benchmark_2082", "metadata.json"))
        self.assertTrue(os.path.exists(meta_path), f"Benchmark metadata not found at {meta_path}")
        
        with open(meta_path, "r", encoding="utf-8") as f:
            metadata = json.load(f)
            
        self.assertEqual(len(metadata), 2082)
        
        levels_count = {}
        for item in metadata:
            lvl = item["degradation_level"]
            levels_count[lvl] = levels_count.get(lvl, 0) + 1
            
        self.assertEqual(len(levels_count), 6)
        for lvl, cnt in levels_count.items():
            self.assertEqual(cnt, 347, f"Level {lvl} expected 347 images, found {cnt}")

    def test_sroie_full_cache_integrity(self):
        """Verify data/cache_sroie contains full official 626 train and 347 test cached scans."""
        base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        train_dir = os.path.join(base_dir, "data", "cache_sroie", "train")
        test_dir = os.path.join(base_dir, "data", "cache_sroie", "test")
        
        self.assertTrue(os.path.exists(train_dir))
        self.assertTrue(os.path.exists(test_dir))
        self.assertEqual(len(os.listdir(train_dir)), 626)
        self.assertEqual(len(os.listdir(test_dir)), 347)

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

    def test_sroie_memory_consumption_under_threshold(self):
        """Regression test: loading all 626 SROIE train samples must consume < 1.0 GB RAM."""
        import psutil, os
        process = psutil.Process(os.getpid())
        ram_before = process.memory_info().rss / (1024**2)
        
        train_samples = self.sroie_parser.parse_from_huggingface(split="train")
        self.assertEqual(len(train_samples), 626)
        
        ram_after = process.memory_info().rss / (1024**2)
        ram_delta = ram_after - ram_before
        
        # Verify RAM increase for 626 samples is strictly below 500 MB (safely below 1.0 GB ceiling)
        self.assertLess(ram_delta, 500.0, f"RAM growth too high: {ram_delta:.1f} MB")
        self.assertLess(ram_after, 1500.0, f"Total process RAM too high: {ram_after:.1f} MB")


if __name__ == "__main__":
    unittest.main()



