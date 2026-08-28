"""
Benchmark Generator for SROIE-Robustness-Benchmark (2082 test samples).
Creates a deterministic, frozen evaluation set across all 6 degradation levels (L0..L5):
347 (L0 Clean) + 347 * 5 (L1..L5 Degraded) = 2082 Total Images.
"""

import os
import json
import argparse
from typing import List, Optional
from tqdm import tqdm
from PIL import Image

from .schemas import DocumentSample
from .sroie_parser import SROIEParser
from ..augmentations.degradations import apply_degradation, DegradationLevel
from ..augmentations.visualize_degradations import create_synthetic_document_sample


def generate_robustness_benchmark(
    sroie_test_dir: Optional[str] = None,
    output_dir: str = "results/benchmark_2082",
    seed: int = 42,
    num_samples_limit: Optional[int] = 347
) -> str:
    """
    Generates deterministic benchmark of 2082 document images for robustness benchmarking.
    """
    os.makedirs(output_dir, exist_ok=True)
    images_dir = os.path.join(output_dir, "images")
    os.makedirs(images_dir, exist_ok=True)

    parser = SROIEParser()
    samples: List[DocumentSample] = []

    # 1. Load test samples (Fail-Fast: strictly real dataset)
    if sroie_test_dir and os.path.exists(sroie_test_dir):
        print(f"Loading SROIE test samples from local directory: {sroie_test_dir}")
        samples = parser.parse_from_local(sroie_test_dir)
    else:
        try:
            print("Attempting to load SROIE test split from Hugging Face Hub...")
            samples = parser.parse_from_huggingface(split="test", limit=num_samples_limit)
        except Exception as e:
            raise RuntimeError(
                f"Failed to load real SROIE test dataset from Hugging Face Hub: {e}. "
                f"Ensure internet connectivity or provide a valid local path to --sroie_test_dir."
            ) from e

    # Slice to exact required limit (default 347 for full SROIE test set)
    if num_samples_limit is not None and len(samples) > num_samples_limit:
        samples = samples[:num_samples_limit]

    print(f"Generating robustness suite for {len(samples)} base samples across 6 levels (L0..L5)...")

    benchmark_records = []
    levels = list(DegradationLevel)

    total_expected = len(samples) * len(levels)

    with tqdm(total=total_expected, desc="Generating benchmark") as pbar:
        for idx, sample in enumerate(samples):
            # Load genuine base image
            if hasattr(sample, "_pil_image") and sample._pil_image is not None:
                base_img = sample._pil_image.convert("RGB")
            elif sample.image_path and os.path.exists(sample.image_path):
                base_img = Image.open(sample.image_path).convert("RGB")
            else:
                raise ValueError(
                    f"Sample '{sample.id}' does not contain a valid _pil_image or accessible image_path."
                )

            # Resize large high-resolution document scans to max 1024px
            if max(base_img.size) > 1024:
                scale = 1024.0 / max(base_img.size)
                new_w = int(round(base_img.size[0] * scale))
                new_h = int(round(base_img.size[1] * scale))
                base_img = base_img.resize((new_w, new_h), Image.Resampling.LANCZOS)

            for level in levels:
                degraded_id = f"{sample.id}_{level.value}"
                img_filename = f"{degraded_id}.png"
                img_out_path = os.path.join(images_dir, img_filename)

                # Deterministic seed per image and level
                item_seed = seed + (idx * 100) + levels.index(level)
                degraded_img = apply_degradation(base_img, level=level, seed=item_seed)
                degraded_img.save(img_out_path, format="PNG")

                benchmark_records.append({
                    "id": degraded_id,
                    "original_id": sample.id,
                    "degradation_level": level.value,
                    "image_path": img_out_path,
                    "target_json": sample.target_json,
                    "grounding_bboxes": sample.grounding_bboxes,
                    "task_name": sample.task_name
                })
                pbar.update(1)

    # Save benchmark metadata JSON
    metadata_path = os.path.join(output_dir, "metadata.json")
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(benchmark_records, f, ensure_ascii=False, indent=2)

    # Save summary stats
    summary_path = os.path.join(output_dir, "benchmark_summary.json")
    summary = {
        "benchmark_name": "SROIE-Robustness-Benchmark",
        "num_base_samples": len(samples),
        "total_generated_images": len(benchmark_records),
        "degradation_levels": [l.value for l in levels],
        "samples_per_level": len(samples),
        "seed": seed,
        "metadata_file": metadata_path
    }
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"\n[DONE] Benchmark successfully generated!")
    print(f"Total benchmark images: {len(benchmark_records)}")
    print(f"Metadata file: {metadata_path}")
    print(f"Summary file: {summary_path}")

    return metadata_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate SROIE-Robustness Benchmark (2082 samples)")
    parser.add_argument("--sroie_test_dir", type=str, default=None, help="Path to local SROIE test directory")
    parser.add_argument("--output_dir", type=str, default="results/benchmark_2082", help="Output directory")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    parser.add_argument("--num_samples", type=int, default=347, help="Number of test samples (default: 347)")

    args = parser.parse_args()
    generate_robustness_benchmark(
        sroie_test_dir=args.sroie_test_dir,
        output_dir=args.output_dir,
        seed=args.seed,
        num_samples_limit=args.num_samples
    )
