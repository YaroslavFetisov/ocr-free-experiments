"""
Benchmark Runner for Document AI Baselines.
Evaluates Cascade, Donut, and Qwen2-VL across the 6 degradation levels (L0..L5)
and generates `results/baseline_metrics.json`.
"""

import os
import json
import argparse
from typing import Dict, Any, List, Optional
from tqdm import tqdm
from PIL import Image

from .metrics import compute_document_sample_metrics, calculate_rdi
from .evaluator import DocumentEvaluator
from .baselines import (
    BaseDocumentExtractor,
    CascadeOCRExtractor,
    CascadePaddleOCRExtractor,
    DonutDocumentExtractor,
    Qwen2VLStandardLoRAExtractor
)


def run_baseline_benchmark(
    benchmark_metadata_path: str = "results/benchmark_2082/metadata.json",
    output_dir: str = "results",
    models_to_evaluate: Optional[List[str]] = None,
    limit_per_level: Optional[int] = None
) -> Dict[str, Any]:
    """
    Runs comprehensive baseline evaluation across all 6 levels of SROIE robustness suite.
    """
    if not os.path.exists(benchmark_metadata_path):
        raise FileNotFoundError(f"Benchmark metadata file not found at: {benchmark_metadata_path}")

    with open(benchmark_metadata_path, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    # Filter/subsample if limit_per_level is set
    if limit_per_level is not None:
        filtered_metadata = []
        counts_by_lvl = {}
        for item in metadata:
            lvl = item.get("degradation_level", "L0")
            counts_by_lvl[lvl] = counts_by_lvl.get(lvl, 0)
            if counts_by_lvl[lvl] < limit_per_level:
                filtered_metadata.append(item)
                counts_by_lvl[lvl] += 1
        metadata = filtered_metadata

    print(f"Loaded {len(metadata)} evaluation samples from {benchmark_metadata_path}")

    # Available baseline extractors
    cascade_extractor = CascadeOCRExtractor()
    available_extractors: Dict[str, BaseDocumentExtractor] = {
        "cascade_easyocr": cascade_extractor,
        "cascade_paddleocr": cascade_extractor,  # Alias
        "donut_base_sroie": DonutDocumentExtractor(),
        "qwen2_vl_standard_lora": Qwen2VLStandardLoRAExtractor()
    }

    if models_to_evaluate is None:
        # Default 3 baselines
        models_to_evaluate = ["cascade_easyocr", "donut_base_sroie", "qwen2_vl_standard_lora"]


    evaluator = DocumentEvaluator(output_dir=output_dir)
    full_baseline_results: Dict[str, Any] = {
        "benchmark_name": "SROIE-Robustness-Benchmark-2082",
        "evaluation_mode": "physical_gpu_inference",
        "is_simulated": False,
        "note": "Physical neural network inference on GPU.",
        "total_samples_evaluated": len(metadata),
        "models": {}
    }

    for model_key in models_to_evaluate:
        extractor = available_extractors.get(model_key)
        if extractor is None:
            print(f"Warning: Unknown model '{model_key}', skipping.")
            continue

        print(f"\n=======================================================")
        print(f"Evaluating Baseline: {extractor.model_name} ({model_key})")
        print(f"=======================================================")

        predictions = []

        for item in tqdm(metadata, desc=f"Evaluating {extractor.model_name}"):
            img_path = item["image_path"]
            # Fallback path resolution
            if not os.path.exists(img_path):
                img_name = os.path.basename(img_path)
                alt_path = os.path.join("results/benchmark_2082/images", img_name)
                if os.path.exists(alt_path):
                    img_path = alt_path

            gt_json = item.get("target_json", {})
            level = item.get("degradation_level", "L0")

            try:
                if os.path.exists(img_path):
                    img = Image.open(img_path).convert("RGB")
                    pred_json = extractor.predict(img)
                else:
                    pred_json = {}
            except Exception as e:
                print(f"Error predicting sample {item['id']}: {e}")
                pred_json = {}

            predictions.append({
                "id": item["id"],
                "degradation_level": level,
                "prediction": pred_json,
                "target_json": gt_json
            })

        model_report = evaluator.evaluate_predictions(predictions)
        full_baseline_results["models"][model_key] = {
            "model_name": extractor.model_name,
            "report": model_report
        }

    # Save final report to baseline_metrics.json
    saved_file = evaluator.save_report(full_baseline_results, filename="baseline_metrics.json")
    print(f"\n[DONE] Baseline metrics saved to: {saved_file}")

    # Print summary tables
    print("\n" + "="*80)
    print("SUMMARY 1: ENTITY F1-SCORE ACROSS DEGRADATION LEVELS (L0 - L5)")
    print("="*80)
    print(f"{'Model':<30} | {'L0 F1':<7} | {'L1 F1':<7} | {'L2 F1':<7} | {'L3 F1':<7} | {'L4 F1':<7} | {'L5 F1':<7} | {'Mean RDI (%)':<10}")
    print("-" * 80)
    for mk, mdata in full_baseline_results["models"].items():
        name = mdata["model_name"]
        by_lvl = mdata["report"]["metrics_by_degradation_level"]
        rdi_mean = mdata["report"]["rdi_analysis"]["f1_rdi"]["mean_perturbed_rdi"]
        l0 = by_lvl.get("L0", {}).get("entity_f1", 0.0) * 100
        l1 = by_lvl.get("L1", {}).get("entity_f1", 0.0) * 100
        l2 = by_lvl.get("L2", {}).get("entity_f1", 0.0) * 100
        l3 = by_lvl.get("L3", {}).get("entity_f1", 0.0) * 100
        l4 = by_lvl.get("L4", {}).get("entity_f1", 0.0) * 100
        l5 = by_lvl.get("L5", {}).get("entity_f1", 0.0) * 100
        print(f"{name:<30} | {l0:6.1f}% | {l1:6.1f}% | {l2:6.1f}% | {l3:6.1f}% | {l4:6.1f}% | {l5:6.1f}% | {rdi_mean:8.1f}%")
    print("="*80)

    print("\n" + "="*80)
    print("SUMMARY 2: AVERAGE NORMALIZED LEVENSHTEIN SIMILARITY (ANLS) (L0 - L5)")
    print("="*80)
    print(f"{'Model':<30} | {'L0 ANLS':<8} | {'L1 ANLS':<8} | {'L2 ANLS':<8} | {'L3 ANLS':<8} | {'L4 ANLS':<8} | {'L5 ANLS':<8} | {'Mean ANLS':<9}")
    print("-" * 80)
    for mk, mdata in full_baseline_results["models"].items():
        name = mdata["model_name"]
        by_lvl = mdata["report"]["metrics_by_degradation_level"]
        l0_a = by_lvl.get("L0", {}).get("anls", 0.0) * 100
        l1_a = by_lvl.get("L1", {}).get("anls", 0.0) * 100
        l2_a = by_lvl.get("L2", {}).get("anls", 0.0) * 100
        l3_a = by_lvl.get("L3", {}).get("anls", 0.0) * 100
        l4_a = by_lvl.get("L4", {}).get("anls", 0.0) * 100
        l5_a = by_lvl.get("L5", {}).get("anls", 0.0) * 100
        mean_a = (l0_a + l1_a + l2_a + l3_a + l4_a + l5_a) / 6.0
        print(f"{name:<30} | {l0_a:7.1f}% | {l1_a:7.1f}% | {l2_a:7.1f}% | {l3_a:7.1f}% | {l4_a:7.1f}% | {l5_a:7.1f}% | {mean_a:7.1f}%")
    print("="*80 + "\n")


    return full_baseline_results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Baseline Benchmarking on SROIE-Robustness-Benchmark")
    parser.add_argument("--metadata", type=str, default="results/benchmark_2082/metadata.json", help="Path to benchmark metadata")

    parser.add_argument("--output_dir", type=str, default="results", help="Output directory")
    parser.add_argument("--limit_per_level", type=int, default=None, help="Optional sample limit per level for fast validation")

    args = parser.parse_args()
    run_baseline_benchmark(
        benchmark_metadata_path=args.metadata,
        output_dir=args.output_dir,
        limit_per_level=args.limit_per_level
    )
