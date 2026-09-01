"""
Document AI Evaluator.
Evaluates model predictions across the 6-level degradation benchmark (L0 - L5)
and computes full robustness metric tables (F1, TED, ANLS, RDI).
"""

import os
import json
from typing import Dict, Any, List, Optional, Union
from .metrics import (
    compute_document_sample_metrics,
    calculate_rdi,
    extract_json_from_response
)


class DocumentEvaluator:
    """
    Evaluation engine for Multimodal Document AI models.
    Supports benchmark analysis by degradation level and automated RDI tracking.
    """

    DEGRADATION_LEVELS = ["L0", "L1", "L2", "L3", "L4", "L5"]

    def __init__(self, output_dir: str = "results"):
        self.output_dir = output_dir

    def evaluate_predictions(
        self,
        predictions: List[Dict[str, Any]],
        ground_truth: Optional[List[Dict[str, Any]]] = None
    ) -> Dict[str, Any]:
        """
        Evaluates a list of prediction records against ground truth.
        Each prediction record is expected to contain:
          - 'id': unique sample ID
          - 'degradation_level': 'L0'..'L5'
          - 'prediction': raw string or parsed dict
          - 'ground_truth': target JSON dict (if not provided separately)
        """
        gt_map = {}
        if ground_truth is not None:
            for item in ground_truth:
                gt_map[item["id"]] = item.get("target_json") or item.get("ground_truth", {})

        # Group per-sample metric records by degradation level
        level_records: Dict[str, List[Dict[str, float]]] = {lvl: [] for lvl in self.DEGRADATION_LEVELS}
        detailed_samples: List[Dict[str, Any]] = []

        for pred_item in predictions:
            sample_id = pred_item.get("id", "")
            level = pred_item.get("degradation_level", "L0")
            if level not in level_records:
                level_records[level] = []

            # Extract predicted JSON
            raw_pred = pred_item.get("prediction", {})
            if isinstance(raw_pred, str):
                pred_json = extract_json_from_response(raw_pred)
            elif isinstance(raw_pred, dict):
                pred_json = raw_pred
            else:
                pred_json = {}

            # Extract ground truth JSON
            gt_json = pred_item.get("target_json") or pred_item.get("ground_truth") or gt_map.get(sample_id, {})

            # Compute metric scores for this document
            sample_metrics = compute_document_sample_metrics(pred_json, gt_json)
            level_records[level].append(sample_metrics)

            detailed_samples.append({
                "id": sample_id,
                "degradation_level": level,
                "predicted_json": pred_json,
                "ground_truth_json": gt_json,
                "metrics": sample_metrics
            })

        # Compute level-wise mean metrics
        metrics_by_level: Dict[str, Dict[str, float]] = {}
        f1_by_level: Dict[str, float] = {}
        anls_by_level: Dict[str, float] = {}
        ted_by_level: Dict[str, float] = {}

        for level in self.DEGRADATION_LEVELS:
            records = level_records[level]
            if not records:
                metrics_by_level[level] = {
                    "count": 0,
                    "entity_f1": 0.0,
                    "entity_precision": 0.0,
                    "entity_recall": 0.0,
                    "entity_f1_exact": 0.0,
                    "anls": 0.0,
                    "ted_score": 0.0
                }
                f1_by_level[level] = 0.0
                anls_by_level[level] = 0.0
                ted_by_level[level] = 0.0
                continue

            count = len(records)
            mean_f1 = sum(r["entity_f1"] for r in records) / count
            mean_prec = sum(r["entity_precision"] for r in records) / count
            mean_rec = sum(r["entity_recall"] for r in records) / count
            mean_f1_exact = sum(r["entity_f1_exact"] for r in records) / count
            mean_anls = sum(r["anls"] for r in records) / count
            mean_ted = sum(r["ted_score"] for r in records) / count

            metrics_by_level[level] = {
                "count": count,
                "entity_f1": float(mean_f1),
                "entity_precision": float(mean_prec),
                "entity_recall": float(mean_rec),
                "entity_f1_exact": float(mean_f1_exact),
                "anls": float(mean_anls),
                "ted_score": float(mean_ted)
            }
            f1_by_level[level] = float(mean_f1)
            anls_by_level[level] = float(mean_anls)
            ted_by_level[level] = float(mean_ted)

        # Compute Robustness Degradation Indices
        rdi_f1 = calculate_rdi(f1_by_level, base_level="L0")
        rdi_anls = calculate_rdi(anls_by_level, base_level="L0")
        rdi_ted = calculate_rdi(ted_by_level, base_level="L0")

        # Global average across all evaluated samples
        total_eval_samples = len(detailed_samples)
        overall_f1 = (
            sum(r["metrics"]["entity_f1"] for r in detailed_samples) / total_eval_samples
            if total_eval_samples > 0 else 0.0
        )
        overall_anls = (
            sum(r["metrics"]["anls"] for r in detailed_samples) / total_eval_samples
            if total_eval_samples > 0 else 0.0
        )
        overall_ted = (
            sum(r["metrics"]["ted_score"] for r in detailed_samples) / total_eval_samples
            if total_eval_samples > 0 else 0.0
        )

        report = {
            "total_evaluated_samples": total_eval_samples,
            "overall_summary": {
                "macro_entity_f1": float(overall_f1),
                "macro_anls": float(overall_anls),
                "macro_ted_score": float(overall_ted),
                "rdi_l3_f1": rdi_f1.get("rdi_l3", 100.0),
                "rdi_in_distribution_f1": rdi_f1.get("in_distribution_mean_rdi", 100.0),
                "rdi_out_of_distribution_f1": rdi_f1.get("out_of_distribution_mean_rdi", 100.0),
                "mean_perturbed_rdi_f1": rdi_f1["mean_perturbed_rdi"]
            },
            "metrics_by_degradation_level": metrics_by_level,
            "rdi_analysis": {
                "f1_rdi": rdi_f1,
                "anls_rdi": rdi_anls,
                "ted_rdi": rdi_ted
            }
        }

        return report

    def save_report(
        self,
        report: Dict[str, Any],
        filename: str = "baseline_metrics.json"
    ) -> str:
        """Saves evaluation report to output directory."""
        os.makedirs(self.output_dir, exist_ok=True)
        save_path = os.path.join(self.output_dir, filename)
        with open(save_path, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        return save_path
