import os
import json
from typing import Dict, Any, List, Optional, Union, Set
from .metrics import (
    compute_document_sample_metrics,
    calculate_rdi,
    extract_json_from_response,
    normalize_text_value
)
from .statistical_testing import compute_bootstrap_rdi_ci, normalize_document_id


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
        ground_truth: Optional[List[Dict[str, Any]]] = None,
        seen_companies: Optional[Set[str]] = None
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
        level_records: Dict[str, List[Dict[str, Any]]] = {lvl: [] for lvl in self.DEGRADATION_LEVELS}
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
            
            # Determine seen / unseen company status
            company_name = normalize_text_value(gt_json.get("company", ""))
            is_seen = (company_name in seen_companies) if seen_companies is not None else None

            sample_record = {
                "sample_id": sample_id,
                "document_id": normalize_document_id(sample_id),
                "degradation_level": level,
                "company": company_name,
                "is_seen_company": is_seen,
                "entity_f1": sample_metrics["entity_f1"],
                "entity_precision": sample_metrics["entity_precision"],
                "entity_recall": sample_metrics["entity_recall"],
                "entity_f1_exact": sample_metrics["entity_f1_exact"],
                "anls": sample_metrics["anls"],
                "ted_score": sample_metrics["ted_score"]
            }
            level_records[level].append(sample_record)

            detailed_samples.append({
                "id": sample_id,
                "document_id": normalize_document_id(sample_id),
                "degradation_level": level,
                "is_seen_company": is_seen,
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

        # RDI divides by clean-image F1, so it is only interpretable while the clean level
        # is actually the model's best. A model that scores higher on degraded images than
        # on pristine ones (memorised prior instead of reading) inflates RDI past 100% --
        # that is a broken denominator, not robustness. Flag it rather than let it pass.
        degraded_f1s = [f1_by_level[l] for l in self.DEGRADATION_LEVELS
                        if l != "L0" and metrics_by_level.get(l, {}).get("count", 0) > 0]
        clean_f1 = f1_by_level.get("L0", 0.0)
        rdi_denominator_valid = bool(degraded_f1s) and clean_f1 >= max(degraded_f1s)

        # Compute Robustness Degradation Indices
        rdi_f1 = calculate_rdi(f1_by_level, base_level="L0")
        rdi_anls = calculate_rdi(anls_by_level, base_level="L0")
        rdi_ted = calculate_rdi(ted_by_level, base_level="L0")
        rdi_l3_ci = compute_bootstrap_rdi_ci(
            [r for lvl_list in level_records.values() for r in lvl_list],
            level_clean="L0",
            level_degraded="L3"
        )

        # Seen vs Unseen Company Breakdown
        seen_unseen_analysis = {}
        if seen_companies is not None:
            all_records = [r for lvl_list in level_records.values() for r in lvl_list]
            seen_recs = [r for r in all_records if r["is_seen_company"] is True]
            unseen_recs = [r for r in all_records if r["is_seen_company"] is False]

            def _calc_subset_summary(sub_recs: List[Dict[str, Any]]) -> Dict[str, Any]:
                """Per-subset summary, delegating the ratio to the one RDI implementation.

                This used to compute `f1_l3 / f1_l0 * 100` inline, which made it a second
                implementation of the headline metric that disagreed with the first: on a
                zero denominator it returned 0.0 where metrics.calculate_rdi returned
                100.0, so the same degenerate model was "completely fragile" in one part
                of the report and "perfectly robust" in another.

                It also reported the ratio with no validity flag at all. Run 3's full
                method shows rdi_l3 = 100.0 for seen companies and run 2 shows 104.6 --
                a model scoring better on deformed scans than on pristine ones -- printed
                as bare numbers while the top-level summary marked the very same quantity
                non-interpretable.
                """
                if not sub_recs:
                    return {"count": 0, "macro_entity_f1": 0.0, "f1_l0": 0.0,
                            "f1_l3": 0.0, "rdi_l3": 0.0, "rdi_denominator_valid": False}
                f1_mean = sum(r["entity_f1"] for r in sub_recs) / len(sub_recs)

                by_level: Dict[str, float] = {}
                for level in sorted({r["degradation_level"] for r in sub_recs}):
                    vals = [r["entity_f1"] for r in sub_recs
                            if r["degradation_level"] == level]
                    by_level[level] = sum(vals) / len(vals)

                subset_rdi = calculate_rdi(by_level, base_level="L0")
                f1_l0 = by_level.get("L0", 0.0)
                degraded = [v for k, v in by_level.items() if k != "L0"]
                # same interpretability test the overall summary applies
                valid = bool(subset_rdi["denominator_valid"]) and bool(degraded) \
                    and f1_l0 >= max(degraded)
                return {
                    "count": len(sub_recs),
                    "macro_entity_f1": float(f1_mean),
                    "f1_l0": float(f1_l0),
                    "f1_l3": float(by_level.get("L3", 0.0)),
                    "rdi_l3": float(subset_rdi["rdi_l3"]),
                    "rdi_denominator_valid": valid
                }

            seen_unseen_analysis = {
                "seen_companies_summary": _calc_subset_summary(seen_recs),
                "unseen_companies_summary": _calc_subset_summary(unseen_recs)
            }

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
                # calculate_rdi always supplies these keys; the fallbacks used to be
                # 100.0, which would have reported perfect robustness if the key ever
                # went missing. Zero at least fails visibly.
                "rdi_l3_f1": rdi_f1.get("rdi_l3", 0.0),
                "rdi_denominator_valid": rdi_denominator_valid,
                "rdi_warning": (
                    "" if rdi_denominator_valid else
                    f"RDI is NOT interpretable: clean F1 (L0={clean_f1:.3f}) is below the best "
                    f"degraded level ({max(degraded_f1s):.3f}) -- the model reads degraded "
                    f"images better than pristine ones. Report absolute per-level F1 instead."
                ),
                "rdi_l3_bootstrap_ci_95": [rdi_l3_ci["ci_lower_95"], rdi_l3_ci["ci_upper_95"]],
                "rdi_in_distribution_f1": rdi_f1.get("in_distribution_mean_rdi", 0.0),
                "rdi_out_of_distribution_f1": rdi_f1.get("out_of_distribution_mean_rdi", 0.0),
                "mean_perturbed_rdi_f1": rdi_f1["mean_perturbed_rdi"]
            },
            "metrics_by_degradation_level": metrics_by_level,
            "rdi_analysis": {
                "f1_rdi": rdi_f1,
                "anls_rdi": rdi_anls,
                "ted_rdi": rdi_ted
            },
            "seen_unseen_analysis": seen_unseen_analysis,
            "detailed_samples": detailed_samples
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
