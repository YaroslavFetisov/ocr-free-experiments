"""
Unit Tests for Stratified Grouped Splitter and Statistical Testing Suite.
Verifies:
1. Zero company leakage between train and validation splits.
2. Robust paired Wilcoxon signed-rank testing with signed differences.
3. Robust bootstrap confidence interval calculation with ID-based pairing.
4. Fail-safe handling of missing sample IDs and non-monotonic drops.
"""

import pytest
import numpy as np
from src.data.schemas import DocumentSample
from src.data.split_utils import create_stratified_grouped_split, get_company_name
from src.evaluation.statistical_testing import (
    compute_paired_wilcoxon_test,
    compute_bootstrap_rdi_ci
)


class TestSplitUtils:
    def test_stratified_grouped_split_zero_leakage(self):
        # Create mock document samples across multiple company tiers
        samples = []
        # Giant merchant (25 receipts)
        for i in range(25):
            samples.append(DocumentSample(id=f"g_{i}", image_path="p.png", target_json={"company": "Giant Supermarket SDN BHD"}))
        # Medium merchants (5 receipts each)
        for c_idx in range(4):
            for i in range(5):
                samples.append(DocumentSample(id=f"m_{c_idx}_{i}", image_path="p.png", target_json={"company": f"Medium Shop {c_idx}"}))
        # Small merchants (2 receipts each)
        for c_idx in range(6):
            for i in range(2):
                samples.append(DocumentSample(id=f"s_{c_idx}_{i}", image_path="p.png", target_json={"company": f"Small Shop {c_idx}"}))
        # Singletons (1 receipt each)
        for c_idx in range(10):
            samples.append(DocumentSample(id=f"sin_{c_idx}", image_path="p.png", target_json={"company": f"Singleton Shop {c_idx}"}))

        total = len(samples) # 25 + 20 + 12 + 10 = 67
        train_s, val_s, seen = create_stratified_grouped_split(samples, val_ratio=0.15, seed=42, giant_threshold=20)

        assert len(train_s) + len(val_s) == total
        assert len(val_s) > 0
        assert len(train_s) > len(val_s)

        train_companies = {get_company_name(s) for s in train_s}
        val_companies = {get_company_name(s) for s in val_s}

        # Zero leakage check
        assert len(train_companies.intersection(val_companies)) == 0
        # Giant merchant must strictly be in train
        assert "giant supermarket sdn bhd" in train_companies
        assert "giant supermarket sdn bhd" not in val_companies


class TestStatisticalTesting:
    def test_bootstrap_rdi_ci_paired_and_bounds(self):
        records = []
        for i in range(50):
            # clean L0 with variance
            f1_clean = 0.70 + (i % 5) * 0.05
            # degraded L3
            f1_deg = 0.50 + (i % 5) * 0.04
            records.append({"sample_id": f"doc_{i}", "degradation_level": "L0", "entity_f1": f1_clean})
            records.append({"sample_id": f"doc_{i}", "degradation_level": "L3", "entity_f1": f1_deg})

        ci_res = compute_bootstrap_rdi_ci(records, level_clean="L0", level_degraded="L3", n_bootstrap=500, seed=42)
        assert "rdi_mean" in ci_res
        assert "ci_lower_95" in ci_res
        assert "ci_upper_95" in ci_res
        assert 60.0 <= ci_res["rdi_mean"] <= 85.0
        assert ci_res["ci_lower_95"] <= ci_res["rdi_mean"] <= ci_res["ci_upper_95"]

    def test_bootstrap_rdi_ci_mismatched_counts_no_index_error(self):
        # 10 clean records, but only 7 degraded records
        records = []
        for i in range(10):
            records.append({"sample_id": f"doc_{i}", "degradation_level": "L0", "entity_f1": 0.80})
        for i in range(7):
            records.append({"sample_id": f"doc_{i}", "degradation_level": "L3", "entity_f1": 0.60})

        # Must pair by ID without throwing IndexError
        ci_res = compute_bootstrap_rdi_ci(records, level_clean="L0", level_degraded="L3", n_bootstrap=200, seed=42)
        assert ci_res["rdi_mean"] > 0.0

    def test_paired_wilcoxon_signed_drop_and_negative_drops(self):
        # Baseline drops from 0.80 to 0.20 (drop = +0.60)
        # Method improves/maintains from 0.20 to 0.70 (drop = -0.50, negative drop due to visual noise breaking shortcut)
        baseline_records = []
        method_records = []
        for i in range(30):
            baseline_records.append({"sample_id": f"doc_{i}", "degradation_level": "L0", "entity_f1": 0.80})
            baseline_records.append({"sample_id": f"doc_{i}", "degradation_level": "L3", "entity_f1": 0.20})

            method_records.append({"sample_id": f"doc_{i}", "degradation_level": "L0", "entity_f1": 0.20})
            method_records.append({"sample_id": f"doc_{i}", "degradation_level": "L3", "entity_f1": 0.70})

        res = compute_paired_wilcoxon_test(baseline_records, method_records, level_clean="L0", level_degraded="L3")
        assert res["n_paired_total"] == 30
        assert res["effective_n"] == 30
        assert res["n_ties"] == 0
        assert res["mean_baseline_drop"] == pytest.approx(0.60, abs=1e-3)
        assert res["mean_method_drop"] == pytest.approx(-0.50, abs=1e-3)
        assert res["drop_reduction"] == pytest.approx(1.10, abs=1e-3)
        assert res["significant_at_01"] is True
        assert res["p_value"] < 0.001

    def test_paired_wilcoxon_identical_models_with_ties(self):
        records = []
        for i in range(20):
            records.append({"sample_id": f"doc_{i}", "degradation_level": "L0", "entity_f1": 0.70})
            records.append({"sample_id": f"doc_{i}", "degradation_level": "L3", "entity_f1": 0.50})

        res = compute_paired_wilcoxon_test(records, records, level_clean="L0", level_degraded="L3")
        assert res["n_paired_total"] == 20
        assert res["n_ties"] == 20
        assert res["effective_n"] == 0
        assert res["drop_reduction"] == 0.0
        assert res["p_value"] == 1.0
        assert res["significant_at_01"] is False

    def test_paired_wilcoxon_nested_evaluator_schema_compatibility(self):
        # DocumentEvaluator detailed_samples schema: {"id": ..., "metrics": {"entity_f1": ...}}
        b_detailed = []
        m_detailed = []
        for i in range(25):
            b_detailed.append({"id": f"rec_{i}", "degradation_level": "L0", "metrics": {"entity_f1": 0.85}})
            b_detailed.append({"id": f"rec_{i}", "degradation_level": "L3", "metrics": {"entity_f1": 0.35}})

            m_detailed.append({"id": f"rec_{i}", "degradation_level": "L0", "metrics": {"entity_f1": 0.85}})
            m_detailed.append({"id": f"rec_{i}", "degradation_level": "L3", "metrics": {"entity_f1": 0.75}})

        res = compute_paired_wilcoxon_test(b_detailed, m_detailed, level_clean="L0", level_degraded="L3")
        assert res["n_paired_total"] == 25
        assert res["effective_n"] == 25
        assert res["mean_baseline_drop"] == pytest.approx(0.50, abs=1e-3)
        assert res["mean_method_drop"] == pytest.approx(0.10, abs=1e-3)
        assert res["drop_reduction"] == pytest.approx(0.40, abs=1e-3)
        assert res["significant_at_01"] is True
