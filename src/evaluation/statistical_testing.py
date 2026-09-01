"""
Statistical Significance and Robustness Analysis Suite for Document AI.
Implements:
1. Paired Wilcoxon Signed-Rank Test on per-document degradation drops:
   Drop(i) = F1(L0, i) - F1(L3, i)
2. Bootstrap 95% Confidence Intervals for aggregate RDI_L3.
3. Seen vs. Unseen Company Performance Breakdown.
"""

import numpy as np
from typing import Dict, List, Any, Optional, Tuple
from scipy.stats import wilcoxon


def compute_paired_wilcoxon_test(
    baseline_records: List[Dict[str, Any]],
    method_records: List[Dict[str, Any]],
    level_clean: str = "L0",
    level_degraded: str = "L3"
) -> Dict[str, Any]:
    """
    Computes paired Wilcoxon signed-rank test comparing degradation drop:
    Drop_model(i) = F1_model(L0, i) - F1_model(Lk, i)
    Tests H1: Method suffers statistically significantly smaller drop than Baseline.
    """
    # Index records by (sample_id, level)
    b_by_id_level = {(r["sample_id"], r["degradation_level"]): r["entity_f1"] for r in baseline_records}
    m_by_id_level = {(r["sample_id"], r["degradation_level"]): r["entity_f1"] for r in method_records}

    common_ids = sorted(list(set(r["sample_id"] for r in baseline_records if r["degradation_level"] == level_clean).intersection(
        set(r["sample_id"] for r in method_records if r["degradation_level"] == level_clean)
    )))

    baseline_drops = []
    method_drops = []
    diffs = []

    for sid in common_ids:
        b_clean = b_by_id_level.get((sid, level_clean), 0.0)
        b_deg = b_by_id_level.get((sid, level_degraded), 0.0)
        m_clean = m_by_id_level.get((sid, level_clean), 0.0)
        m_deg = m_by_id_level.get((sid, level_degraded), 0.0)

        b_drop = max(0.0, b_clean - b_deg)
        m_drop = max(0.0, m_clean - m_deg)

        baseline_drops.append(b_drop)
        method_drops.append(m_drop)
        # Positive diff means baseline dropped MORE than proposed method (method is more robust)
        diffs.append(b_drop - m_drop)

    diffs_arr = np.array(diffs)
    # Check if there are non-zero differences
    non_zero_diffs = diffs_arr[diffs_arr != 0]

    if len(non_zero_diffs) == 0:
        return {
            "statistic": 0.0,
            "p_value": 1.0,
            "mean_baseline_drop": float(np.mean(baseline_drops)),
            "mean_method_drop": float(np.mean(method_drops)),
            "drop_reduction": float(np.mean(baseline_drops) - np.mean(method_drops)),
            "significant_at_01": False,
            "n_samples": len(common_ids)
        }

    stat, p_val = wilcoxon(baseline_drops, method_drops, alternative="greater")

    return {
        "statistic": float(stat),
        "p_value": float(p_val),
        "mean_baseline_drop": float(np.mean(baseline_drops)),
        "mean_method_drop": float(np.mean(method_drops)),
        "drop_reduction": float(np.mean(baseline_drops) - np.mean(method_drops)),
        "significant_at_01": bool(p_val < 0.01),
        "n_samples": len(common_ids)
    }


def compute_bootstrap_rdi_ci(
    records: List[Dict[str, Any]],
    level_clean: str = "L0",
    level_degraded: str = "L3",
    n_bootstrap: int = 2000,
    seed: int = 42
) -> Dict[str, float]:
    """
    Computes 95% Bootstrap Confidence Interval for aggregate RDI_L3 = (Mean_F1_L3 / Mean_F1_L0) * 100%.
    """
    rng = np.random.RandomState(seed)
    clean_f1s = np.array([r["entity_f1"] for r in records if r["degradation_level"] == level_clean])
    deg_f1s = np.array([r["entity_f1"] for r in records if r["degradation_level"] == level_degraded])

    if len(clean_f1s) == 0 or len(deg_f1s) == 0:
        return {"rdi_mean": 0.0, "ci_lower_95": 0.0, "ci_upper_95": 0.0}

    n_samples = len(clean_f1s)
    boot_rdis = []

    for _ in range(n_bootstrap):
        idx = rng.choice(n_samples, size=n_samples, replace=True)
        m_clean = np.mean(clean_f1s[idx])
        m_deg = np.mean(deg_f1s[idx])
        if m_clean > 0:
            boot_rdis.append((m_deg / m_clean) * 100.0)

    if len(boot_rdis) == 0:
        return {"rdi_mean": 0.0, "ci_lower_95": 0.0, "ci_upper_95": 0.0}

    boot_arr = np.array(boot_rdis)
    return {
        "rdi_mean": float(np.mean(boot_arr)),
        "ci_lower_95": float(np.percentile(boot_arr, 2.5)),
        "ci_upper_95": float(np.percentile(boot_arr, 97.5))
    }
