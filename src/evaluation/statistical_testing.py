"""
Statistical Significance and Robustness Analysis Suite for Document AI.
Implements:
1. Paired Wilcoxon Signed-Rank Test on per-document degradation drops:
   Drop(i) = F1(L0, i) - F1(L3, i)
2. Paired Bootstrap 95% Confidence Intervals for aggregate RDI_L3.
3. Comparative statistical testing across benchmark ablation models.
"""

import re
import numpy as np
from typing import Dict, List, Any, Optional, Tuple, Union
from scipy.stats import wilcoxon


_LEVEL_SUFFIX_RE = re.compile(r"_L\d+$")


def normalize_document_id(raw_id: Any) -> str:
    """
    Strips the degradation-level suffix from a benchmark record id so that the same
    physical document pairs across levels.

    The benchmark emits ids of the form '<doc>_L<k>' (e.g. 'sroie_test_0000_L3'), which
    makes L0 and L3 ids disjoint. Paired tests must key on the document, not on the
    (document, level) pair, otherwise the intersection is empty and every test silently
    degenerates to n=0 / p=1.0.
    """
    return _LEVEL_SUFFIX_RE.sub("", str(raw_id or ""))



def compute_paired_wilcoxon_test(
    baseline_records: List[Dict[str, Any]],
    method_records: List[Dict[str, Any]],
    level_clean: str = "L0",
    level_degraded: str = "L3"
) -> Dict[str, Any]:
    """
    Computes paired Wilcoxon signed-rank test comparing degradation drop:
    Drop_model(i) = F1_model(L0, i) - F1_model(Lk, i)
    Tests H1: Method suffers statistically significantly smaller degradation drop than Baseline (Drop_baseline > Drop_method).

    Note: Signed drops are preserved without artificial max(0.0, ...) clipping, ensuring
    true mathematical validity when models exhibit non-monotonic behavior.
    """
    def _extract_id(r: Dict[str, Any]) -> str:
        return normalize_document_id(r.get("document_id") or r.get("sample_id") or r.get("id") or "")

    def _extract_f1(r: Dict[str, Any]) -> float:
        if "entity_f1" in r:
            return float(r["entity_f1"])
        if "metrics" in r and "entity_f1" in r["metrics"]:
            return float(r["metrics"]["entity_f1"])
        return 0.0

    b_by_id_level = {(_extract_id(r), r.get("degradation_level")): _extract_f1(r) for r in baseline_records}
    m_by_id_level = {(_extract_id(r), r.get("degradation_level")): _extract_f1(r) for r in method_records}

    # Intersect sample IDs that exist in BOTH levels for BOTH models
    b_clean_ids = set(_extract_id(r) for r in baseline_records if r.get("degradation_level") == level_clean)
    b_deg_ids = set(_extract_id(r) for r in baseline_records if r.get("degradation_level") == level_degraded)
    m_clean_ids = set(_extract_id(r) for r in method_records if r.get("degradation_level") == level_clean)
    m_deg_ids = set(_extract_id(r) for r in method_records if r.get("degradation_level") == level_degraded)

    common_ids = sorted(list(b_clean_ids.intersection(b_deg_ids).intersection(m_clean_ids).intersection(m_deg_ids)))
    # Remove any empty string ID
    common_ids = [sid for sid in common_ids if sid]

    if not common_ids:
        return {
            "statistic": 0.0,
            "p_value": 1.0,
            "mean_baseline_drop": 0.0,
            "mean_method_drop": 0.0,
            "drop_reduction": 0.0,
            "significant_at_01": False,
            "significant_at_05": False,
            "n_paired_total": 0,
            "n_non_zero_diffs": 0,
            "n_ties": 0,
            "effective_n": 0
        }

    baseline_drops = []
    method_drops = []
    diffs = []

    for sid in common_ids:
        b_clean = b_by_id_level[(sid, level_clean)]
        b_deg = b_by_id_level[(sid, level_degraded)]
        m_clean = m_by_id_level[(sid, level_clean)]
        m_deg = m_by_id_level[(sid, level_degraded)]

        # True signed drop: positive means degraded is worse than clean, negative means degraded is better
        b_drop = b_clean - b_deg
        m_drop = m_clean - m_deg

        baseline_drops.append(b_drop)
        method_drops.append(m_drop)
        # Positive diff means baseline dropped MORE than proposed method (method retained more accuracy)
        diffs.append(b_drop - m_drop)

    diffs_arr = np.array(diffs, dtype=float)
    non_zero_diffs = diffs_arr[diffs_arr != 0]

    if len(non_zero_diffs) == 0:
        return {
            "statistic": 0.0,
            "p_value": 1.0,
            "mean_baseline_drop": float(np.mean(baseline_drops)),
            "mean_method_drop": float(np.mean(method_drops)),
            "drop_reduction": float(np.mean(baseline_drops) - np.mean(method_drops)),
            "significant_at_01": False,
            "significant_at_05": False,
            "n_paired_total": len(common_ids),
            "n_non_zero_diffs": 0,
            "n_ties": len(common_ids),
            "effective_n": 0
        }

    stat, p_val = wilcoxon(baseline_drops, method_drops, alternative="greater")

    return {
        "statistic": float(stat),
        "p_value": float(p_val),
        "mean_baseline_drop": float(np.mean(baseline_drops)),
        "mean_method_drop": float(np.mean(method_drops)),
        "drop_reduction": float(np.mean(baseline_drops) - np.mean(method_drops)),
        "significant_at_01": bool(p_val < 0.01),
        "significant_at_05": bool(p_val < 0.05),
        "n_paired_total": len(common_ids),
        "n_non_zero_diffs": int(len(non_zero_diffs)),
        "n_ties": int(len(common_ids) - len(non_zero_diffs)),
        "effective_n": int(len(non_zero_diffs))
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
    Paired strictly by sample_id to prevent misaligned or out-of-bounds indexing.
    """
    def _extract_id(r: Dict[str, Any]) -> str:
        return normalize_document_id(r.get("document_id") or r.get("sample_id") or r.get("id") or "")

    def _extract_f1(r: Dict[str, Any]) -> float:
        if "entity_f1" in r:
            return float(r["entity_f1"])
        if "metrics" in r and "entity_f1" in r["metrics"]:
            return float(r["metrics"]["entity_f1"])
        return 0.0

    b_map = {(_extract_id(r), r.get("degradation_level")): _extract_f1(r) for r in records}
    clean_ids = set(_extract_id(r) for r in records if r.get("degradation_level") == level_clean)
    deg_ids = set(_extract_id(r) for r in records if r.get("degradation_level") == level_degraded)
    common_ids = sorted(list(clean_ids.intersection(deg_ids)))
    common_ids = [sid for sid in common_ids if sid]

    if not common_ids:
        return {"rdi_mean": 0.0, "ci_lower_95": 0.0, "ci_upper_95": 0.0}

    clean_f1s = np.array([b_map[(sid, level_clean)] for sid in common_ids], dtype=float)
    deg_f1s = np.array([b_map[(sid, level_degraded)] for sid in common_ids], dtype=float)

    n_samples = len(common_ids)
    rng = np.random.RandomState(seed)
    boot_rdis = []

    for _ in range(n_bootstrap):
        idx = rng.choice(n_samples, size=n_samples, replace=True)
        m_clean = float(np.mean(clean_f1s[idx]))
        m_deg = float(np.mean(deg_f1s[idx]))
        if m_clean > 0.0:
            boot_rdis.append((m_deg / m_clean) * 100.0)

    if not boot_rdis:
        return {"rdi_mean": 0.0, "ci_lower_95": 0.0, "ci_upper_95": 0.0}

    boot_arr = np.array(boot_rdis)
    return {
        "rdi_mean": float(np.mean(boot_arr)),
        "ci_lower_95": float(np.percentile(boot_arr, 2.5)),
        "ci_upper_95": float(np.percentile(boot_arr, 97.5))
    }
