"""
Evaluation Metrics Suite for OCR-Free Document AI.
Implements:
1. Entity F1-Score (Exact & Normalized Soft Match)
2. Tree Edit Distance (TED) Score via Zhang-Shasha algorithm (zss)
3. Average Normalized Levenshtein Similarity (ANLS) with threshold tau
4. Robustness Degradation Index (RDI) across degradation levels L0-L5
5. Robust JSON Parser with json_repair for truncated/corrupted LLM outputs
"""

import re
import json
from typing import Dict, Any, List, Tuple, Optional, Union
import rapidfuzz.distance.Levenshtein as Levenshtein
import json_repair

try:
    import zss
    _ZSS_AVAILABLE = True
except ImportError:
    _ZSS_AVAILABLE = False


def extract_json_from_response(raw_text: str) -> Dict[str, Any]:
    """
    Extracts and repairs JSON object from LLM/VLM generation text.
    Handles Markdown code blocks, leading/trailing conversational text,
    unclosed brackets, and syntax defects using json_repair.
    """
    if not isinstance(raw_text, str):
        return {}

    cleaned = raw_text.strip()

    # 1. Try direct parsing
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except (json.JSONDecodeError, ValueError, TypeError):
        pass

    # 2. Extract from markdown codeblock if present
    code_block_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, re.DOTALL)
    if code_block_match:
        json_candidate = code_block_match.group(1)
        try:
            parsed = json.loads(json_candidate)
            if isinstance(parsed, dict):
                return parsed
        except (json.JSONDecodeError, ValueError, TypeError):
            cleaned = json_candidate

    # 3. Find outermost curly braces
    first_brace = cleaned.find("{")
    last_brace = cleaned.rfind("}")
    if first_brace != -1:
        if last_brace != -1 and last_brace > first_brace:
            json_slice = cleaned[first_brace:last_brace + 1]
        else:
            json_slice = cleaned[first_brace:]
        cleaned = json_slice

    # 4. Use json_repair for robust parsing of damaged/truncated JSON
    try:
        repaired = json_repair.loads(cleaned)
        if isinstance(repaired, dict):
            return repaired
        elif isinstance(repaired, list) and len(repaired) > 0 and isinstance(repaired[0], dict):
            return repaired[0]
    except (json.JSONDecodeError, ValueError, TypeError, AttributeError):
        pass


    return {}


def normalize_text_value(val: Any) -> str:
    """
    Normalizes string for evaluation matching via domain-specific deterministic receipt text normalization:
    - lowercased, trimmed whitespace
    - cleans currency signs ($, RM, MYR, €, £)
    - standardizes decimal commas to dots in numbers (e.g. 193,00 -> 193.00)
    - standardizes punctuation and abbreviation dots (e.g. SDN. BHD. -> sdn bhd)
    - removes non-alphanumeric noise while preserving date slashes and number decimals
    """

    if val is None:
        return ""
    text = str(val).lower().strip()
    # Strip currency identifiers
    text = re.sub(r"^(?:rm|myr|\$|€|£)\s*", "", text)
    text = re.sub(r"\s*(?:rm|myr|\$|€|£)$", "", text)
    # Standardize numbers with decimal comma e.g. 193,00 -> 193.00
    if re.match(r"^\d+,\d{1,2}$", text):
        text = text.replace(",", ".")
    # Normalize common abbreviations
    text = text.replace("sdn. bhd.", "sdn bhd").replace("sdn.bhd.", "sdn bhd").replace("sdn.bhd", "sdn bhd")
    text = text.replace("co.", "co").replace("no.", "no")
    # Replace non-alphanumeric noise except date slashes/hyphens and decimal dots with space
    text = re.sub(r"[^\w\s\./\-]", " ", text)
    # Remove dots that are not decimal separators in numbers
    text = re.sub(r"(?<!\d)\.|\.(?!\d)", " ", text)
    # Standardize whitespace
    text = re.sub(r"\s+", " ", text)
    return text.strip(" .,;:-")




def calculate_entity_f1(
    pred_json: Dict[str, Any],
    gt_json: Dict[str, Any],
    exact_match: bool = False
) -> Dict[str, float]:
    """
    Computes Precision, Recall, and F1-Score for key-value entity extraction.
    - exact_match=True: exact string comparison
    - exact_match=False: normalized soft comparison (case-insensitive, trimmed whitespace)
    """
    if not gt_json and not pred_json:
        return {"precision": 1.0, "recall": 1.0, "f1": 1.0}
    if not gt_json:
        return {"precision": 0.0, "recall": 1.0, "f1": 0.0}
    if not pred_json:
        return {"precision": 1.0, "recall": 0.0, "f1": 0.0}

    true_positives = 0
    gt_keys = set(gt_json.keys())
    pred_keys = set(pred_json.keys())

    for k in gt_keys:
        if k in pred_keys:
            gt_val = str(gt_json[k]) if exact_match else normalize_text_value(gt_json[k])
            pred_val = str(pred_json[k]) if exact_match else normalize_text_value(pred_json[k])
            if gt_val == pred_val and gt_val != "":
                true_positives += 1

    total_pred = len(pred_keys)
    total_gt = len(gt_keys)

    precision = true_positives / total_pred if total_pred > 0 else 0.0
    recall = true_positives / total_gt if total_gt > 0 else 0.0
    f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0

    return {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1)
    }


def calculate_anls(
    pred_json: Dict[str, Any],
    gt_json: Dict[str, Any],
    tau: float = 0.5
) -> float:
    """
    Calculates Average Normalized Levenshtein Similarity (ANLS).
    For each ground truth field:
      NL = Levenshtein_distance(pred, gt) / max(len(pred), len(gt))
      Similarity = 1.0 - NL if NL <= tau else 0.0
    Returns average similarity in range [0.0, 1.0].
    """
    if not gt_json and not pred_json:
        return 1.0
    if not gt_json:
        return 0.0

    scores = []
    for key, gt_val_raw in gt_json.items():
        gt_val = normalize_text_value(gt_val_raw)
        pred_val = normalize_text_value(pred_json.get(key, ""))

        if not gt_val and not pred_val:
            scores.append(1.0)
            continue
        if not gt_val or not pred_val:
            scores.append(0.0)
            continue

        dist = Levenshtein.distance(pred_val, gt_val)
        max_len = max(len(pred_val), len(gt_val))
        norm_dist = dist / max_len if max_len > 0 else 0.0

        if norm_dist <= tau:
            scores.append(1.0 - norm_dist)
        else:
            scores.append(0.0)

    return float(sum(scores) / len(scores)) if scores else 0.0


class _ZssNode:
    """Lightweight tree node for Zhang-Shasha Tree Edit Distance computation."""
    def __init__(self, label: str):
        self.label = label
        self.children: List["_ZssNode"] = []

    def add_child(self, node: "_ZssNode") -> "_ZssNode":
        self.children.append(node)
        return self

    def size(self) -> int:
        return 1 + sum(child.size() for child in self.children)


def _json_to_zss_tree(data: Any, label: str = "root") -> _ZssNode:
    """Recursively converts dict/list/scalar into a ZssNode tree."""
    node = _ZssNode(label)
    if isinstance(data, dict):
        for k, v in sorted(data.items(), key=lambda x: str(x[0])):
            child = _json_to_zss_tree(v, label=str(k))
            node.add_child(child)
    elif isinstance(data, list):
        for idx, item in enumerate(data):
            child = _json_to_zss_tree(item, label=f"item_{idx}")
            node.add_child(child)
    else:
        val_str = normalize_text_value(data)
        node.add_child(_ZssNode(val_str))
    return node


def calculate_ted(
    pred_json: Dict[str, Any],
    gt_json: Dict[str, Any]
) -> float:
    """
    Computes Normalized Tree Edit Distance (TED) Score:
    TED_Score = 1.0 - (TreeEditDistance(T_pred, T_gt) / max(|T_pred|, |T_gt|))
    Returns score in [0.0, 1.0], where 1.0 is exact structural and textual match.
    """
    if not gt_json and not pred_json:
        return 1.0

    tree_pred = _json_to_zss_tree(pred_json, label="root")
    tree_gt = _json_to_zss_tree(gt_json, label="root")

    size_pred = tree_pred.size()
    size_gt = tree_gt.size()
    max_size = max(size_pred, size_gt)

    if max_size <= 1:
        return 1.0 if pred_json == gt_json else 0.0

    if _ZSS_AVAILABLE:
        try:
            dist = zss.simple_distance(
                tree_pred,
                tree_gt,
                get_children=lambda n: n.children,
                get_label=lambda n: n.label,
                label_dist=lambda a, b: 0 if a == b else 1
            )
            score = 1.0 - (dist / max_size)
            return float(max(0.0, min(1.0, score)))
        except Exception:
            pass

    # Fallback structural matching when ZSS distance algorithm is unavailable
    pred_keys = set(pred_json.keys()) if isinstance(pred_json, dict) else set()
    gt_keys = set(gt_json.keys()) if isinstance(gt_json, dict) else set()
    if not gt_keys and not pred_keys:
        return 1.0
    common = pred_keys.intersection(gt_keys)
    jaccard = len(common) / len(pred_keys.union(gt_keys)) if pred_keys.union(gt_keys) else 0.0
    val_acc = sum(1.0 for k in common if normalize_text_value(pred_json.get(k)) == normalize_text_value(gt_json.get(k))) / len(gt_keys) if gt_keys else 0.0
    return float((jaccard + val_acc) / 2.0)


def calculate_rdi(
    metric_by_level: Dict[str, float],
    base_level: str = "L0"
) -> Dict[str, Any]:
    """
    Computes Robustness Degradation Index (RDI) for a given metric across levels L0-L5.
    RDI(Lk) = (Metric(Lk) / Metric(L0)) * 100%
    Relative_Drop(Lk) = ((Metric(L0) - Metric(Lk)) / Metric(L0)) * 100%
    """
    base_val = metric_by_level.get(base_level, 0.0)
    # RDI is a ratio, so it means nothing without a positive denominator. The flag
    # travels with the numbers because the numbers alone cannot express "undefined".
    denominator_valid = base_val > 0.0

    rdi_by_level: Dict[str, float] = {}
    drop_by_level: Dict[str, float] = {}

    for level, val in metric_by_level.items():
        if denominator_valid:
            rdi_by_level[level] = float((val / base_val) * 100.0)
            drop_by_level[level] = float(((base_val - val) / base_val) * 100.0)
        else:
            # Zero, not 100. The previous branch returned 100.0 whenever the metric was
            # zero at every level, so a model that produced nothing at all scored as
            # perfectly robust -- the single most flattering number in the report went
            # to the worst possible behaviour. Read denominator_valid before reading
            # any of these.
            rdi_by_level[level] = 0.0
            drop_by_level[level] = 0.0

    # Absent levels yield 0.0, not 100.0. Every one of these fallbacks used to be
    # 100.0, so an aggregate computed over no levels at all -- because they were
    # missing from the input -- reported perfect robustness. Absence of evidence was
    # being reported as the best possible evidence.
    def _mean(levels):
        return sum(rdi_by_level[l] for l in levels) / len(levels) if levels else 0.0

    perturbed_levels = [l for l in metric_by_level.keys() if l != base_level]
    mean_rdi = _mean(perturbed_levels)
    in_dist_rdi = _mean([l for l in ["L1", "L2", "L3"] if l in rdi_by_level])
    ood_rdi = _mean([l for l in ["L4", "L5"] if l in rdi_by_level])

    return {
        "base_level": base_level,
        "base_value": base_val,
        "denominator_valid": denominator_valid,
        "rdi_by_level": rdi_by_level,
        "relative_drop_by_level": drop_by_level,
        "rdi_l3": float(rdi_by_level.get("L3", 0.0)),
        "in_distribution_mean_rdi": float(in_dist_rdi),
        "out_of_distribution_mean_rdi": float(ood_rdi),
        "mean_perturbed_rdi": float(mean_rdi)
    }


def compute_document_sample_metrics(
    pred_json: Dict[str, Any],
    gt_json: Dict[str, Any]
) -> Dict[str, float]:
    """
    Computes unified metric score package (Entity F1, ANLS, TED) for a single document sample.
    """
    f1_res = calculate_entity_f1(pred_json, gt_json, exact_match=False)
    f1_exact_res = calculate_entity_f1(pred_json, gt_json, exact_match=True)
    anls_val = calculate_anls(pred_json, gt_json, tau=0.5)
    ted_val = calculate_ted(pred_json, gt_json)

    return {
        "entity_f1": f1_res["f1"],
        "entity_precision": f1_res["precision"],
        "entity_recall": f1_res["recall"],
        "entity_f1_exact": f1_exact_res["f1"],
        "anls": anls_val,
        "ted_score": ted_val
    }
