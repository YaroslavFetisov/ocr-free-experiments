"""
Stratified Grouped Train/Val Splitter for Document AI datasets (e.g. SROIE).
Ensures zero company leakage into validation while maintaining balanced group-size representation.
"""

import random
from collections import Counter
from typing import List, Tuple, Set
from .schemas import DocumentSample
from ..evaluation.metrics import normalize_text_value


def get_company_name(sample: DocumentSample) -> str:
    """Extracts and normalizes company name from document sample."""
    val = sample.target_json.get("company", "")
    return normalize_text_value(val)


def create_stratified_grouped_split(
    samples: List[DocumentSample],
    val_ratio: float = 0.15,
    seed: int = 42,
    giant_threshold: int = 20
) -> Tuple[List[DocumentSample], List[DocumentSample], Set[str]]:
    """
    Creates a deterministic, stratified company-disjoint split.
    - Top giant merchants (>= giant_threshold receipts) strictly remain in the training set.
    - Remaining companies are stratified into medium, small, and singleton tiers.
    - Validation set samples proportionally across tiers up to val_ratio (~15%).

    Returns:
        (train_samples, val_samples, seen_companies_set)
    """
    company_counts = Counter(get_company_name(s) for s in samples)
    
    # 1. Isolate giant merchants (must stay in train)
    giant_companies = {c for c, count in company_counts.items() if count >= giant_threshold}

    rng = random.Random(seed)
    other_companies = [c for c in company_counts.keys() if c not in giant_companies]
    rng.shuffle(other_companies)

    # 2. Stratify non-giant companies into size tiers
    tier_medium = [c for c in other_companies if company_counts[c] >= 3]
    tier_small = [c for c in other_companies if company_counts[c] == 2]
    tier_singleton = [c for c in other_companies if company_counts[c] == 1]

    target_val_count = int(len(samples) * val_ratio)
    tier_target = max(1, target_val_count // 3)

    val_companies: Set[str] = set()

    for tier in [tier_medium, tier_small, tier_singleton]:
        rng.shuffle(tier)
        tier_accum = 0
        for c in tier:
            count = company_counts[c]
            if tier_accum + count <= tier_target or tier_accum == 0:
                val_companies.add(c)
                tier_accum += count

    train_samples = [s for s in samples if get_company_name(s) not in val_companies]
    val_samples = [s for s in samples if get_company_name(s) in val_companies]
    seen_companies = {get_company_name(s) for s in train_samples}

    return train_samples, val_samples, seen_companies


def compute_company_balanced_weights(
    samples: List[DocumentSample],
    alpha: float = 0.5
) -> List[float]:
    """
    Per-sample sampling weights that flatten the merchant-frequency prior.

    SROIE is dominated by a handful of chains: the 7 most frequent companies account for
    44% of the training receipts. A model trained on that distribution learns to emit a
    frequent training merchant whenever the image is hard to read, rather than reading it.

    weight(i) = 1 / count(company(i)) ** alpha
      alpha=0.0  -> unchanged (natural frequency)
      alpha=0.5  -> square-root damping, the usual compromise
      alpha=1.0  -> fully balanced, every company equally likely

    Intended for torch.utils.data.WeightedRandomSampler, which keeps the epoch length
    unchanged instead of discarding the surplus receipts of the large merchants.
    """
    if not 0.0 <= alpha <= 1.0:
        raise ValueError(f"alpha must lie in [0, 1], got {alpha}")

    counts = Counter(get_company_name(s) for s in samples)
    return [1.0 / (counts[get_company_name(s)] ** alpha) for s in samples]
