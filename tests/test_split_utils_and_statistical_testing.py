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
from src.data.split_utils import (
    create_stratified_grouped_split,
    get_company_name,
    compute_company_balanced_weights
)
from src.evaluation.statistical_testing import (
    compute_paired_wilcoxon_test,
    compute_bootstrap_rdi_ci,
    normalize_document_id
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


class TestRealBenchmarkIdSchema:
    """The benchmark emits ids of the form '<doc>_L<k>', so L0 and L3 ids are disjoint.
    Paired tests must key on the document, or they silently degenerate to n=0 / p=1.0."""

    @staticmethod
    def _records(f1_clean, f1_deg, n=40):
        recs = []
        for i in range(n):
            recs.append({"sample_id": f"sroie_test_{i:04d}_L0",
                         "degradation_level": "L0", "entity_f1": f1_clean})
            recs.append({"sample_id": f"sroie_test_{i:04d}_L3",
                         "degradation_level": "L3", "entity_f1": f1_deg})
        return recs

    def test_normalize_document_id_strips_level_suffix(self):
        assert normalize_document_id("sroie_test_0000_L3") == "sroie_test_0000"
        assert normalize_document_id("sroie_test_0012_L0") == "sroie_test_0012"
        # ids without a level suffix must pass through untouched
        assert normalize_document_id("doc_7") == "doc_7"
        assert normalize_document_id("") == ""

    def test_wilcoxon_pairs_across_levels_with_suffixed_ids(self):
        baseline = self._records(0.80, 0.20)   # drop +0.60
        method = self._records(0.80, 0.65)     # drop +0.15
        res = compute_paired_wilcoxon_test(baseline, method)
        assert res["n_paired_total"] == 40, "level suffix broke document pairing"
        assert res["effective_n"] == 40
        assert res["drop_reduction"] == pytest.approx(0.45, abs=1e-6)
        assert res["p_value"] < 0.01

    def test_bootstrap_pairs_across_levels_with_suffixed_ids(self):
        res = compute_bootstrap_rdi_ci(self._records(0.80, 0.40), n_bootstrap=200)
        assert res["rdi_mean"] == pytest.approx(50.0, abs=1e-6)
        assert res["ci_lower_95"] > 0.0


class TestCompanyBalancedWeights:
    """The 7 largest SROIE merchants hold ~44% of the training receipts, which teaches the
    model to emit a frequent training merchant instead of reading the image."""

    @staticmethod
    def _samples():
        out = []
        for i in range(40):
            out.append(DocumentSample(id=f"big_{i}", image_path="p.png",
                                      target_json={"company": "Giant Chain SDN BHD"}))
        for i in range(10):
            out.append(DocumentSample(id=f"sml_{i}", image_path="p.png",
                                      target_json={"company": f"Small Shop {i}"}))
        return out

    def test_alpha_zero_leaves_natural_frequency(self):
        s = self._samples()
        w = compute_company_balanced_weights(s, alpha=0.0)
        assert all(x == pytest.approx(1.0) for x in w)

    def test_alpha_one_equalises_companies(self):
        s = self._samples()
        w = compute_company_balanced_weights(s, alpha=1.0)
        big = sum(x for x, d in zip(w, s) if get_company_name(d).startswith("giant"))
        one = sum(x for x, d in zip(w, s) if get_company_name(d) == "small shop 0")
        # the 40-receipt chain must carry the same total mass as any single-receipt shop
        assert big == pytest.approx(one, rel=1e-9)

    def test_alpha_half_damps_without_erasing(self):
        s = self._samples()
        w = compute_company_balanced_weights(s, alpha=0.5)
        total = sum(w)
        big_share = sum(x for x, d in zip(w, s) if get_company_name(d).startswith("giant")) / total
        natural = 40 / 50
        assert big_share < natural, "sqrt damping must reduce the dominant merchant's share"
        assert big_share > 1 / 11, "sqrt damping must not flatten it to fully balanced"

    def test_rejects_alpha_outside_unit_interval(self):
        with pytest.raises(ValueError):
            compute_company_balanced_weights(self._samples(), alpha=1.5)


class TestReadingPrefilter:
    """The prefilter must reach training the same way it reaches evaluation, or the models
    would be trained on sharp scans and scored on softened ones."""

    @staticmethod
    def _sample():
        from PIL import Image
        return [DocumentSample(id="d0", image=Image.new("RGB", (120, 240), "white"),
                               target_json={"company": "Shop", "date": "01/01/2019",
                                            "address": "Addr", "total": "1.00"})]

    def test_prefilter_is_on_by_default(self):
        from src.data.dataset import MultimodalDocumentDataset
        assert MultimodalDocumentDataset(self._sample()).apply_prefilter is True

    def test_prefilter_softens_the_image(self):
        import numpy as np
        from PIL import Image
        from src.augmentations.degradations import apply_reading_prefilter
        rng = np.random.RandomState(0)
        # hard-edged binary text is exactly what defeats the vision encoder
        arr = (rng.rand(120, 240, 3) > 0.5).astype(np.uint8) * 255
        src = Image.fromarray(arr)
        out = apply_reading_prefilter(src, sigma=1.0)
        assert out.size == src.size
        assert np.asarray(out).std() < np.asarray(src).std()

    def test_prefilter_is_deterministic(self):
        import numpy as np
        from PIL import Image
        from src.augmentations.degradations import apply_reading_prefilter
        src = Image.fromarray((np.random.RandomState(1).rand(60, 60, 3) * 255).astype("uint8"))
        a = np.asarray(apply_reading_prefilter(src))
        b = np.asarray(apply_reading_prefilter(src))
        assert np.array_equal(a, b), "preprocessing must not sample randomness"

    def test_exposure_normalization_brightens_dark_scans(self):
        import numpy as np
        from src.augmentations.degradations import normalize_exposure
        # an L4-like scan: mean luminance around 130 instead of 230
        rng = np.random.RandomState(3)
        dark = np.clip(rng.normal(130, 25, (80, 160, 3)), 0, 255).astype("uint8")
        out = normalize_exposure(dark)
        before = dark.mean()
        after = out.mean()
        assert after > before + 40, f"under-exposed scan not lifted: {before:.0f} -> {after:.0f}"
        assert out.dtype == dark.dtype and out.shape == dark.shape

    def test_exposure_normalization_leaves_well_exposed_scans_alone(self):
        import numpy as np
        from src.augmentations.degradations import normalize_exposure
        # L0-L3 sit around 230; the correction must never darken them
        rng = np.random.RandomState(4)
        bright = np.clip(rng.normal(230, 15, (80, 160, 3)), 0, 255).astype("uint8")
        out = normalize_exposure(bright)
        assert np.array_equal(out, bright), "correction must be a no-op above the target"

    def test_exposure_normalization_never_darkens(self):
        import numpy as np
        from src.augmentations.degradations import normalize_exposure
        rng = np.random.RandomState(5)
        for mean in (60, 100, 150, 200, 209, 240):
            img = np.clip(rng.normal(mean, 20, (40, 40, 3)), 0, 255).astype("uint8")
            out = normalize_exposure(img)
            assert out.mean() >= img.mean() - 1e-6, f"darkened an image at mean {mean}"

    def test_prefilter_can_disable_exposure_normalization(self):
        import numpy as np
        from PIL import Image
        from src.augmentations.degradations import apply_reading_prefilter
        rng = np.random.RandomState(6)
        dark = Image.fromarray(
            np.clip(rng.normal(120, 20, (60, 120, 3)), 0, 255).astype("uint8"))
        lifted = np.asarray(apply_reading_prefilter(dark, normalize_luminance=True))
        plain = np.asarray(apply_reading_prefilter(dark, normalize_luminance=False))
        assert lifted.mean() > plain.mean() + 40

    # --- the sharpness branch -------------------------------------------------
    # The prefilter used to blur unconditionally, which on motion-blurred scans
    # softened an image that was already destroyed by softening. It now measures
    # the image and picks a direction. SHARPNESS_FLOOR comes from validation-split
    # image statistics, never from test scores.

    @staticmethod
    def _blurred_text(shape=(120, 240)):
        """A page of text smeared past legibility, as L2 produces."""
        import numpy as np
        import cv2
        rng = np.random.RandomState(0)
        arr = (rng.rand(*shape, 3) > 0.5).astype(np.uint8) * 255
        return cv2.GaussianBlur(arr, (0, 0), 6.0)

    def test_blur_destroyed_images_are_sharpened_not_blurred_further(self):
        from src.augmentations.degradations import (
            apply_reading_prefilter, measure_sharpness, SHARPNESS_FLOOR)
        src = self._blurred_text()
        assert measure_sharpness(src) < SHARPNESS_FLOOR, "fixture is not blurred enough"
        out = apply_reading_prefilter(src, adaptive=True)
        assert measure_sharpness(out) > measure_sharpness(src)

    def test_sharp_images_still_take_the_blur_branch(self):
        import numpy as np
        from src.augmentations.degradations import (
            apply_reading_prefilter, measure_sharpness, SHARPNESS_FLOOR)
        rng = np.random.RandomState(0)
        src = (rng.rand(120, 240, 3) > 0.5).astype(np.uint8) * 255
        assert measure_sharpness(src) > SHARPNESS_FLOOR
        out = apply_reading_prefilter(src, adaptive=True)
        assert np.asarray(out).std() < np.asarray(src).std()

    def test_adaptive_can_be_pinned_off_for_reproducing_old_records(self):
        """The two ablation runners depend on this to stay faithful records."""
        import numpy as np
        from src.augmentations.degradations import apply_reading_prefilter, measure_sharpness
        src = self._blurred_text()
        pinned = apply_reading_prefilter(src, adaptive=False)
        assert measure_sharpness(pinned) < measure_sharpness(src)

    def test_sharpness_branch_is_deterministic(self):
        import numpy as np
        from src.augmentations.degradations import apply_reading_prefilter
        src = self._blurred_text()
        a = np.asarray(apply_reading_prefilter(src, adaptive=True))
        b = np.asarray(apply_reading_prefilter(src, adaptive=True))
        assert np.array_equal(a, b)
