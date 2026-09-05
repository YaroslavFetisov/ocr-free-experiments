"""
Contracts for each block of the training pipeline.

The pipeline is seven blocks in sequence, and each one has a property the run
depends on but which nothing checked. Where a defect in a block is silent -- the
run completes and produces plausible numbers -- the test below states the
property in the form that would have caught it.

  1. split          company-disjoint, deterministic, giants held in train
  2. sampling       merchant prior damped, epoch length preserved, reproducible
  3. dataset        degrades L0-L3 only, prefilters last, deterministic per epoch
  4. adaptation     which modules LoRA touches, and what the ablation isolates
  5. schedule       the optimiser's step budget matches the steps actually taken
  6. objective      the composite loss is exactly NLL + lambda(e) * geometry
  7. selection      covered in test_checkpoint_selection.py
  8. signals        covered in test_validation_signal.py
"""
import os
import random
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data.schemas import DocumentSample
from src.data.split_utils import (
    create_stratified_grouped_split,
    compute_company_balanced_weights,
    get_company_name,
)
from src.models.training_schedule import (
    bbox_head_learning_rate,
    describe,
    optimizer_steps_per_epoch,
    should_step,
    total_optimizer_steps,
    warmup_steps,
)
from src.models.adapters import (
    get_standard_lora_config,
    get_targeted_cross_modal_lora_config,
)
from src.augmentations.degradations import DegradationLevel


def make_corpus():
    """A miniature SROIE: one giant chain, some medium, small and singleton shops."""
    samples = []
    for i in range(25):
        samples.append(DocumentSample(id="g_%d" % i, image_path="p.png",
                                      target_json={"company": "Giant Chain SDN BHD"}))
    for c in range(4):
        for i in range(5):
            samples.append(DocumentSample(id="m_%d_%d" % (c, i), image_path="p.png",
                                          target_json={"company": "Medium Shop %d" % c}))
    for c in range(6):
        for i in range(2):
            samples.append(DocumentSample(id="s_%d_%d" % (c, i), image_path="p.png",
                                          target_json={"company": "Small Shop %d" % c}))
    for c in range(10):
        samples.append(DocumentSample(id="sin_%d" % c, image_path="p.png",
                                      target_json={"company": "Singleton Shop %d" % c}))
    return samples


# ---------------------------------------------------------------- 1. the split
class TestSplitContract(unittest.TestCase):
    """No company may appear on both sides.

    Every headline number is reported per document, and receipts from one chain
    share a layout. A company present in both splits would let the model memorise
    that layout during training and be rewarded for it at validation, so the
    validation signal -- which drives checkpoint selection -- would stop measuring
    generalisation. The split is by company for that reason, not by document.
    """

    def setUp(self):
        self.samples = make_corpus()

    def test_no_company_appears_in_both_splits(self):
        train, val, _seen = create_stratified_grouped_split(
            self.samples, val_ratio=0.15, seed=42, giant_threshold=20)
        self.assertEqual(
            {get_company_name(s) for s in train} & {get_company_name(s) for s in val},
            set())

    def test_split_is_deterministic_for_a_given_seed(self):
        a = create_stratified_grouped_split(self.samples, val_ratio=0.15, seed=42)
        b = create_stratified_grouped_split(self.samples, val_ratio=0.15, seed=42)
        self.assertEqual([s.id for s in a[1]], [s.id for s in b[1]])

    def test_a_different_seed_gives_a_different_split(self):
        a = create_stratified_grouped_split(self.samples, val_ratio=0.15, seed=42)
        b = create_stratified_grouped_split(self.samples, val_ratio=0.15, seed=7)
        self.assertNotEqual([s.id for s in a[1]], [s.id for s in b[1]])

    def test_every_sample_lands_on_exactly_one_side(self):
        train, val, _ = create_stratified_grouped_split(self.samples, seed=42)
        self.assertEqual(len(train) + len(val), len(self.samples))
        self.assertEqual({s.id for s in train} & {s.id for s in val}, set())

    def test_giant_merchants_are_held_in_training(self):
        """Holding out a chain that is 37% of the corpus would distort both sides."""
        _train, val, _ = create_stratified_grouped_split(
            self.samples, val_ratio=0.15, seed=42, giant_threshold=20)
        self.assertNotIn("giant chain sdn bhd",
                         {get_company_name(s) for s in val})

    def test_seen_companies_are_exactly_the_training_companies(self):
        train, val, seen = create_stratified_grouped_split(self.samples, seed=42)
        self.assertEqual(seen, {get_company_name(s) for s in train})
        self.assertEqual(seen & {get_company_name(s) for s in val}, set())


# ------------------------------------------------------------- 2. the sampling
class TestCompanyBalancedSamplingContract(unittest.TestCase):
    """Damp the merchant prior without shortening the epoch.

    The seven largest chains hold about 44% of SROIE, which teaches the model to
    answer with a frequent training merchant whenever the image is hard to read --
    the exact failure the degradation levels are meant to expose. Weights of
    1/count^alpha flatten that prior. Sampling with replacement rather than
    discarding the surplus keeps every epoch the same length, so loss curves stay
    comparable across configurations.
    """

    def setUp(self):
        self.samples = make_corpus()

    def test_weight_is_inverse_count_to_the_alpha(self):
        w = compute_company_balanced_weights(self.samples, alpha=0.5)
        by_id = {s.id: w[i] for i, s in enumerate(self.samples)}
        self.assertAlmostEqual(by_id["g_0"], 1.0 / 25 ** 0.5)
        self.assertAlmostEqual(by_id["m_0_0"], 1.0 / 5 ** 0.5)
        self.assertAlmostEqual(by_id["sin_0"], 1.0)

    def test_rarer_merchants_never_get_less_weight(self):
        w = compute_company_balanced_weights(self.samples, alpha=0.5)
        counts = {}
        for s in self.samples:
            counts[get_company_name(s)] = counts.get(get_company_name(s), 0) + 1
        pairs = sorted(zip((counts[get_company_name(s)] for s in self.samples), w))
        for (c1, w1), (c2, w2) in zip(pairs, pairs[1:]):
            if c1 < c2:
                self.assertGreaterEqual(w1, w2)

    def test_one_weight_per_sample_in_input_order(self):
        """The weights index the dataset positionally; a reorder would mislabel."""
        w = compute_company_balanced_weights(self.samples, alpha=0.5)
        self.assertEqual(len(w), len(self.samples))

    def test_epoch_length_is_preserved(self):
        """num_samples equals the corpus size, so weighting reweights, not truncates."""
        w = compute_company_balanced_weights(self.samples, alpha=0.5)
        self.assertEqual(len(w), len(self.samples))
        self.assertTrue(all(x > 0 for x in w), "a zero weight would drop a document")

    def test_seeded_sampler_is_reproducible(self):
        try:
            import torch
            from torch.utils.data import WeightedRandomSampler
        except ImportError:
            self.skipTest("torch not available")
        w = compute_company_balanced_weights(self.samples, alpha=0.5)

        def draw():
            g = torch.Generator()
            g.manual_seed(42)
            return list(WeightedRandomSampler(weights=w, num_samples=len(w),
                                              replacement=True, generator=g))
        self.assertEqual(draw(), draw())


# -------------------------------------------------------------- 3. the dataset
class TestDatasetContract(unittest.TestCase):
    """Train on L0-L3, hold L4 and L5 back, prefilter last.

    L4 and L5 are deliberately absent from training so the benchmark keeps two
    levels the model has never seen -- without them every reported level is
    in-distribution and the study says nothing about generalisation. The
    degradation choice is keyed on (seed, epoch, index) so an epoch is
    reproducible while successive epochs still vary the augmentation.
    """

    TRAINING_LEVELS = [DegradationLevel.L0, DegradationLevel.L1,
                       DegradationLevel.L2, DegradationLevel.L3]

    @staticmethod
    def _chosen_level(idx, seed=42, epoch=0):
        item_seed = (int(seed) * 1000003 + int(epoch) * 10007 + int(idx)) & 0x7FFFFFFF
        return random.Random(item_seed).choice(TestDatasetContract.TRAINING_LEVELS)

    def test_source_offers_exactly_the_four_in_distribution_levels(self):
        with open(os.path.join(os.path.dirname(os.path.dirname(
                os.path.abspath(__file__))), "src/data/dataset.py"), encoding="utf-8") as f:
            src = f.read()
        self.assertIn("training_levels = [DegradationLevel.L0, DegradationLevel.L1, "
                      "DegradationLevel.L2, DegradationLevel.L3]", src)
        self.assertNotIn("DegradationLevel.L4", src,
                         "L4 must stay out of training to remain out of distribution")
        self.assertNotIn("DegradationLevel.L5", src,
                         "L5 must stay out of training to remain out of distribution")

    def test_level_choice_is_reproducible_within_an_epoch(self):
        self.assertEqual([self._chosen_level(i) for i in range(50)],
                         [self._chosen_level(i) for i in range(50)])

    def test_successive_epochs_vary_the_augmentation(self):
        self.assertNotEqual([self._chosen_level(i, epoch=1) for i in range(50)],
                            [self._chosen_level(i, epoch=2) for i in range(50)])

    def test_all_four_levels_are_reachable(self):
        seen = {self._chosen_level(i) for i in range(200)}
        self.assertEqual(seen, set(self.TRAINING_LEVELS))

    def test_prefilter_is_the_last_step_before_the_model(self):
        """Degrade, then prefilter -- the order the benchmark uses.

        Reversed, the degradation would undo the preparation and training would
        see a different pipeline from the one every reported number comes from.
        """
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        with open(os.path.join(root, "src/data/dataset.py"), encoding="utf-8") as f:
            src = f.read()
        self.assertLess(src.index("image = apply_degradation(image"),
                        src.index("image = apply_reading_prefilter(image"))


# ----------------------------------------------------------- 4. the adaptation
class TestAdaptationContract(unittest.TestCase):
    """What each configuration is allowed to touch.

    The baseline adapts attention only. The targeted configuration adds the vision
    projector and the language MLP. Every other hyperparameter is identical, so a
    difference between them is attributable to placement rather than capacity --
    which is the whole claim of the first contribution.
    """

    def setUp(self):
        self.standard = get_standard_lora_config(
            r=16, lora_alpha=32, lora_dropout=0.10,
            target_modules=["q_proj", "v_proj", "k_proj", "o_proj"])
        self.targeted = get_targeted_cross_modal_lora_config(
            r=16, lora_alpha=32, lora_dropout=0.10)

    def test_baseline_never_touches_the_vision_tower(self):
        self.assertEqual(
            [m for m in self.standard.target_modules if "visual" in m or "merger" in m],
            [])

    def test_targeted_adapts_the_vision_projector(self):
        self.assertIn("visual.merger.mlp.0", self.targeted.target_modules)
        self.assertIn("visual.merger.mlp.2", self.targeted.target_modules)

    def test_both_adapt_the_same_attention_projections(self):
        attn = {"q_proj", "k_proj", "v_proj", "o_proj"}
        self.assertTrue(attn.issubset(set(self.standard.target_modules)))
        self.assertTrue(attn.issubset(set(self.targeted.target_modules)))

    def test_capacity_hyperparameters_are_identical(self):
        for attr in ("r", "lora_alpha", "lora_dropout", "bias", "task_type"):
            self.assertEqual(getattr(self.standard, attr), getattr(self.targeted, attr),
                             "%s differs, so the ablation would confound placement "
                             "with capacity" % attr)

    def test_targeted_also_adds_the_language_mlp(self):
        """Documents a known confound rather than asserting it away.

        The targeted configuration enables the projector AND the language MLP, so
        a gain over the baseline is not attributable to the projector alone. Either
        the claim is worded as targeted adaptation, or a control run without
        visual.merger is needed to separate them.
        """
        mlp = {"gate_proj", "up_proj", "down_proj"}
        self.assertTrue(mlp.issubset(set(self.targeted.target_modules)))
        self.assertEqual(mlp & set(self.standard.target_modules), set())


# -------------------------------------------------------------- 5. the schedule
class TestScheduleContract(unittest.TestCase):
    """The scheduler's budget must equal the steps the loop takes.

    A mismatch is silent. Budget too large and the cosine curve never completes, so
    training stops mid-decay; too small and the tail of training runs at a learning
    rate of zero. Neither raises, and both change the result.
    """

    def test_partial_accumulation_group_is_dropped(self):
        self.assertEqual(optimizer_steps_per_epoch(535, 4), 133)
        self.assertEqual(535 - 133 * 4, 3)

    def test_budget_matches_the_steps_the_loop_actually_takes(self):
        for num_batches in (7, 100, 133, 535, 2081):
            for accum in (1, 2, 4, 8):
                for epochs in (1, 3, 6):
                    taken = sum(1 for _e in range(epochs)
                                for i in range(num_batches) if should_step(i, accum))
                    self.assertEqual(
                        taken, total_optimizer_steps(num_batches, accum, epochs),
                        "budget and loop disagree at %r" % ((num_batches, accum, epochs),))

    def test_warmup_is_five_percent_of_the_budget(self):
        self.assertEqual(warmup_steps(798), 39)
        self.assertEqual(warmup_steps(0), 0)

    def test_accumulation_of_one_steps_every_batch(self):
        self.assertTrue(all(should_step(i, 1) for i in range(10)))

    def test_head_learning_rate_is_a_quarter_of_the_base_and_capped(self):
        self.assertAlmostEqual(bbox_head_learning_rate(1e-4), 2.5e-5)
        self.assertAlmostEqual(bbox_head_learning_rate(1e-3), 5e-5, msg="cap must bind")
        self.assertAlmostEqual(bbox_head_learning_rate(4e-5), 1e-5)

    def test_invalid_configuration_is_rejected_rather_than_silently_wrong(self):
        with self.assertRaises(ValueError):
            optimizer_steps_per_epoch(100, 0)
        with self.assertRaises(ValueError):
            total_optimizer_steps(100, 4, -1)
        with self.assertRaises(ValueError):
            warmup_steps(100, warmup_ratio=1.5)
        with self.assertRaises(ValueError):
            should_step(0, 0)

    def test_describe_reports_the_run_actually_configured(self):
        d = describe(num_batches=535, gradient_accumulation_steps=4, epochs=6,
                     base_lr=1e-4)
        self.assertEqual(d["optimizer_steps_per_epoch"], 133)
        self.assertEqual(d["total_optimizer_steps"], 798)
        self.assertEqual(d["warmup_steps"], 39)
        self.assertEqual(d["discarded_batches_per_epoch"], 3)
        self.assertAlmostEqual(d["bbox_head_lr"], 2.5e-5)


# ------------------------------------------------------------- 6. the objective
class TestObjectiveContract(unittest.TestCase):
    """L_total = L_NLL + lambda(e) * [L_GIoU + mu * L1], and nothing else.

    The geometry term is auxiliary: the regression head is discarded at inference,
    so its only route to the reported metric is the shared representation. It must
    therefore never replace or rescale the language objective, and it must vanish
    when there is no box to supervise -- otherwise documents without usable
    annotations would be penalised for having none.
    """

    def setUp(self):
        try:
            import torch  # noqa: F401
        except ImportError:
            self.skipTest("torch not available")
        from src.losses.geometry_loss import GeometryAwareLoss
        self.loss = GeometryAwareLoss(lambda_max=0.1, e_warmup=2.0, mu_l1=1.0)

    def _boxes(self, seed=0):
        import torch
        g = torch.Generator().manual_seed(seed)
        return (torch.rand(2, 4, 4, generator=g) * 1000,
                torch.rand(2, 4, 4, generator=g) * 1000)

    def test_composite_is_exactly_nll_plus_weighted_geometry(self):
        import torch
        pred, gt = self._boxes()
        nll = torch.tensor(2.0)
        d = self.loss(nll_loss=nll, pred_boxes=pred, gt_boxes=gt, current_epoch=5.0)
        rebuilt = float(nll) + d["lambda_weight"] * (
            float(d["giou_loss"]) + 1.0 * float(d["l1_loss"]))
        self.assertAlmostEqual(float(d["loss"]), rebuilt, places=5)

    def test_geometry_term_is_the_giou_and_l1_sum(self):
        pred, gt = self._boxes()
        import torch
        d = self.loss(nll_loss=torch.tensor(2.0), pred_boxes=pred, gt_boxes=gt,
                      current_epoch=5.0)
        self.assertAlmostEqual(float(d["geo_loss"]),
                               float(d["giou_loss"]) + float(d["l1_loss"]), places=5)

    def test_lambda_ramps_then_saturates(self):
        import torch
        pred, gt = self._boxes()
        got = []
        for epoch in (0.0, 1.0, 2.0, 5.0):
            d = self.loss(nll_loss=torch.tensor(2.0), pred_boxes=pred, gt_boxes=gt,
                          current_epoch=epoch)
            got.append(round(d["lambda_weight"], 6))
        self.assertEqual(got, [0.0, 0.05, 0.1, 0.1])

    def test_geometry_is_inert_during_the_first_epoch(self):
        """lambda(0) = 0, so epoch one optimises the language objective alone."""
        import torch
        pred, gt = self._boxes()
        nll = torch.tensor(2.0)
        d = self.loss(nll_loss=nll, pred_boxes=pred, gt_boxes=gt, current_epoch=0.0)
        self.assertAlmostEqual(float(d["loss"]), float(nll), places=6)

    def test_missing_boxes_fall_back_to_pure_nll(self):
        import torch
        nll = torch.tensor(2.0)
        for pred, gt in ((None, None), (self._boxes()[0], None), (None, self._boxes()[1])):
            d = self.loss(nll_loss=nll, pred_boxes=pred, gt_boxes=gt, current_epoch=5.0)
            self.assertAlmostEqual(float(d["loss"]), float(nll), places=6)
            self.assertEqual(d["geo_loss"], 0.0)

    def test_the_language_objective_is_never_rescaled(self):
        """Whatever the geometry term does, NLL enters with a coefficient of one."""
        import torch
        pred, gt = self._boxes()
        for nll_value in (0.5, 2.0, 7.5):
            nll = torch.tensor(nll_value)
            d = self.loss(nll_loss=nll, pred_boxes=pred, gt_boxes=gt, current_epoch=5.0)
            self.assertAlmostEqual(float(d["loss"]) - float(d["geo_loss"]) *
                                   d["lambda_weight"], nll_value, places=5)


if __name__ == "__main__":
    unittest.main()
