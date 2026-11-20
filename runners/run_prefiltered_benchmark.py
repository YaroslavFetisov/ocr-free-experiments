"""
Re-measures every model on the same 900 benchmark samples, with the mild Gaussian
prefilter applied identically to every image, every level and every model.

Why: pristine scans currently defeat Qwen2-VL's vision encoder -- on 32% of clean
receipts the image contributes nothing and the model answers from its language prior
alone. That makes the clean level anomalously weak, which in turn makes every robustness
ratio (clean vs degraded) meaningless. The prefilter removes the artefact without
touching a single weight, so the existing checkpoints can be re-scored as they are.

Run as a standalone process rather than from the notebook: a long-lived Jupyter kernel
previously held a stale copy of the evaluator in its module cache and silently produced
n=0 statistics. A fresh process cannot do that.

Resumable: predictions are appended per sample and fsynced, so an interrupted run
continues where it stopped. Results go to a NEW file -- the un-filtered benchmark is
kept intact for the before/after comparison.
"""
import os
import sys
import json
import time

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF",
                      "roundup_power2_divisions:8,garbage_collection_threshold:0.8")
# Runners live in runners/ but address the project by its root: every path in this
# file ("results/...", "src/...") is written relative to experiments/. Resolve that
# root from __file__ and move there, so the runner behaves the same whether it is
# launched from the project root, from runners/, or by the notebook.
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)
os.chdir(_PROJECT_ROOT)

import gc
from functools import partial
import torch
from PIL import Image

from src.augmentations.degradations import apply_reading_prefilter, SHARPNESS_FLOOR
from src.evaluation.evaluator import DocumentEvaluator
from src.evaluation.resume_io import atomic_json_dump, load_partial_predictions
from src.evaluation.model_selection import select_models
from src.evaluation.baselines.cascade_baseline import CascadeOCRExtractor
from src.evaluation.baselines.donut_baseline import DonutDocumentExtractor
from src.evaluation.baselines.qwen2_vl_baseline import (
    Qwen2VLStandardLoRAExtractor, Qwen2VLZeroShotExtractor)
from src.evaluation.baselines.qwen2_vl_targeted_extractor import Qwen2VLTargetedLoRAExtractor
from src.evaluation.baselines.qwen2_vl_full_method_extractor import (
    Qwen2VLGeoLossExtractor, Qwen2VLFullMethodExtractor)
from src.data.sroie_parser import SROIEParser
from src.data.split_utils import create_stratified_grouped_split

# Overridable so the pipeline can be smoke-tested end to end on a couple of samples
# without editing the file that the real overnight run then executes.
LIMIT_PER_LEVEL = int(os.environ.get("LIMIT_PER_LEVEL", "150"))
PREFILTER_SIGMA = float(os.environ.get("PREFILTER_SIGMA", "1.0"))
PARTIAL_DIR = os.environ.get("PARTIAL_DIR", os.path.join("results", "prefiltered_partial"))
OUT_PATH = os.environ.get("OUT_PATH", os.path.join("results", "final_benchmark_prefiltered.json"))

MODELS = [
    ("0_Qwen2VL_ZeroShot", Qwen2VLZeroShotExtractor),
    ("1_Cascade_EasyOCR", CascadeOCRExtractor),
    ("2_Donut_Base", DonutDocumentExtractor),
    ("3_Qwen2VL_StandardLoRA", Qwen2VLStandardLoRAExtractor),
    ("4_Qwen2VL_CrossModalLoRA", Qwen2VLTargetedLoRAExtractor),
    ("5_Qwen2VL_GeoLoss", Qwen2VLGeoLossExtractor),
    ("6_Ours_FullMethod", Qwen2VLFullMethodExtractor),
    # Run 5: geometry head on visual.merger tokens (skip connection), boxes moved
    # with the geometric augmentations. Inference reads only the LoRA adapter, so
    # the run-4 extractor serves it unchanged; skipped until the weights exist.
    ("7_Ours_FullMethod_SkipGeo", partial(
        Qwen2VLFullMethodExtractor,
        adapter_path="results/checkpoints/qwen2_vl_full_method_run5_skipgeo")),
]
# MODELS_ONLY=key1,key2 runs a subset; LOAD_IN_4BIT=0 loads Qwen2-VL in bf16.
# Unset, both leave the list exactly as runs 1-5 used it.
LOAD_IN_4BIT = os.environ.get("LOAD_IN_4BIT", "1") != "0"
MODELS = select_models(MODELS, os.environ.get("MODELS_ONLY"), LOAD_IN_4BIT)


def log(m):
    print(m, flush=True)


os.makedirs(PARTIAL_DIR, exist_ok=True)

with open(os.path.join("results", "benchmark_2082", "metadata.json"), "r", encoding="utf-8") as f:
    all_samples = json.load(f)

samples, counts = [], {}
for s in all_samples:
    lvl = s.get("degradation_level", "L0")
    if counts.get(lvl, 0) < LIMIT_PER_LEVEL:
        samples.append(s)
        counts[lvl] = counts.get(lvl, 0) + 1
log(f"[DATA] {len(samples)} samples, per level: {counts}")
log(f"[MODELS] {[k for k, _ in MODELS]} | Qwen2-VL {'4-bit' if LOAD_IN_4BIT else 'bf16'}")
log(f"[FILTER] Adaptive reading prefilter on every image: exposure normalisation, "
    f"then blur sigma={PREFILTER_SIGMA} above the sharpness floor or an unsharp mask "
    f"below it (SHARPNESS_FLOOR={SHARPNESS_FLOOR})")

_, _, seen_companies = create_stratified_grouped_split(
    SROIEParser().parse_from_huggingface(split="train"), val_ratio=0.15, seed=42)
log(f"[SPLIT] seen companies from the training set: {len(seen_companies)}")


def image_for(item):
    p = item["image_path"]
    if not os.path.exists(p):
        alt = os.path.join("results/benchmark_2082/images", os.path.basename(p))
        if os.path.exists(alt):
            p = alt
    return apply_reading_prefilter(Image.open(p).convert("RGB"), sigma=PREFILTER_SIGMA)


evaluator = DocumentEvaluator(output_dir="results")
report = {}
if os.path.exists(OUT_PATH):
    report = json.load(open(OUT_PATH, encoding="utf-8"))
    log(f"[RESUME] {len(report)} models already scored")

for key, cls in MODELS:
    if key in report:
        log(f"\n[SKIP] {key}: already scored")
        continue

    log("\n" + "=" * 64)
    log(f"MODEL {key}")
    log("=" * 64)

    partial = os.path.join(PARTIAL_DIR, f"{key}.jsonl")
    # Survives a power cut: an unfinished last line is cut off, not fatal.
    done = load_partial_predictions(partial)
    if done:
        log(f"[RESUME] {len(done)} predictions on disk")

    todo = [s for s in samples if s["id"] not in done]
    extractor = None
    if todo:
        extractor = cls()
        adapter = getattr(extractor, "adapter_path", None)
        if adapter:
            has = any(os.path.exists(os.path.join(adapter, f))
                      for f in ("adapter_model.safetensors", "adapter_model.bin"))
            if not has:
                log(f"[SKIP] weights not found at '{adapter}'")
                report[key] = {"status": "SKIPPED_NOT_TRAINED",
                               "reason": f"Checkpoint weights not found at {adapter}"}
                atomic_json_dump(report, OUT_PATH)
                continue
        try:
            if hasattr(extractor, "load_model"):
                extractor.load_model()
        except Exception as e:
            log(f"[SKIP] failed to load: {e}")
            report[key] = {"status": "SKIPPED_NOT_TRAINED", "reason": str(e)}
            atomic_json_dump(report, OUT_PATH)
            continue

        t0 = time.time()
        with open(partial, "a", encoding="utf-8") as sink:
            for i, item in enumerate(todo):
                pred = extractor.predict(image_for(item))
                rec = {"id": item["id"],
                       "degradation_level": item.get("degradation_level", "L0"),
                       "prediction": pred,
                       "target_json": item.get("target_json", {}),
                       "ground_truth": item.get("target_json", {})}
                done[rec["id"]] = rec
                sink.write(json.dumps(rec, ensure_ascii=False) + "\n")
                sink.flush()
                os.fsync(sink.fileno())
                if (i + 1) % 50 == 0:
                    el = time.time() - t0
                    log(f"[{key}] {i + 1}/{len(todo)} | {el / (i + 1):.2f} s/sample | "
                        f"eta {(len(todo) - i - 1) * el / (i + 1) / 60:.1f} min")
        log(f"[{key}] inference done in {(time.time() - t0) / 60:.1f} min")

    predictions = [done[s["id"]] for s in samples if s["id"] in done]
    r = evaluator.evaluate_predictions(predictions, seen_companies=seen_companies)
    report[key] = r
    atomic_json_dump(report, OUT_PATH)

    o = r["overall_summary"]
    lv = r["metrics_by_degradation_level"]
    log(f"[{key}] macro F1={o['macro_entity_f1']:.4f} | " + " ".join(
        f"{L}={lv[L]['entity_f1']:.3f}" for L in ["L0", "L1", "L2", "L3", "L4", "L5"] if L in lv))
    log(f"[{key}] RDI_L3={o['rdi_l3_f1']:.1f}% valid={o['rdi_denominator_valid']}")

    if extractor is not None:
        if hasattr(extractor, "unload_model"):
            try:
                extractor.unload_model()
            except Exception as e:
                log(f"[WARN] unload failed: {e}")
        del extractor
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

log(f"\n[SAVED] {OUT_PATH}")
log("[ALL DONE]")
