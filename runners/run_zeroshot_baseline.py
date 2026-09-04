"""
Baseline 0 only: Qwen2-VL-2B-Instruct with no adapter.

Answers the fork the full benchmark left open -- is the fine-tuning helping and merely
insufficient, or is it actively destroying the base model's reading ability? Uses the
same benchmark subsample, prompt, evaluator and seen_companies as notebook cell 13, so
the numbers drop straight into the comparison table.

Resumable: every prediction is appended to a JSONL file and flushed immediately, so an
interrupted run continues from where it stopped instead of starting over. Progress is
printed on a flushed line rather than through tqdm, which buffers when redirected.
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

import torch
from PIL import Image

from src.evaluation.evaluator import DocumentEvaluator
from src.evaluation.baselines.qwen2_vl_baseline import Qwen2VLZeroShotExtractor
from src.data.sroie_parser import SROIEParser
from src.data.split_utils import create_stratified_grouped_split

# Overridable so a re-measurement cannot silently resume from a previous run's
# predictions: this runner resumes from PARTIAL_PATH, so leaving these hardcoded
# meant that re-running it after a preprocessing change replayed the old answers
# and wrote them out under the new run's name.
LIMIT_PER_LEVEL = int(os.environ.get("LIMIT_PER_LEVEL", "150"))
PARTIAL_PATH = os.environ.get(
    "PARTIAL_PATH", os.path.join("results", "zeroshot_predictions.jsonl"))
OUT_PATH = os.environ.get(
    "OUT_PATH", os.path.join("results", "zeroshot_baseline_results.json"))
PROGRESS_EVERY = 10


def log(msg):
    print(msg, flush=True)


with open(os.path.join("results", "benchmark_2082", "metadata.json"), "r", encoding="utf-8") as f:
    all_samples = json.load(f)

samples, counts = [], {}
for s in all_samples:
    lvl = s.get("degradation_level", "L0")
    if counts.get(lvl, 0) < LIMIT_PER_LEVEL:
        samples.append(s)
        counts[lvl] = counts.get(lvl, 0) + 1
log(f"[DATA] {len(samples)} samples, per level: {counts}")

# Resume: anything already predicted is kept and skipped.
done = {}
if os.path.exists(PARTIAL_PATH):
    with open(PARTIAL_PATH, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            done[rec["id"]] = rec
    log(f"[RESUME] {len(done)} predictions already on disk, skipping those")

todo = [s for s in samples if s["id"] not in done]
log(f"[PLAN] {len(todo)} samples left to run")

if todo:
    _, _, seen_companies = create_stratified_grouped_split(
        SROIEParser().parse_from_huggingface(split="train"), val_ratio=0.15, seed=42)
    log(f"[SPLIT] seen companies: {len(seen_companies)}")

    extractor = Qwen2VLZeroShotExtractor()
    extractor.load_model()
    log(f"[MODEL] {extractor.model_name} loaded, adapter_path={extractor.adapter_path}")

    t0 = time.time()
    with open(PARTIAL_PATH, "a", encoding="utf-8") as sink:
        for idx, item in enumerate(todo):
            img_path = item["image_path"]
            if not os.path.exists(img_path):
                alt = os.path.join("results/benchmark_2082/images", os.path.basename(img_path))
                if os.path.exists(alt):
                    img_path = alt
            img = Image.open(img_path)
            pred = extractor.predict(img)

            rec = {
                "id": item["id"],
                "degradation_level": item.get("degradation_level", "L0"),
                "prediction": pred,
                "target_json": item.get("target_json", {}),
                "ground_truth": item.get("target_json", {}),
            }
            done[rec["id"]] = rec
            sink.write(json.dumps(rec, ensure_ascii=False) + "\n")
            sink.flush()
            os.fsync(sink.fileno())

            if (idx + 1) % PROGRESS_EVERY == 0:
                el = time.time() - t0
                rate = el / (idx + 1)
                left = (len(todo) - idx - 1) * rate
                log(f"[{idx + 1}/{len(todo)}] {rate:.2f} s/sample | "
                    f"elapsed {el / 60:.1f} min | eta {left / 60:.1f} min")
            if (idx + 1) % 25 == 0 and torch.cuda.is_available():
                torch.cuda.empty_cache()

    log(f"[DONE] inference finished in {(time.time() - t0) / 60:.1f} min")
else:
    log("[SKIP] every sample already predicted, going straight to evaluation")
    _, _, seen_companies = create_stratified_grouped_split(
        SROIEParser().parse_from_huggingface(split="train"), val_ratio=0.15, seed=42)

predictions = [done[s["id"]] for s in samples if s["id"] in done]
evaluator = DocumentEvaluator(output_dir="results")
report = evaluator.evaluate_predictions(predictions, seen_companies=seen_companies)

with open(OUT_PATH, "w", encoding="utf-8") as f:
    json.dump({"0_Qwen2VL_ZeroShot": report}, f, indent=2, ensure_ascii=False)

o = report["overall_summary"]
lv = report["metrics_by_degradation_level"]
log("")
log("=" * 72)
log("ZERO-SHOT Qwen2-VL-2B-Instruct")
log("=" * 72)
log(f"  macro Entity F1 = {o['macro_entity_f1']:.4f} | ANLS = {o['macro_anls']:.4f}")
log("  F1 by level: " + "  ".join(
    f"{L}={lv[L]['entity_f1']:.3f}" for L in ["L0", "L1", "L2", "L3", "L4", "L5"] if L in lv))
log(f"  RDI_L3 = {o['rdi_l3_f1']:.2f}%  denominator_valid = {o['rdi_denominator_valid']}")
if o.get("rdi_warning"):
    log(f"  ! {o['rdi_warning']}")
su = report.get("seen_unseen_analysis") or {}
if su:
    log(f"  SEEN   F1 = {su['seen_companies_summary']['macro_entity_f1']:.4f}")
    log(f"  UNSEEN F1 = {su['unseen_companies_summary']['macro_entity_f1']:.4f}")
log(f"\n[SAVED] {OUT_PATH}")
