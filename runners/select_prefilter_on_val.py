"""
Choose the reading prefilter on the validation split, not on the test benchmark.

The prefilter earned its two steps from measurements that were run on test
images: the exposure step from runners/run_l4_ablation.py and the sharpness
branch from runners/run_l2_ablation.py. Both are applied identically to every
model and every degradation level, so neither gives our method an advantage over
the baselines -- but parameters chosen while looking at test scores inflate the
absolute numbers those scores report, and that is a fair thing for a reviewer to
challenge.

This runner repeats the choice where it belongs. It uses the company-disjoint
validation split produced by create_stratified_grouped_split(seed=42), the same
one the trainers hold out, degrades it through the same L0-L5 pipeline, and
compares three policies zero-shot:

  none        no prefilter at all
  fixed       exposure normalisation, then an unconditional Gaussian blur
              (the run-3 pipeline)
  adaptive    exposure normalisation, then blur or unsharp mask depending on
              the image's own Laplacian variance against SHARPNESS_FLOOR

The threshold itself was already set without labels, from validation image
statistics alone: median Laplacian variance is 12.0 on L2 against 355.1 on the
next-lowest level. What this run adds is confirmation that acting on it helps,
measured on documents no reported number is computed from.

    python runners/select_prefilter_on_val.py

Env: N_DOCS, OUT_PATH, PARTIAL_DIR.
"""
import os
import sys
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

import json
import numpy as np
from PIL import Image

from src.data.sroie_parser import SROIEParser
from src.data.split_utils import create_stratified_grouped_split
from src.augmentations.degradations import (
    apply_degradation,
    apply_reading_prefilter,
    measure_sharpness,
    SHARPNESS_FLOOR,
)
from src.evaluation.baselines.qwen2_vl_baseline import Qwen2VLZeroShotExtractor
from src.evaluation.metrics import compute_document_sample_metrics

N_DOCS = int(os.environ.get("N_DOCS", "40"))
PARTIAL = os.path.join(os.environ.get("PARTIAL_DIR", "results"),
                       "prefilter_val_selection.jsonl")
OUT = os.environ.get("OUT_PATH", os.path.join("results", "prefilter_val_selection.json"))
LEVELS = ["L0", "L1", "L2", "L3", "L4", "L5"]

POLICIES = {
    "none": lambda a: a,
    "fixed": lambda a: apply_reading_prefilter(a, sigma=1.0, adaptive=False),
    "adaptive": lambda a: apply_reading_prefilter(a, sigma=1.0, adaptive=True),
}


def log(m):
    print(m, flush=True)


samples = SROIEParser().parse_from_huggingface(split="train")
_train, val_samples, _seen = create_stratified_grouped_split(
    samples, val_ratio=0.15, seed=42)
docs = val_samples[:N_DOCS]
log("[DATA] %d validation documents (of %d held out) x %d levels x %d policies = %d runs"
    % (len(docs), len(val_samples), len(LEVELS), len(POLICIES),
       len(docs) * len(LEVELS) * len(POLICIES)))


def load(sample):
    if getattr(sample, "_pil_image", None) is not None:
        return sample._pil_image.convert("RGB")
    return Image.open(sample.image_path).convert("RGB")


done = {}
if os.path.exists(PARTIAL):
    for line in open(PARTIAL, encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            done[(r["policy"], r["level"], r["id"])] = r
    log("[RESUME] %d already done" % len(done))

todo = [(p, lv, i) for p in POLICIES for lv in LEVELS for i in range(len(docs))
        if (p, lv, str(docs[i].id)) not in done]
log("[PLAN] %d runs left" % len(todo))

if todo:
    extractor = Qwen2VLZeroShotExtractor()
    extractor.load_model()
    log("[MODEL] zero-shot Qwen2-VL loaded")

    t0 = time.time()
    with open(PARTIAL, "a", encoding="utf-8") as sink:
        for n, (policy, level, i) in enumerate(todo):
            sample = docs[i]
            img = load(sample)
            # seed keyed to the document index only, so every policy at a given
            # level sees the identical degraded image
            arr = np.array(img) if level == "L0" else np.array(
                apply_degradation(img, level=level, seed=1000 + i))
            sharp_before = measure_sharpness(arr)
            arr = POLICIES[policy](arr)
            pred = extractor.predict(Image.fromarray(arr))
            rec = {"policy": policy, "level": level, "id": str(sample.id),
                   "prediction": pred, "target_json": sample.target_json,
                   "sharpness_before": sharp_before,
                   "branch": ("unsharp" if sharp_before < SHARPNESS_FLOOR else "blur")}
            done[(policy, level, str(sample.id))] = rec
            sink.write(json.dumps(rec, ensure_ascii=False) + "\n")
            sink.flush()
            os.fsync(sink.fileno())
            if (n + 1) % 30 == 0:
                el = time.time() - t0
                log("[%d/%d] %.2f s/run | eta %.1f min"
                    % (n + 1, len(todo), el / (n + 1),
                       (len(todo) - n - 1) * el / (n + 1) / 60))
    log("[DONE] %.1f min" % ((time.time() - t0) / 60))


def f1_of(rec):
    return compute_document_sample_metrics(rec["prediction"], rec["target_json"])["entity_f1"]


scores = {p: {lv: [] for lv in LEVELS} for p in POLICIES}
for (policy, level, _doc), rec in done.items():
    scores[policy][level].append(f1_of(rec))

log("")
log("=" * 78)
log("Entity F1 by level, zero-shot, on held-out validation documents")
log("=" * 78)
log("%-10s%9s%9s%9s%9s%9s%9s%10s" % tuple(["policy"] + LEVELS + ["macro"]))
log("-" * 78)
summary = {}
for policy in POLICIES:
    per_level = [float(np.mean(scores[policy][lv])) if scores[policy][lv] else float("nan")
                 for lv in LEVELS]
    macro = float(np.nanmean(per_level))
    summary[policy] = {"by_level": dict(zip(LEVELS, per_level)), "macro": macro,
                       "n_docs": len(docs)}
    log("%-10s%9.3f%9.3f%9.3f%9.3f%9.3f%9.3f%10.4f"
        % tuple([policy] + per_level + [macro]))
log("=" * 78)

if "fixed" in summary and "adaptive" in summary:
    log("")
    log("adaptive minus fixed, per level:")
    for lv in LEVELS:
        d = summary["adaptive"]["by_level"][lv] - summary["fixed"]["by_level"][lv]
        log("  %-4s %+.3f" % (lv, d))
    log("  %-4s %+.4f" % ("all", summary["adaptive"]["macro"] - summary["fixed"]["macro"]))

    # which branch the rule actually chose, so the table can be read
    taken = {}
    for (policy, level, _doc), rec in done.items():
        if policy == "adaptive":
            taken.setdefault(level, []).append(rec["branch"])
    log("")
    log("branch taken by the adaptive rule:")
    for lv in LEVELS:
        b = taken.get(lv, [])
        if b:
            log("  %-4s unsharp on %d of %d" % (lv, sum(1 for x in b if x == "unsharp"), len(b)))

summary["_config"] = {"sharpness_floor": SHARPNESS_FLOOR, "n_docs": len(docs),
                      "levels": LEVELS, "split": "validation, seed=42, val_ratio=0.15"}
json.dump(summary, open(OUT, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
log("\n[SAVED] %s" % OUT)
