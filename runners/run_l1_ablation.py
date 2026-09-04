"""
Isolates which half of L1 restores Qwen2-VL's vision pathway on pristine receipt scans.

L1 applies two things at once -- a +-3 deg affine tilt and a mild Gaussian blur -- and
zero-shot Qwen2-VL reads L1 twice as well as the pristine L0 it was built from. The two
halves imply different fixes: if the blur is what helps, it is a preprocessing defect
that needs no retraining; if the tilt is what helps, the model cannot handle perfectly
axis-aligned scans and the fix is augmentation.

Four conditions on the same documents, same prompt, same greedy decoding:
  clean       -- untouched L0
  blur_only   -- GaussianBlur(sigma 0.8-1.2)          (L1 minus the tilt)
  rotate_only -- Affine(rotate +-3, scale, translate) (L1 minus the blur)
  both        -- the full L1 recipe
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

import re
import cv2
import numpy as np
import albumentations as A
from PIL import Image

from src.evaluation.baselines.qwen2_vl_baseline import Qwen2VLZeroShotExtractor
from src.evaluation.metrics import compute_document_sample_metrics

N_DOCS = 50
SEED = 42
PARTIAL = os.path.join("results", "l1_ablation_predictions.jsonl")
OUT = os.path.join("results", "l1_ablation_results.json")

WHITE = (255, 255, 255)
# Exactly the two halves of the L1 pipeline in src/augmentations/degradations.py
TILT = A.Affine(scale=(0.98, 1.02), translate_percent=(-0.02, 0.02), rotate=(-3, 3),
                border_mode=cv2.BORDER_CONSTANT, fill=WHITE, p=1.0)
BLUR = A.GaussianBlur(blur_limit=(3, 3), sigma_limit=(0.8, 1.2), p=1.0)

CONDITIONS = {
    "clean": None,
    "blur_only": A.Compose([BLUR]),
    "rotate_only": A.Compose([TILT]),
    "both": A.Compose([TILT, BLUR]),
}

REFUSAL_TOKENS = {"", "unknown", "n/a", "none", "null", "not visible", "not specified"}
GENERIC = re.compile(r"anytown|main st|123 main|example|xyz|acme|megastore|placeholder|"
                     r"your (company|store)|street name|city, state", re.I)


def is_refusal(p):
    vals = [str(p.get(k, "")).strip().lower() for k in ("company", "date", "address", "total")]
    return sum(1 for v in vals if v in REFUSAL_TOKENS) >= 3


def is_generic(p):
    return bool(GENERIC.search(" ".join(str(p.get(k, "")) for k in ("company", "address"))))


def log(m):
    print(m, flush=True)


meta = json.load(open(os.path.join("results", "benchmark_2082", "metadata.json"), encoding="utf-8"))
l0 = [m for m in meta if m.get("degradation_level") == "L0"][:N_DOCS]
log(f"[DATA] {len(l0)} documents x {len(CONDITIONS)} conditions = {len(l0) * len(CONDITIONS)} runs")


def img_path(m):
    p = m["image_path"]
    return p if os.path.exists(p) else os.path.join("results/benchmark_2082/images",
                                                    os.path.basename(m["image_path"]))


done = {}
if os.path.exists(PARTIAL):
    for line in open(PARTIAL, encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            done[(r["cond"], r["id"])] = r
    log(f"[RESUME] {len(done)} already done")

todo = [(c, m) for c in CONDITIONS for m in l0 if (c, m["id"]) not in done]
log(f"[PLAN] {len(todo)} runs left")

if todo:
    extractor = Qwen2VLZeroShotExtractor()
    extractor.load_model()
    log("[MODEL] zero-shot Qwen2-VL loaded")

    t0 = time.time()
    with open(PARTIAL, "a", encoding="utf-8") as sink:
        for i, (cond, m) in enumerate(todo):
            img = Image.open(img_path(m)).convert("RGB")
            pipe = CONDITIONS[cond]
            if pipe is not None:
                # deterministic per (document, condition) so reruns reproduce exactly
                s = (SEED * 7919 + hash(m["id"]) + hash(cond)) & 0x7FFFFFFF
                np.random.seed(s)
                cv2.setRNGSeed(s)
                img = Image.fromarray(pipe(image=np.array(img))["image"])
            pred = extractor.predict(img)
            rec = {"cond": cond, "id": m["id"], "prediction": pred,
                   "target_json": m.get("target_json", {})}
            done[(cond, m["id"])] = rec
            sink.write(json.dumps(rec, ensure_ascii=False) + "\n")
            sink.flush()
            os.fsync(sink.fileno())
            if (i + 1) % 20 == 0:
                el = time.time() - t0
                log(f"[{i + 1}/{len(todo)}] {el / (i + 1):.2f} s/run | "
                    f"eta {(len(todo) - i - 1) * el / (i + 1) / 60:.1f} min")
    log(f"[DONE] {(time.time() - t0) / 60:.1f} min")

summary = {}
log("")
log("=" * 74)
log(f"{'умова':<14}{'Entity F1':>11}{'відмов':>9}{'шаблон':>9}{'зір вимк.':>12}")
log("=" * 74)
for cond in CONDITIONS:
    rs = [done[(cond, m["id"])] for m in l0 if (cond, m["id"]) in done]
    if not rs:
        continue
    f1 = sum(compute_document_sample_metrics(r["prediction"], r["target_json"])["entity_f1"]
             for r in rs) / len(rs)
    ref = sum(1 for r in rs if is_refusal(r["prediction"]))
    gen = sum(1 for r in rs if is_generic(r["prediction"]) and not is_refusal(r["prediction"]))
    summary[cond] = {"n": len(rs), "entity_f1": f1, "refusals": ref, "generic": gen,
                     "vision_dropout_pct": 100 * (ref + gen) / len(rs)}
    log(f"{cond:<14}{f1:>11.3f}{ref:>9}{gen:>9}{100 * (ref + gen) / len(rs):>11.0f}%")

json.dump(summary, open(OUT, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
log(f"\n[SAVED] {OUT}")
