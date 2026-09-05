"""
Is the L2 collapse a preprocessing defect or a limit of Qwen2-VL's vision stack?

After the L4 exposure fix, L2 is the worst level for every Qwen2-VL configuration:
0.085-0.097 Entity F1 against Donut's 0.226 on the same images. The gap has the
same shape the L4 one had -- a competing system reads these scans two and a half
times better, so the text is legible and the defect is ours.

The suspicion is the readability prefilter itself. It applies a Gaussian blur
(sigma=1.0) to every image, which is what rescued over-sharp clean scans. L2 is
motion blur 7px plus defocus radius 3-4, so the prefilter softens an image that
is already destroyed by softening. Indirect support: L1 (a mild blur) is the
best-scoring level of all, above pristine L0, so mild softening helps and
excessive softening should be where it turns.

Conditions, on L2 images, zero-shot so that fine-tuning is not a confounder:

  l0_control          pristine L0 + current prefilter  -- anchors the scale
  l2_current          L2 + current prefilter           -- what the benchmark does
  l2_no_prefilter     L2 untouched                     -- is the blur the problem?
  l2_exposure_only    L2 + exposure step, no blur      -- splits the prefilter in two
  l2_unsharp          L2 + unsharp mask + exposure     -- push the other way
  l2_unsharp_strong   L2 + stronger unsharp            -- how far does that go?

Each condition also reports what it did to the image (mean luminance, Laplacian
variance as a sharpness proxy), so a score change can be tied to a measurable
change in the input rather than assumed.

    python runners/run_l2_ablation.py

Env: N_DOCS, OUT_PATH, PARTIAL_DIR.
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
from PIL import Image

from src.augmentations.degradations import apply_reading_prefilter, normalize_exposure
from src.evaluation.baselines.qwen2_vl_baseline import Qwen2VLZeroShotExtractor
from src.evaluation.metrics import compute_document_sample_metrics

N_DOCS = int(os.environ.get("N_DOCS", "60"))
PARTIAL = os.path.join(os.environ.get("PARTIAL_DIR", "results"),
                       "l2_ablation_predictions.jsonl")
OUT = os.environ.get("OUT_PATH", os.path.join("results", "l2_ablation_results.json"))
PREFILTER_SIGMA = 1.0


def prefilter_current(img):
    """Exactly what run 3 fed the model: exposure normalisation, then the blur.

    adaptive=False pins this to the unconditional blur that was in place when these
    results were produced. The sharpness branch this ablation motivated now lives
    inside apply_reading_prefilter, and leaving it on would silently turn
    l2_current into the very condition it is the baseline for.
    """
    return apply_reading_prefilter(img, sigma=PREFILTER_SIGMA, adaptive=False)


def exposure_only(img):
    """The prefilter with its blur removed, so the two steps can be told apart."""
    return normalize_exposure(img)


def unsharp(img, amount=1.0, radius=2.0):
    """Unsharp mask: subtract a blurred copy to restore edge contrast.

    Not deconvolution -- it cannot recover detail that motion blur destroyed. It
    only re-steepens the edges that survive, which is what the patch embedder
    needs to see a stroke at all.
    """
    blurred = cv2.GaussianBlur(img, (0, 0), radius)
    return cv2.addWeighted(img, 1.0 + amount, blurred, -amount, 0)


def unsharp_then_exposure(img, amount=1.0):
    return normalize_exposure(unsharp(img, amount=amount))


# level the image is taken from -> transforms applied before the model
CONDITIONS = {
    "l0_control":        ("L0", [prefilter_current]),
    "l2_current":        ("L2", [prefilter_current]),
    "l2_no_prefilter":   ("L2", []),
    "l2_exposure_only":  ("L2", [exposure_only]),
    "l2_unsharp":        ("L2", [unsharp_then_exposure]),
    "l2_unsharp_strong": ("L2", [lambda im: unsharp_then_exposure(im, amount=2.0)]),
}

REFUSAL_TOKENS = {"", "unknown", "n/a", "none", "null", "not visible", "not specified"}
GENERIC = re.compile(r"anytown|main st|123 main|example|xyz|acme|megastore|placeholder|"
                     r"your (company|store)|street name|city, state", re.I)


def _vals(p):
    return [str(p.get(k, "")).strip().lower() for k in ("company", "date", "address", "total")]


def is_refusal(p):
    return sum(1 for v in _vals(p) if v in REFUSAL_TOKENS) >= 3


def is_generic(p):
    return bool(GENERIC.search(" ".join(str(p.get(k, "")) for k in ("company", "address"))))


def image_stats(arr):
    """Mean luminance and Laplacian variance -- what the transform did, in numbers."""
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    return float(gray.mean()), float(cv2.Laplacian(gray, cv2.CV_64F).var())


def log(m):
    print(m, flush=True)


meta = json.load(open(os.path.join("results", "benchmark_2082", "metadata.json"),
                      encoding="utf-8"))


def base_id(m):
    return str(m["id"]).rsplit("_L", 1)[0]


by_level = {}
for m in meta:
    by_level.setdefault(m.get("degradation_level"), {})[base_id(m)] = m

need = [lv for lv, _t in CONDITIONS.values()]
missing = [lv for lv in set(need) if lv not in by_level]
if missing:
    raise KeyError("[FAIL-FAST] benchmark metadata has no %s images" % missing)

# same documents across every condition, so the comparison is paired
docs = sorted(set.intersection(*[set(by_level[lv]) for lv in set(need)]))[:N_DOCS]
log("[DATA] %d documents x %d conditions = %d runs"
    % (len(docs), len(CONDITIONS), len(docs) * len(CONDITIONS)))


def img_path(m):
    p = m["image_path"]
    return p if os.path.exists(p) else os.path.join(
        "results/benchmark_2082/images", os.path.basename(m["image_path"]))


done = {}
if os.path.exists(PARTIAL):
    for line in open(PARTIAL, encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            done[(r["cond"], r["id"])] = r
    log("[RESUME] %d already done" % len(done))

todo = [(c, d) for c in CONDITIONS for d in docs if (c, d) not in done]
log("[PLAN] %d runs left" % len(todo))

if todo:
    extractor = Qwen2VLZeroShotExtractor()
    extractor.load_model()
    log("[MODEL] zero-shot Qwen2-VL loaded")

    t0 = time.time()
    with open(PARTIAL, "a", encoding="utf-8") as sink:
        for i, (cond, doc) in enumerate(todo):
            level, steps = CONDITIONS[cond]
            m = by_level[level][doc]
            arr = np.array(Image.open(img_path(m)).convert("RGB"))
            for step in steps:
                arr = step(arr)
            lum, sharp = image_stats(arr)
            pred = extractor.predict(Image.fromarray(arr))
            rec = {"cond": cond, "id": doc, "level": level, "prediction": pred,
                   "target_json": m.get("target_json", {}),
                   "mean_luminance": lum, "laplacian_var": sharp}
            done[(cond, doc)] = rec
            sink.write(json.dumps(rec, ensure_ascii=False) + "\n")
            sink.flush()
            os.fsync(sink.fileno())
            if (i + 1) % 20 == 0:
                el = time.time() - t0
                log("[%d/%d] %.2f s/run | eta %.1f min"
                    % (i + 1, len(todo), el / (i + 1),
                       (len(todo) - i - 1) * el / (i + 1) / 60))
    log("[DONE] %.1f min" % ((time.time() - t0) / 60))

summary = {}
log("")
log("=" * 92)
log("%-20s%11s%9s%9s%12s%12s%9s%9s"
    % ("condition", "Entity F1", "refuse", "generic", "vision off", "top-3 comp",
       "lum", "sharp"))
log("=" * 92)
for cond in CONDITIONS:
    rs = [done[(cond, d)] for d in docs if (cond, d) in done]
    if not rs:
        continue
    f1 = sum(compute_document_sample_metrics(r["prediction"], r["target_json"])["entity_f1"]
             for r in rs) / len(rs)
    ref = sum(1 for r in rs if is_refusal(r["prediction"]))
    gen = sum(1 for r in rs if is_generic(r["prediction"]) and not is_refusal(r["prediction"]))
    names = {}
    for r in rs:
        v = str(r["prediction"].get("company", "")).strip().upper()
        names[v] = names.get(v, 0) + 1
    top3 = sum(sorted(names.values(), reverse=True)[:3]) * 100.0 / len(rs)
    lum = sum(r.get("mean_luminance", 0.0) for r in rs) / len(rs)
    sharp = sum(r.get("laplacian_var", 0.0) for r in rs) / len(rs)
    summary[cond] = {
        "n": len(rs), "level": CONDITIONS[cond][0], "entity_f1": f1,
        "refusals": ref, "generic": gen,
        "vision_dropout_pct": 100.0 * (ref + gen) / len(rs),
        "top3_company_share_pct": top3,
        "mean_luminance": lum, "laplacian_var": sharp,
    }
    log("%-20s%11.3f%9d%9d%11.0f%%%11.0f%%%9.1f%9.1f"
        % (cond, f1, ref, gen, 100.0 * (ref + gen) / len(rs), top3, lum, sharp))
log("=" * 92)

if "l2_current" in summary:
    base = summary["l2_current"]["entity_f1"]
    log("")
    log("Change against the current pipeline (l2_current = %.3f):" % base)
    for cond in CONDITIONS:
        if cond in ("l0_control", "l2_current") or cond not in summary:
            continue
        log("  %-20s %+.3f" % (cond, summary[cond]["entity_f1"] - base))
    if "l0_control" in summary:
        log("")
        log("Ceiling for reference -- same documents undegraded: %.3f"
            % summary["l0_control"]["entity_f1"])

json.dump(summary, open(OUT, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
log("\n[SAVED] %s" % OUT)
