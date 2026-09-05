"""
Is the L4 collapse a preprocessing defect or a limit of Qwen2-VL's vision stack?

Every Qwen2-VL configuration scores 0.017-0.023 Entity F1 on L4, while the same
images give EasyOCR 0.187 (its second-best level) and Donut 0.467. The text on
those scans is therefore legible; something specific to Qwen2-VL fails. Two
measurements narrow it down:

  - image statistics say L4 is not the visually hardest level. After the
    readability prefilter, L4 keeps higher global contrast (0.409) and far more
    edge energy (1846) than L2 (0.139 / 78), yet scores five times worse. What
    L4 alone has is darkness: mean luminance 132 against 234 everywhere else.
  - the predictions are not refusals. The model fills 100% of the fields with a
    coherent, entirely invented receipt, and the top-3 merchant names cover 51%
    of L4 answers against 15-17% on L0/L1/L3. The vision pathway is off and the
    language prior is answering alone.

If darkness is the cause, normalising luminance before the model should recover
a large part of the score without retraining anything. Conditions, on L4 images,
zero-shot so that fine-tuning is not a confounder:

  l0_control        pristine L0 + prefilter          -- anchors the scale
  l4_current        L4 + prefilter                   -- what the benchmark does
  l4_no_prefilter   L4 untouched                     -- is the blur making it worse?
  l4_gamma          L4 + gamma lift + prefilter      -- global luminance only
  l4_clahe          L4 + CLAHE + prefilter           -- local contrast equalisation

    python runners/run_l4_ablation.py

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

from src.augmentations.degradations import apply_reading_prefilter
from src.evaluation.baselines.qwen2_vl_baseline import Qwen2VLZeroShotExtractor
from src.evaluation.metrics import compute_document_sample_metrics

N_DOCS = int(os.environ.get("N_DOCS", "60"))
PARTIAL = os.path.join(os.environ.get("PARTIAL_DIR", "results"),
                       "l4_ablation_predictions.jsonl")
OUT = os.environ.get("OUT_PATH", os.path.join("results", "l4_ablation_results.json"))
PREFILTER_SIGMA = 1.0


def gamma_lift(img):
    """Pull the midtones up to the luminance the other levels sit at.

    L4 darkens by 15% brightness and cuts contrast 20-40%. A per-image gamma
    chosen from the actual mean restores exposure without touching local
    structure, so it separates 'too dark' from 'detail destroyed'.
    """
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32).mean()
    target = 210.0
    if g <= 1.0:
        return img
    gamma = float(np.clip(np.log(target / 255.0) / np.log(max(g, 1.0) / 255.0), 0.25, 1.0))
    lut = np.array([((i / 255.0) ** gamma) * 255 for i in range(256)], dtype=np.uint8)
    return cv2.LUT(img, lut)


def clahe(img):
    """Local contrast equalisation on L only, so hue is untouched."""
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8)).apply(l)
    return cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2RGB)


def prefilter(img):
    # normalize_luminance=False pins this to the blur-only prefilter that was in
    # place when these results were produced. The exposure step this ablation
    # motivated now lives inside apply_reading_prefilter, so leaving the default
    # on would apply gamma twice in the l4_gamma condition and silently change
    # what l4_current means.
    # adaptive=False for the same reason: the sharpness branch was added after these
    # numbers were produced. It would not fire on L4 (variance 1139, far above the
    # floor), but pinning it keeps the record exact rather than accidentally correct.
    return apply_reading_prefilter(img, sigma=PREFILTER_SIGMA,
                                   normalize_luminance=False, adaptive=False)


# level the image is taken from -> transform applied before the model
CONDITIONS = {
    "l0_control":      ("L0", [prefilter]),
    "l4_current":      ("L4", [prefilter]),
    "l4_no_prefilter": ("L4", []),
    "l4_gamma":        ("L4", [gamma_lift, prefilter]),
    "l4_clahe":        ("L4", [clahe, prefilter]),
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
            pred = extractor.predict(Image.fromarray(arr))
            rec = {"cond": cond, "id": doc, "level": level, "prediction": pred,
                   "target_json": m.get("target_json", {})}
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
log("=" * 78)
log("%-18s%11s%9s%9s%12s%12s" % ("умова", "Entity F1", "відмов", "шаблон",
                                 "зір вимк.", "топ-3 комп."))
log("=" * 78)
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
    summary[cond] = {
        "n": len(rs), "level": CONDITIONS[cond][0], "entity_f1": f1,
        "refusals": ref, "generic": gen,
        "vision_dropout_pct": 100.0 * (ref + gen) / len(rs),
        "top3_company_share_pct": top3,
    }
    log("%-18s%11.3f%9d%9d%11.0f%%%11.0f%%"
        % (cond, f1, ref, gen, 100.0 * (ref + gen) / len(rs), top3))
log("=" * 78)

if "l4_current" in summary:
    base = summary["l4_current"]["entity_f1"]
    log("")
    log("Зміна відносно поточного конвеєра (l4_current = %.3f):" % base)
    for cond in ("l4_no_prefilter", "l4_gamma", "l4_clahe"):
        if cond in summary:
            log("  %-18s %+.3f" % (cond, summary[cond]["entity_f1"] - base))
    if "l0_control" in summary:
        log("")
        log("Стеля для порівняння — той самий документ без деградації: %.3f"
            % summary["l0_control"]["entity_f1"])

json.dump(summary, open(OUT, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
log("\n[SAVED] %s" % OUT)
