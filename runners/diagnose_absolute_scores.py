# -*- coding: utf-8 -*-
"""
Why is zero-shot Qwen2-VL-2B at 0.34 on clean SROIE here and 0.94-0.95 in
Loem & Hosaka (2025)?

The same model, the same dataset. Four things differ, and this runner measures
the first three on clean (L0) receipts, one factor at a time:

  quantisation  4-bit NF4 here (12 GB GPU) vs full bf16
  resolution    max_pixels 768x768 here vs 1280x1280
  prefilter     our reading prefilter vs the raw scan
  metric        normalised exact match (benchmark Entity F1) vs a lenient,
                human-like judgement (src/evaluation/lenient_match.py)

The prompt is the fourth and is not varied: theirs is not published in a form
we can reproduce.

The fine-tuned Full Method is measured under the benchmark setting and under
the most favourable one, to see whether the gap is a property of the setting
rather than of the base model alone. Its adapter was trained on the 4-bit base,
so on the bf16 base it runs slightly off its training distribution.

Diagnostic only: nothing here is a benchmark number. Output:
results/absolute_scores_diagnostic.json. Resumable per image.
"""
import json
import os
import sys
import time

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF",
                      "roundup_power2_divisions:8,garbage_collection_threshold:0.8")
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)
os.chdir(_PROJECT_ROOT)

import gc
import torch
from PIL import Image
from transformers import AutoProcessor

from src.augmentations.degradations import apply_reading_prefilter
from src.evaluation.baselines.qwen2_vl_baseline import Qwen2VLZeroShotExtractor
from src.evaluation.baselines.qwen2_vl_full_method_extractor import Qwen2VLFullMethodExtractor
from src.evaluation.lenient_match import FIELDS, lenient_field_match, lenient_field_accuracy
from src.evaluation.metrics import calculate_anls, calculate_entity_f1
from src.evaluation.resume_io import atomic_json_dump, load_partial_predictions

N_DOCS = int(os.environ.get("N_DOCS", "50"))
PARTIAL_DIR = os.environ.get("PARTIAL_DIR", os.path.join("results", "abs_scores_partial"))
OUT_PATH = os.environ.get("OUT_PATH", os.path.join("results", "absolute_scores_diagnostic.json"))
MODEL = "Qwen/Qwen2-VL-2B-Instruct"
BENCH_PIXELS = 768 * 768
HIGH_PIXELS = 1280 * 1280

# name, model, 4-bit, max_pixels, prefilter
CONFIGS = [
    ("zeroshot_4bit_768_prefilter", "zeroshot", True, BENCH_PIXELS, True),   # = benchmark
    ("zeroshot_bf16_768_prefilter", "zeroshot", False, BENCH_PIXELS, True),
    ("zeroshot_bf16_1280_prefilter", "zeroshot", False, HIGH_PIXELS, True),
    ("zeroshot_bf16_1280_raw", "zeroshot", False, HIGH_PIXELS, False),       # closest to the paper
    ("method_4bit_768_prefilter", "method", True, BENCH_PIXELS, True),       # = benchmark
    ("method_bf16_1280_prefilter", "method", False, HIGH_PIXELS, True),
]


def log(message):
    print(message, flush=True)


def image_for(item, prefilter):
    path = item["image_path"]
    if not os.path.exists(path):
        alt = os.path.join("results", "benchmark_2082", "images", os.path.basename(path))
        if not os.path.exists(alt):
            raise FileNotFoundError(path)
        path = alt
    image = Image.open(path).convert("RGB")
    return apply_reading_prefilter(image) if prefilter else image


def build_extractor(kind, four_bit, max_pixels):
    if kind == "zeroshot":
        ex = Qwen2VLZeroShotExtractor(load_in_4bit=four_bit)
    else:
        ex = Qwen2VLFullMethodExtractor(load_in_4bit=four_bit)
    ex.load_model()
    if max_pixels != BENCH_PIXELS:
        # The extractors pin 768x768; the processor alone decides the resolution,
        # so swapping it changes nothing else about the model.
        ex.processor = AutoProcessor.from_pretrained(MODEL, min_pixels=65536, max_pixels=max_pixels)
        if getattr(ex.processor, "tokenizer", None) is not None:
            ex.processor.tokenizer.padding_side = "right"
    return ex


def score(records):
    n = len(records)
    out = {
        "n_docs": n,
        "entity_f1_benchmark": sum(calculate_entity_f1(r["prediction"], r["target_json"])["f1"]
                                   for r in records) / n,
        "anls": sum(calculate_anls(r["prediction"], r["target_json"]) for r in records) / n,
        "lenient_field_accuracy": sum(lenient_field_accuracy(r["prediction"], r["target_json"])
                                      for r in records) / n,
        "lenient_by_field": {},
    }
    for f in FIELDS:
        hits = [lenient_field_match(f, (r["prediction"] or {}).get(f) if isinstance(r["prediction"], dict) else None,
                                    r["target_json"][f]) for r in records if f in r["target_json"]]
        out["lenient_by_field"][f] = sum(hits) / max(1, len(hits))
    return out


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("This diagnostic measures the real model and needs the GPU.")
    os.makedirs(PARTIAL_DIR, exist_ok=True)
    with open(os.path.join("results", "benchmark_2082", "metadata.json"), encoding="utf-8") as f:
        docs = [s for s in json.load(f) if s.get("degradation_level") == "L0"][:N_DOCS]
    log("[DATA] %d clean (L0) receipts" % len(docs))

    report = {"question": "why zero-shot Qwen2-VL-2B scores 0.34 here vs 0.94-0.95 in Loem & Hosaka (2025)",
              "n_docs": len(docs), "configs": {}}
    for name, kind, four_bit, max_pixels, prefilter in CONFIGS:
        partial = os.path.join(PARTIAL_DIR, name + ".jsonl")
        done = load_partial_predictions(partial)
        todo = [d for d in docs if d["id"] not in done]
        log("\n=== %s: %d on disk, %d to run" % (name, len(done), len(todo)))
        if todo:
            ex = build_extractor(kind, four_bit, max_pixels)
            t0 = time.time()
            with open(partial, "a", encoding="utf-8") as sink:
                for i, item in enumerate(todo):
                    pred = ex.predict(image_for(item, prefilter))
                    rec = {"id": item["id"], "prediction": pred, "target_json": item["target_json"]}
                    done[rec["id"]] = rec
                    sink.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    sink.flush()
                    os.fsync(sink.fileno())
                    if (i + 1) % 10 == 0:
                        log("  %d/%d  %.1f s/doc" % (i + 1, len(todo), (time.time() - t0) / (i + 1)))
            ex.unload_model()
            del ex
            gc.collect()
            torch.cuda.empty_cache()
        records = [done[d["id"]] for d in docs]
        result = score(records)
        result.update({"model": kind, "load_in_4bit": four_bit, "max_pixels": max_pixels,
                       "prefilter": prefilter})
        report["configs"][name] = result
        atomic_json_dump(report, OUT_PATH)
        log("  F1 %.3f | ANLS %.3f | lenient %.3f | %s" % (
            result["entity_f1_benchmark"], result["anls"], result["lenient_field_accuracy"],
            " ".join("%s=%.2f" % kv for kv in result["lenient_by_field"].items())))

    log("\n%-32s %7s %7s %8s" % ("config", "F1", "ANLS", "lenient"))
    for name, r in report["configs"].items():
        log("%-32s %7.3f %7.3f %8.3f" % (name, r["entity_f1_benchmark"], r["anls"],
                                       r["lenient_field_accuracy"]))
    log("[SAVED] %s" % OUT_PATH)


if __name__ == "__main__":
    main()
