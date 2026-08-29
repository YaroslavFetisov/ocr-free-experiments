import os
import sys
sys.path.insert(0, ".")
import json
from PIL import Image
from src.evaluation.baselines.qwen2_vl_baseline import Qwen2VLStandardLoRAExtractor
from src.evaluation.metrics import calculate_entity_f1, calculate_anls


extractor = Qwen2VLStandardLoRAExtractor()

with open("results/benchmark_2082/metadata.json", "r", encoding="utf-8") as f:
    meta = json.load(f)

# Inspect samples across L0 to L5
sample_indices = [0, 1, 2, 3, 50, 51, 100, 101, 150, 200, 250]
for idx in sample_indices:
    if idx >= len(meta):
        continue
    item = meta[idx]
    img = Image.open(item["image_path"]).convert("RGB")
    pred = extractor.predict(img)
    gt = item["target_json"]
    f1_res = calculate_entity_f1(pred, gt)
    anls_val = calculate_anls(pred, gt)
    print(f"=== Sample [{idx}] ID: {item['id']} | Level: {item['degradation_level']} ===")
    print("  PRED:", json.dumps(pred, ensure_ascii=False))
    print("  GT:  ", json.dumps(gt, ensure_ascii=False))
    print(f"  F1: {f1_res['f1']*100:.1f}% | Precision: {f1_res['precision']*100:.1f}% | Recall: {f1_res['recall']*100:.1f}% | ANLS: {anls_val*100:.1f}%\n")
