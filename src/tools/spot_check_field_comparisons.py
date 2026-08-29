import json
import os
import sys
sys.path.insert(0, os.path.abspath("."))
import torch
from PIL import Image
from src.evaluation.baselines import DonutDocumentExtractor, Qwen2VLStandardLoRAExtractor, CascadeOCRExtractor

from src.evaluation.metrics import normalize_text_value, calculate_entity_f1

with open("results/benchmark_2082/metadata.json", "r", encoding="utf-8") as f:
    benchmark = json.load(f)

l0_samples = [s for s in benchmark if s.get("degradation_level") == "L0"][:5]

donut = DonutDocumentExtractor()
qwen = Qwen2VLStandardLoRAExtractor()
cascade = CascadeOCRExtractor()

print("="*90)
print("GROUND TRUTH VS PREDICTIONS SPOT-CHECK (5 SAMPLES)")
print("="*90)

for idx, s in enumerate(l0_samples):
    img_path = s["image_path"]
    if not os.path.exists(img_path):
        img_path = os.path.join("results/benchmark_2082/images", os.path.basename(img_path))
    img = Image.open(img_path).convert("RGB")
    gt = s.get("target_json", {})
    
    p_cascade = cascade.predict(img)
    p_donut = donut.predict(img)
    p_qwen = qwen.predict(img)
    
    print(f"\n[SAMPLE {idx+1}: {s['id']}]")
    print(f"  GT:      {gt}")
    print(f"  CASCADE: {p_cascade}")
    print(f"  DONUT:   {p_donut}")
    print(f"  QWEN:    {p_qwen}")
    
    # Check field match comparisons
    for field in ["company", "date", "address", "total"]:
        gt_v = normalize_text_value(gt.get(field, ""))
        d_v = normalize_text_value(p_donut.get(field, ""))
        q_v = normalize_text_value(p_qwen.get(field, ""))
        c_v = normalize_text_value(p_cascade.get(field, ""))
        print(f"    Field '{field}':")
        print(f"      GT:      '{gt_v}'")
        print(f"      CASCADE: '{c_v}' (Match: {gt_v == c_v})")
        print(f"      DONUT:   '{d_v}' (Match: {gt_v == d_v})")
        print(f"      QWEN:    '{q_v}' (Match: {gt_v == q_v})")
