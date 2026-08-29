import json
import re
from src.evaluation.metrics import normalize_text_value, calculate_entity_f1

with open("results/baseline_metrics.json", "r", encoding="utf-8") as f:
    data = json.load(f)

# Let's inspect ground truth vs predictions in detail
donut_report = data["models"]["donut_base_sroie"]["report"]
print("Donut Overall Summary:", donut_report.get("overall_summary", {}))

# Let's check sample predictions if saved, or inspect first 10 samples from benchmark on L0
with open("results/benchmark_2082/metadata.json", "r", encoding="utf-8") as f:
    benchmark = json.load(f)

l0_samples = [s for s in benchmark if s.get("degradation_level") == "L0"][:10]
for idx, s in enumerate(l0_samples):
    gt = s.get("target_json", {})
    print(f"\n--- Sample {idx+1} ({s['id']}) ---")
    print("  Ground Truth:", gt)
