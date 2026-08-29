import json

with open("results/baseline_metrics.json", "r", encoding="utf-8") as f:
    data = json.load(f)

for k, v in data.get("models", {}).items():
    print(f"\n==================== {v.get('model_name', k)} ====================")
    rep = v.get("report", {})
    by_level = rep.get("metrics_by_degradation_level", {})
    for lvl, metrics in by_level.items():
        f1 = metrics.get("entity_f1", 0.0) * 100
        anls = metrics.get("anls", 0.0) * 100
        print(f"  {lvl} -> Entity F1: {f1:5.1f}% | ANLS: {anls:5.1f}%")

