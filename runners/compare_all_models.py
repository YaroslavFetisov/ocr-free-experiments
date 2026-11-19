"""
Merges the zero-shot Baseline 0 report into the main benchmark results and prints the
full comparison table plus the statistical tests.

Kept separate from the notebook so the comparison can be regenerated from saved reports
without re-running any inference.
"""
import io
import json
import os
import sys

# Runners live in runners/ but address the project by its root: every path in this
# file ("results/...", "src/...") is written relative to experiments/. Resolve that
# root from __file__ and move there, so the runner behaves the same whether it is
# launched from the project root, from runners/, or by the notebook.
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)
os.chdir(_PROJECT_ROOT)

from src.evaluation.statistical_testing import (
    compute_paired_wilcoxon_test,
    compute_paired_quality_test,
    compute_bootstrap_rdi_ci,
)

MAIN = os.environ.get("BENCH", os.path.join("results", "final_benchmark_results.json"))
ZERO = os.environ.get("ZERO", os.path.join("results", "zeroshot_baseline_results.json"))
OUT_STATS = os.environ.get("OUT_STATS", os.path.join("results", "hypothesis_h1_statistical_tests.json"))

data = json.load(io.open(MAIN, encoding="utf-8"))
if os.path.exists(ZERO):
    # Fill in only what the main report lacks. A plain .update() would let the
    # separate zero-shot file overwrite a model the main benchmark already scored,
    # which silently mixed an un-prefiltered baseline into an otherwise prefiltered
    # table and made every comparison against it meaningless.
    extra = json.load(io.open(ZERO, encoding="utf-8"))
    for k, v in extra.items():
        if k in data:
            print(f"[SKIP] {k} already present in {MAIN} -- keeping that one")
        else:
            data[k] = v
else:
    print(f"[WARN] {ZERO} not found -- zero-shot rows will be missing")

LEVELS = ["L0", "L1", "L2", "L3", "L4", "L5"]
order = sorted(k for k in data if isinstance(data[k], dict) and "overall_summary" in data[k])

print("=" * 108)
_lv0 = data[order[0]]["metrics_by_degradation_level"] if order else {}
_per_level = _lv0.get("L0", {}).get("count", 0)
print(f"ПОРІВНЯННЯ МОДЕЛЕЙ ({_per_level * len(LEVELS)} зразків, {_per_level} на рівень)")
print("=" * 108)
head = f"{'модель':<26}{'macro F1':>9}{'ANLS':>7}" + "".join(f"{L:>8}" for L in LEVELS) + f"{'RDI_L3':>9}{'ок?':>6}"
print(head)
print("-" * len(head))
for k in order:
    o = data[k]["overall_summary"]
    lv = data[k]["metrics_by_degradation_level"]
    row = f"{k:<26}{o['macro_entity_f1']:>9.4f}{o['macro_anls']:>7.3f}"
    row += "".join(f"{lv[L]['entity_f1']:>8.3f}" if L in lv else f"{'-':>8}" for L in LEVELS)
    # Reports saved before the flag existed simply lack the field, and a missing field
    # must not read as "invalid" -- recompute it from the per-level scores instead.
    degraded = [lv[L]["entity_f1"] for L in LEVELS
                if L != "L0" and lv.get(L, {}).get("count", 0) > 0]
    valid = bool(degraded) and lv.get("L0", {}).get("entity_f1", 0.0) >= max(degraded)
    row += f"{o['rdi_l3_f1']:>8.1f}%" + f"{('так' if valid else 'НІ'):>6}"
    print(row)

print()
print("Seen vs Unseen компанії (F1)")
print("-" * 56)
print(f"{'модель':<26}{'seen':>9}{'unseen':>9}{'розрив':>10}")
for k in order:
    su = data[k].get("seen_unseen_analysis") or {}
    if not su:
        continue
    s = su["seen_companies_summary"]["macro_entity_f1"]
    u = su["unseen_companies_summary"]["macro_entity_f1"]
    print(f"{k:<26}{s:>9.4f}{u:>9.4f}{s - u:>+10.4f}")

print()
print("=" * 108)
print("СТАТИСТИЧНІ ТЕСТИ (парний Вілкоксон на падінні L0 -> L3)")
print("=" * 108)
comparisons = [
    ("Чи допомогло донавчання: FullMethod vs ZeroShot", "0_Qwen2VL_ZeroShot", "6_Ours_FullMethod"),
    ("H1: FullMethod vs StandardLoRA", "3_Qwen2VL_StandardLoRA", "6_Ours_FullMethod"),
    # H2 isolates the loss: both sides carry standard language-only LoRA, so the
    # geometry-aware objective is the only thing that differs. This pair was
    # missing, which is why H2 had no test at all.
    ("H2: GeoLoss vs StandardLoRA", "3_Qwen2VL_StandardLoRA", "5_Qwen2VL_GeoLoss"),
    ("Абляція A: FullMethod vs CrossModalLoRA", "4_Qwen2VL_CrossModalLoRA", "6_Ours_FullMethod"),
    ("Абляція B: FullMethod vs GeoLoss", "5_Qwen2VL_GeoLoss", "6_Ours_FullMethod"),
    # Run 5, declared in notes/HYPOTHESES.md before training. The first pair is the
    # one that answers the question: same adapters, the corrected geometry term
    # is the only difference.
    ("Прогін 5: SkipGeo vs CrossModalLoRA", "4_Qwen2VL_CrossModalLoRA", "7_Ours_FullMethod_SkipGeo"),
    ("Прогін 5: SkipGeo vs StandardLoRA", "3_Qwen2VL_StandardLoRA", "7_Ours_FullMethod_SkipGeo"),
    ("Прогін 5: SkipGeo vs FullMethod", "6_Ours_FullMethod", "7_Ours_FullMethod_SkipGeo"),
]
stats = {}
for name, bk, mk in comparisons:
    if bk not in data or mk not in data:
        print(f"\n[SKIP] {name}: немає {bk if bk not in data else mk}")
        continue
    r = compute_paired_wilcoxon_test(data[bk]["detailed_samples"], data[mk]["detailed_samples"])
    stats[name] = r
    print(f"\n{name}")
    print(f"   N пар={r['n_paired_total']}  ефективне N={r['effective_n']}  нічиїх={r['n_ties']}")
    print(f"   падіння: baseline={r['mean_baseline_drop']:+.4f}  метод={r['mean_method_drop']:+.4f}"
          f"  різниця={r['drop_reduction']:+.4f}")
    print(f"   W={r['statistic']:.1f}  p={r['p_value']:.4e}  значуще@0.01={r['significant_at_01']}")

print()
print("=" * 108)
print("ОГОЛОШЕНИЙ ТЕСТ (HYPOTHESES.md): парний Вілкоксон на абсолютній якості, ANLS")
print("=" * 108)
print("Падіння вище показане описово: воно зменшується і тоді, коли модель гірше")
print("читає чистий скан, тому критерієм гіпотези не є.")
for name, bk, mk in comparisons:
    if bk not in data or mk not in data:
        continue
    levels = ["L3"] if name.startswith("H2") else ["L1", "L2", "L3"]
    r = compute_paired_quality_test(data[bk]["detailed_samples"],
                                    data[mk]["detailed_samples"],
                                    metric="anls", levels=levels)
    stats[name + " [ANLS]"] = r
    print(f"\n{name}   рівні={'+'.join(r['levels'])}")
    print(f"   N пар={r['n_paired_total']}  ефективне N={r['effective_n']}  нічиїх={r['n_ties']}")
    print(f"   ANLS: база={r['mean_baseline']:.4f}  метод={r['mean_method']:.4f}"
          f"  приріст={r['improvement']:+.4f}")
    print(f"   W={r['statistic']:.1f}  p={r['p_value']:.4e}  значуще@0.05={r['significant_at_05']}")

print()
print("Bootstrap 95% CI для RDI_L3")
print("-" * 56)
for k in order:
    ci = compute_bootstrap_rdi_ci(data[k]["detailed_samples"])
    stats.setdefault("bootstrap_rdi_l3", {})[k] = ci
    print(f"  {k:<26}{ci['rdi_mean']:>8.2f}%  CI=[{ci['ci_lower_95']:.2f}, {ci['ci_upper_95']:.2f}]")

json.dump(stats, io.open(OUT_STATS, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
print(f"\n[SAVED] {OUT_STATS}")
