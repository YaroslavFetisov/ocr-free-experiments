"""
Publication figures (300 DPI). Defaults to run 4, the confirmatory run.

Standalone process, not a notebook cell: the long-lived Jupyter kernel is what
served a stale evaluator out of its module cache during run 1, and the plotting
cell it replaces still pointed at results/final_benchmark_results.json (run 1,
unfiltered) while silently dropping the 7th model, because it zipped 7 series
against 6 style entries.

The defaults below were still run 2's files after run 4 shipped, which is how
the H1 caption came to cite p = 0.083 (run 3's pilot number for a retired test)
no matter which STATS file a caller actually passed: the smoke test that starts
every entry point with no arguments runs against these defaults, so a stale
default here fails the same way a stale RUN_TAG does elsewhere in this project.

Reads:
    results/final_benchmark_run4.json
    results/hypothesis_run4.json
Writes:
    results/plots_run4/*.png

Override the inputs with env BENCH / STATS and the output directory with OUT_DIR
to build the figures for a different run.

    python runners/make_publication_plots.py
"""

import os
import json
import sys

# Runners live in runners/ but address the project by its root: every path in this
# file ("results/...", "src/...") is written relative to experiments/. Resolve that
# root from __file__ and move there, so the runner behaves the same whether it is
# launched from the project root, from runners/, or by the notebook.
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)
os.chdir(_PROJECT_ROOT)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BENCH = os.environ.get("BENCH", "results/final_benchmark_run4.json")
STATS = os.environ.get("STATS", "results/hypothesis_run4.json")
OUT_DIR = os.environ.get("OUT_DIR", "results/plots_run4")

DPI = 300
LEVELS = ["L0", "L1", "L2", "L3", "L4", "L5"]
LEVEL_LABELS = [
    "$L_0$\nчистий",
    "$L_1$\nнахил+\nрозмиття",
    "$L_2$\nmotion+\nдефокус",
    "$L_3$\nзім'яття+\nперспектива",
    "$L_4$\nконтраст+\nтіні",
    "$L_5$\nкомбіно-\nваний",
]

# --- chart chrome (dataviz skill, light surface) ---------------------------
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"

# --- categorical assignment -----------------------------------------------
# Colour follows the entity: every model keeps its hue in every figure.
# All seven together FAIL the all-pairs gates, so the degradation figure is
# faceted into two panels and each panel's subset was validated on its own with
# scripts/validate_palette.py --pairs all:
#   ablation panel  #2a78d6,#eb6834,#1baf7a,#4a3aa7  -> PASS (worst CVD 9.2)
#   reference panel #eda100,#e87ba4,#008300          -> PASS (worst CVD 16.2)
# Aqua, yellow and magenta sit below 3:1 on this surface, so the relief rule
# applies: every series is direct-labelled and carries its own marker shape.
ABLATION = [
    ("6_Ours_FullMethod",       "Повний метод (Ours)",        "#2a78d6", "o", 2.6),
    ("4_Qwen2VL_CrossModalLoRA", "Абляція A — Cross-Modal LoRA", "#1baf7a", "s", 1.9),
    ("5_Qwen2VL_GeoLoss",       "Абляція B — GeoLoss",         "#4a3aa7", "^", 1.9),
    ("3_Qwen2VL_StandardLoRA",  "Baseline 3 — Standard LoRA",  "#eb6834", "D", 1.9),
]
REFERENCE = [
    ("2_Donut_Base",      "Baseline 2 — Donut (SROIE)",   "#008300", "v", 1.9),
    ("1_Cascade_EasyOCR", "Baseline 1 — каскад EasyOCR",  "#eda100", "P", 1.9),
    ("0_Qwen2VL_ZeroShot", "Baseline 0 — Qwen2-VL zero-shot", "#e87ba4", "X", 1.9),
]
ALL_MODELS = ABLATION + REFERENCE

ACCENT = "#2a78d6"          # the proposed method
NEUTRAL = "#b9b8b1"         # de-emphasis for magnitude figures
NEUTRAL_2 = "#86b6ef"       # lighter step of the accent hue (dumbbell "before")


def style_axes(ax, xgrid=False):
    """Recessive grid and axes; the data carries the ink."""
    ax.set_facecolor(SURFACE)
    ax.grid(True, axis="x" if xgrid else "y", color=GRID, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
        ax.spines[side].set_linewidth(0.8)
    ax.tick_params(colors=MUTED, labelsize=8.5, length=3, width=0.8)
    for lbl in ax.get_xticklabels() + ax.get_yticklabels():
        lbl.set_color(INK_2)


def new_fig(w, h):
    fig = plt.figure(figsize=(w, h), dpi=DPI, facecolor=SURFACE)
    return fig


def titled(fig, title, subtitle, top=0.80, y_title=0.965, y_sub=0.905):
    """Figure-level title block. Axes titles collide with a two-line subtitle."""
    fig.text(0.012, y_title, title, fontsize=12.5, color=INK, ha="left", va="top")
    fig.text(0.012, y_sub, subtitle, fontsize=8.2, color=MUTED, ha="left", va="top",
             linespacing=1.45)
    fig.subplots_adjust(top=top)


def save(fig, name):
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, name)
    fig.savefig(path, dpi=DPI, facecolor=SURFACE, bbox_inches="tight", pad_inches=0.22)
    plt.close(fig)
    print("  wrote %s" % path)
    return path


# ---------------------------------------------------------------------------
# Figure 1: degradation curves, faceted
# ---------------------------------------------------------------------------
H1_ANLS_KEY = "H1: FullMethod vs StandardLoRA [ANLS]"


def format_h1_caption(stats, key=H1_ANLS_KEY, alpha=0.05):
    """One sentence on the declared H1 test, read from the stats file every time.

    The two captions below used to say "p = 0.083" as a literal string, which
    was run 3's pilot number for a different (Entity-F1 drop) test. It could
    not update when a fresh STATS file was passed in because nothing here ever
    read the file for it. Recompute it from `stats` on every call instead.
    """
    p = stats[key]["p_value"]
    verdict = "значущий на рівні $\\alpha = %.2g$" % alpha if p < alpha \
        else "статистично не значущий (поріг $\\alpha = %.2g$)" % alpha
    return "Заявлений тест ($H_1$, ANLS, $L_1 \\dots L_3$): $p = %.2g$, ефект %s." \
        % (p, verdict)


def format_sample_caption(bench, key="6_Ours_FullMethod"):
    """How many images the report scored, read from the report itself."""
    counts = [m["count"] for m in bench[key]["metrics_by_degradation_level"].values()]
    if len(set(counts)) != 1:
        raise ValueError("unequal samples per level: %s" % counts)
    return "%d зразків (%d на рівень)" % (sum(counts), counts[0])


def fig_degradation_curves(bench, stats):
    fig = new_fig(9.0, 9.4)
    axes = fig.subplots(3, 1, sharex=True,
                        gridspec_kw={"height_ratios": [3.0, 3.0, 1.5]})

    def f1(key):
        return [bench[key]["metrics_by_degradation_level"][l]["entity_f1"] * 100
                for l in LEVELS]

    panels = [
        (axes[0], ABLATION,
         "А. Матриця абляцій Qwen2-VL-2B — одна базова модель, адаптовано $<1\\%$ ваг"),
        (axes[1], REFERENCE, "Б. Зовнішні системи порівняння"),
    ]
    # The four ablation curves nearly coincide, so peak annotations collide and
    # say nothing. Identity is carried by the legend plus a distinct marker
    # shape per series (which also survives grayscale printing); the relief for
    # the sub-3:1 hues is the table view in ROADMAP section 2.2.
    for ax, group, title in panels:
        style_axes(ax)
        for key, label, color, marker, lw in group:
            ax.plot(range(len(LEVELS)), f1(key), marker=marker, color=color,
                    linewidth=lw, markersize=6.5, label=label,
                    markeredgecolor=SURFACE, markeredgewidth=1.0, zorder=4)
        ax.set_title(title, fontsize=9.5, color=INK, loc="left", pad=7)
        ax.set_ylabel("Entity F1, %", fontsize=9, color=INK_2)
        ax.legend(loc="upper right", frameon=False, fontsize=8,
                  labelcolor=INK_2, handlelength=2.4)
        ax.set_ylim(-2, 76)

    # Panel C: the contribution itself, at its true scale.
    ax = axes[2]
    style_axes(ax)
    deltas = [a - b for a, b in zip(f1("6_Ours_FullMethod"),
                                    f1("3_Qwen2VL_StandardLoRA"))]
    ax.axhline(0, color=AXIS, linewidth=0.9, zorder=2)
    ax.bar(range(len(LEVELS)), deltas, width=0.5,
           color=[ACCENT if d >= 0 else "#e34948" for d in deltas], zorder=3)
    for i, d in enumerate(deltas):
        ax.annotate("%+.1f" % d, (i, d), textcoords="offset points",
                    xytext=(0, 4 if d >= 0 else -11), ha="center",
                    fontsize=8, color=INK_2)
    ax.set_title("В. Внесок методу: повний метод мінус Standard LoRA, "
                 "відсоткові пункти", fontsize=9.5, color=INK, loc="left", pad=7)
    ax.set_ylabel("$\\Delta$ F1, п.п.", fontsize=9, color=INK_2)
    ax.set_ylim(min(deltas) - 1.6, max(deltas) + 2.4)

    axes[2].set_xticks(range(len(LEVELS)))
    axes[2].set_xticklabels(LEVEL_LABELS, fontsize=8)
    axes[2].set_xlabel("Рівень деградації документа", fontsize=9, color=INK_2)

    titled(fig,
           "Криві стійкості: Entity F1 за рівнями деградації $L_0 \\dots L_5$",
           format_sample_caption(bench) + ", SROIE Task 3. Рівні $L_1 \\dots L_4$ — різні "
           "типи спотворень, а не зростаюча важкість; $L_5$ — комбінований.\n"
           "Крива тут описова (Entity F1); " + format_h1_caption(stats),
           top=0.885, y_title=0.985, y_sub=0.955)
    fig.subplots_adjust(hspace=0.20)
    return save(fig, "robustness_curves_f1.png")


# ---------------------------------------------------------------------------
# Figure 2: macro F1 comparison
# ---------------------------------------------------------------------------
def fig_macro_f1(bench):
    rows = sorted(
        ((label, bench[key]["overall_summary"]["macro_entity_f1"], key)
         for key, label, _c, _m, _lw in ALL_MODELS),
        key=lambda r: r[1])

    fig = new_fig(8.4, 4.6)
    ax = fig.subplots()
    style_axes(ax, xgrid=True)

    ys = list(range(len(rows)))
    for y, (label, val, key) in zip(ys, rows):
        accent = key == "6_Ours_FullMethod"
        ax.barh(y, val, height=0.58, zorder=3,
                color=ACCENT if accent else NEUTRAL)
        ax.text(val + 0.007, y, "%.4f" % val, va="center", ha="left",
                fontsize=8.5, color=INK if accent else INK_2,
                fontweight="bold" if accent else "normal")

    ax.set_yticks(ys)
    ax.set_yticklabels([r[0] for r in rows], fontsize=8.5)
    ax.set_xlim(0, max(r[1] for r in rows) * 1.14)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_xlabel("Macro Entity F1 (усереднено по $L_0 \\dots L_5$)",
                  fontsize=9.5, color=INK_2)

    titled(fig, "Загальна якість вилучення сутностей",
           "Donut донавчений безпосередньо на SROIE і має задачо-специфічний декодер; "
           "Qwen2-VL — модель загального\nпризначення з адаптацією $<1\\%$ ваг. "
           "Це різні вагові категорії, порівняння наведене як контекст.",
           top=0.79)
    return save(fig, "macro_f1_comparison.png")


# ---------------------------------------------------------------------------
# Figure 3: RDI with bootstrap CI
# ---------------------------------------------------------------------------
def fig_rdi_ci(stats):
    boot = stats["bootstrap_rdi_l3"]
    rows = sorted(
        ((label, boot[key]["rdi_mean"], boot[key]["ci_lower_95"],
          boot[key]["ci_upper_95"], key)
         for key, label, _c, _m, _lw in ALL_MODELS),
        key=lambda r: r[1])

    fig = new_fig(8.4, 4.6)
    ax = fig.subplots()
    style_axes(ax, xgrid=True)

    ax.axvline(100, color=AXIS, linewidth=1.0, linestyle="--", zorder=1)
    ax.text(99, len(rows) - 0.52, "100% — повне збереження якості",
            fontsize=7.8, color=MUTED, ha="right", va="center")

    for y, (label, mean, lo, hi, key) in enumerate(rows):
        accent = key == "6_Ours_FullMethod"
        color = ACCENT if accent else NEUTRAL
        ax.plot([lo, hi], [y, y], color=color, linewidth=2.4,
                solid_capstyle="round", zorder=3)
        ax.plot([mean], [y], marker="o", markersize=8, color=color,
                markeredgecolor=SURFACE, markeredgewidth=1.4, zorder=4)
        ax.text(hi + 1.6, y, "%.1f%%" % mean, va="center", ha="left",
                fontsize=8.5, color=INK if accent else INK_2,
                fontweight="bold" if accent else "normal")

    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows], fontsize=8.5)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_xlim(40, 118)
    ax.set_xlabel("$\\text{RDI}_{L_3}$, % (95% bootstrap CI, 2000 ітерацій)",
                  fontsize=9.5, color=INK_2)

    titled(fig, "Індекс збереження стійкості $\\text{RDI}_{L_3}$",
           "Довірчі інтервали перетинаються; RDI тут описовий і не є критерієм "
           "гіпотез (знаменник невалідний, HYPOTHESES.md).\n" + format_h1_caption(stats),
           top=0.79)
    return save(fig, "rdi_l3_bootstrap_ci.png")


# ---------------------------------------------------------------------------
# Figure 4: effect of company-balanced sampling (before -> after)
# ---------------------------------------------------------------------------
BALANCING = [
    # label,           seen r1, seen r2, unseen r1, unseen r2
    ("Standard LoRA",   0.316, 0.280, 0.243, 0.248),
    ("Cross-Modal LoRA", 0.355, 0.296, 0.247, 0.253),
    ("GeoLoss",         0.313, 0.277, 0.242, 0.255),
    ("Повний метод",    0.363, 0.321, 0.250, 0.253),
]


def fig_balancing():
    fig = new_fig(8.8, 4.0)
    axes = fig.subplots(1, 2, sharey=True)

    panels = [
        (axes[0], 1, 2, "Знайомі компанії (seen, 62% тесту)"),
        (axes[1], 3, 4, "Незнайомі компанії (unseen)"),
    ]

    for ax, i_before, i_after, title in panels:
        style_axes(ax, xgrid=True)
        for y, row in enumerate(BALANCING):
            before, after = row[i_before], row[i_after]
            ax.plot([before, after], [y, y], color=AXIS, linewidth=1.6, zorder=2)
            ax.plot([before], [y], marker="o", markersize=7.5, color=NEUTRAL_2,
                    markeredgecolor=SURFACE, markeredgewidth=1.2, zorder=3)
            ax.plot([after], [y], marker="o", markersize=8.5, color=ACCENT,
                    markeredgecolor=SURFACE, markeredgewidth=1.2, zorder=4)
            ax.annotate("%+.3f" % (after - before),
                        (max(before, after), y), textcoords="offset points",
                        xytext=(9, 0), va="center", fontsize=8, color=INK_2)
        ax.set_yticks(range(len(BALANCING)))
        ax.set_yticklabels([r[0] for r in BALANCING], fontsize=8.5)
        ax.set_ylim(-0.6, len(BALANCING) - 0.4)
        ax.set_xlim(0.20, 0.42)
        ax.set_title(title, fontsize=9.5, color=INK, loc="left", pad=8)
        ax.set_xlabel("Entity F1", fontsize=9, color=INK_2)

    handles = [
        plt.Line2D([], [], marker="o", markersize=7.5, color=NEUTRAL_2,
                   linestyle="none", label="прогін 1 (без балансування)"),
        plt.Line2D([], [], marker="o", markersize=8.5, color=ACCENT,
                   linestyle="none", label="прогін 2 ($\\alpha = 0.5$)"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False,
               fontsize=8.5, labelcolor=INK_2, bbox_to_anchor=(0.5, -0.02))

    titled(fig, "Ефект балансування компаній при семплюванні",
           "Якість на незнайомих компаніях зросла в усіх чотирьох конфігураціях, "
           "на знайомих — впала: просідання\nmacro F1 пояснюється зникненням "
           "зазубрювання мерчантів, а не втратою вміння читати документ.\n"
           "Обидві панелі в одному масштабі осі $x$.",
           top=0.75, y_title=0.975, y_sub=0.915)
    fig.subplots_adjust(wspace=0.07, bottom=0.20)
    return save(fig, "company_balancing_effect.png")


def main():
    with open(BENCH, "r", encoding="utf-8") as f:
        bench = json.load(f)
    with open(STATS, "r", encoding="utf-8") as f:
        stats = json.load(f)

    missing = [k for k, _l, _c, _m, _lw in ALL_MODELS if k not in bench]
    if missing:
        raise KeyError("[FAIL-FAST] benchmark is missing: %s" % missing)

    print("Publication figures at %d DPI -> %s/" % (DPI, OUT_DIR))
    fig_degradation_curves(bench, stats)
    fig_macro_f1(bench)
    fig_rdi_ci(stats)
    fig_balancing()
    print("done: 4 figures")


if __name__ == "__main__":
    main()
