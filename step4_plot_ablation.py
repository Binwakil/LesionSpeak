"""
STEP 4: Generate ablation figures
Run from: /data/Projects/llava-tumor-baseline/LesionSpeak_SERA/

Produces two figures:
  fig_ablation_text.pdf   — Text hint ablation (9 model groups)
  fig_ablation_contour.pdf — Contour ablation comparison
"""

import json, subprocess
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

ROOT    = Path("/data/Projects/llava-tumor-baseline/LesionSpeak_SERA")
PRED    = ROOT / "outputs/predictions"
OUT_DIR = ROOT / "outputs/figures_v3"
OUT_DIR.mkdir(exist_ok=True)

# ── Load all results ───────────────────────────────────────────────────────────
def load_eval(path):
    try:
        with open(path) as f: return json.load(f)
    except: return None

# Existing results
r = {
    "LesionSpeak\n(no hint)":         load_eval(PRED / "eval_results_final.json"),
    "LS-Lat":                          load_eval(PRED / "ablation_eval_lat_only.json"),
    "LS-Mod":                          load_eval(PRED / "ablation_eval_mod_only.json"),
    "LS-Class":                        load_eval(PRED / "ablation_eval_class_only.json"),
    "LesionSpeak-LA\n(oracle)":        load_eval(PRED / "eval_results_hint.json"),
    "LS-LA+V\n(Full)":                 load_eval(PRED / "ablation_eval_contour_full.json"),
    "LS-LA+V\n(Lat)":                  load_eval(PRED / "ablation_eval_contour_lat.json"),
    "LS-LA+V\n(Mod)":                  load_eval(PRED / "ablation_eval_contour_mod.json"),
    "LS-LA+V\n(Class)":                load_eval(PRED / "ablation_eval_contour_class.json"),
}

# Filter out missing
r = {k: v for k, v in r.items() if v is not None}
print(f"Loaded results for: {list(r.keys())}")

# ── Color scheme ──────────────────────────────────────────────────────────────
COLORS = {
    "LesionSpeak\n(no hint)":   "#F0AB00",   # amber — baseline
    "LS-Lat":                    "#7EC8E3",   # light blue
    "LS-Mod":                    "#4A90D9",   # medium blue
    "LS-Class":                  "#1B5E9E",   # dark blue
    "LesionSpeak-LA\n(oracle)":  "#2C7A3A",   # green — best text
    "LS-LA+V\n(Full)":           "#1A4D2E",   # dark green — best visual
    "LS-LA+V\n(Lat)":            "#A8D5BA",   # light green
    "LS-LA+V\n(Mod)":            "#5CB87A",   # medium green
    "LS-LA+V\n(Class)":          "#2D8A50",   # medium-dark green
}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "figure.dpi": 150,
})

# ── FIG 1: Full ablation bar chart (ROUGE-L and BERTScore) ────────────────────
def fig_ablation_main():
    models = list(r.keys())
    rouge  = [r[m].get("ROUGE-L", 0) for m in models]
    bert   = [r[m].get("BERTScore-F1", 0) for m in models]
    bleu1  = [r[m].get("BLEU-1", 0) for m in models]
    colors = [COLORS.get(m, "#999") for m in models]

    x = np.arange(len(models))
    w = 0.28

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    for ax, vals, metric in zip(axes, [bleu1, rouge, bert],
                                 ["BLEU-1", "ROUGE-L", "BERTScore-F1"]):
        bars = ax.bar(x, vals, w*2.5, color=colors, edgecolor="white", linewidth=0.5)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width()/2, v + 0.3,
                    f"{v:.1f}", ha="center", va="bottom", fontsize=8)
        # Highlight best
        best_i = int(np.argmax(vals))
        bars[best_i].set_edgecolor("#111")
        bars[best_i].set_linewidth(2.0)

        ax.set_xticks(x)
        ax.set_xticklabels(models, fontsize=8.5)
        ax.set_ylabel(metric, fontsize=11)
        ax.set_title(metric, fontsize=12, fontweight="bold")
        ax.set_ylim(0, max(vals) * 1.2)
        ax.set_axisbelow(True)

        # Separator line between text and contour groups
        if len(models) > 5:
            ax.axvline(4.5, color="#aaa", linestyle=":", linewidth=1.2)
            ax.text(2.0, max(vals)*1.12, "← Text hints", ha="center",
                    fontsize=8, color="#666", style="italic")
            ax.text(6.5, max(vals)*1.12, "Visual contour →", ha="center",
                    fontsize=8, color="#666", style="italic")

    fig.suptitle(
        "LesionSpeak Ablation Study\n"
        "All models tested on plain image only (no hint/contour at inference)",
        fontsize=13, y=1.02
    )
    plt.tight_layout()

    for ext in ["pdf", "png"]:
        fig.savefig(OUT_DIR / f"fig_ablation_full.{ext}", dpi=200,
                    bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("✓ fig_ablation_full")


# ── FIG 2: Text vs Contour grouped comparison ─────────────────────────────────
def fig_text_vs_contour():
    """Side-by-side: text hint family vs contour family, same hint component."""
    pairs = [
        ("No hint",   "LesionSpeak\n(no hint)",  None),
        ("Lat only",  "LS-Lat",                  "LS-LA+V\n(Lat)"),
        ("Mod only",  "LS-Mod",                  "LS-LA+V\n(Mod)"),
        ("Class only","LS-Class",                "LS-LA+V\n(Class)"),
        ("Full hint", "LesionSpeak-LA\n(oracle)","LS-LA+V\n(Full)"),
    ]

    labels = [p[0] for p in pairs]
    text_rouge   = [r[p[1]].get("ROUGE-L", 0)  if p[1] in r else 0 for p in pairs]
    contour_rouge= [r[p[2]].get("ROUGE-L", 0)  if p[2] and p[2] in r else 0 for p in pairs]
    text_bert    = [r[p[1]].get("BERTScore-F1", 0) if p[1] in r else 0 for p in pairs]
    contour_bert = [r[p[2]].get("BERTScore-F1", 0) if p[2] and p[2] in r else 0 for p in pairs]

    x = np.arange(len(pairs))
    w = 0.35

    fig, axes = plt.subplots(1, 2, figsize=(13, 6))

    for ax, text_vals, cont_vals, metric in zip(
        axes,
        [text_rouge, text_bert],
        [contour_rouge, contour_bert],
        ["ROUGE-L", "BERTScore-F1"]
    ):
        b1 = ax.bar(x - w/2, text_vals,    w, label="Text hint only",
                    color="#4A90D9", edgecolor="white", linewidth=0.5)
        b2 = ax.bar(x + w/2, cont_vals,    w, label="Text + contour overlay",
                    color="#2C7A3A", edgecolor="white", linewidth=0.5)

        for bar, v in zip(list(b1)+list(b2), text_vals+cont_vals):
            if v > 0:
                ax.text(bar.get_x()+bar.get_width()/2, v+0.2,
                        f"{v:.1f}", ha="center", va="bottom", fontsize=8.5)

        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=10)
        ax.set_ylabel(metric, fontsize=11)
        ax.set_title(f"{metric}: Text vs Text+Contour", fontsize=11, fontweight="bold")
        ax.legend(fontsize=9, framealpha=0.9)
        ax.set_ylim(0, max(text_vals+cont_vals) * 1.22)
        ax.set_axisbelow(True)

    fig.suptitle(
        "Does Visual Contour Overlay Improve Report Generation?\n"
        "(All models tested on plain image, no hint/contour at inference)",
        fontsize=12, y=1.02
    )
    plt.tight_layout()

    for ext in ["pdf", "png"]:
        fig.savefig(OUT_DIR / f"fig_ablation_text_vs_contour.{ext}", dpi=200,
                    bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("✓ fig_ablation_text_vs_contour")


# ── FIG 3: Generalizable insight — hint component contribution ────────────────
def fig_hint_component_contribution():
    """
    Shows incremental gain of each hint component over the no-hint baseline.
    Key figure for the "Generalizable Insights" section.
    """
    baseline = r.get("LesionSpeak\n(no hint)", {}).get("ROUGE-L", 0)
    components = {
        "Lat":   r.get("LS-Lat",   {}).get("ROUGE-L", 0),
        "Mod":   r.get("LS-Mod",   {}).get("ROUGE-L", 0),
        "Class": r.get("LS-Class", {}).get("ROUGE-L", 0),
        "Full":  r.get("LesionSpeak-LA\n(oracle)", {}).get("ROUGE-L", 0),
    }
    deltas = {k: v - baseline for k, v in components.items() if v > 0}
    if not deltas:
        print("  Skip fig_hint_component_contribution — missing data")
        return

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(list(deltas.keys()), list(deltas.values()),
                  color=["#7EC8E3","#4A90D9","#1B5E9E","#2C7A3A"],
                  edgecolor="white", linewidth=0.5, width=0.5)
    ax.axhline(0, color="#333", linewidth=1.0)

    for bar, v in zip(bars, deltas.values()):
        ax.text(bar.get_x()+bar.get_width()/2,
                v + (0.1 if v >= 0 else -0.3),
                f"{v:+.2f}", ha="center", va="bottom" if v >= 0 else "top",
                fontsize=10, fontweight="bold")

    ax.set_ylabel("ROUGE-L gain over LesionSpeak (no hint)", fontsize=11)
    ax.set_title(
        "Contribution of Each Hint Component\n"
        "(Training-time supervision, image-only at test)",
        fontsize=11
    )
    ax.set_axisbelow(True)
    plt.tight_layout()

    for ext in ["pdf", "png"]:
        fig.savefig(OUT_DIR / f"fig_ablation_component_gain.{ext}", dpi=200,
                    bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("✓ fig_ablation_component_gain")


# ── Run all ────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print(f"\nGenerating ablation figures → {OUT_DIR}\n{'─'*55}")
    fig_ablation_main()
    fig_text_vs_contour()
    fig_hint_component_contribution()

    print(f"\nDone. Files in {OUT_DIR}:")
    for f in sorted(OUT_DIR.glob("fig_ablation*")):
        print(f"  {f.name}")
