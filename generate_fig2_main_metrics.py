"""
Generate Figure 2 — main comparison bar chart.
Updated to include LS-LA+V-Mod (★ proposed) as a fifth model group.

Run from: /data/Projects/llava-tumor-baseline/LesionSpeak_SERA/
Output:   outputs/figures_v3/fig1_main_metrics.pdf
          outputs/figures_v3/fig1_main_metrics.png
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
from pathlib import Path

OUT = Path("/data/Projects/llava-tumor-baseline/LesionSpeak_SERA/outputs/figures_v3")
OUT.mkdir(parents=True, exist_ok=True)

# ── Data ──────────────────────────────────────────────────────────────────────
MODELS = [
    ("LLaVA-v1.5\n(Zero-shot)",      [17.56,  1.48, 12.24, 23.14], "#AAAAAA", "//",  False),
    ("LLaVA-Med\n(Zero-shot)",        [10.30,  0.12, 15.06, 34.21], "#BBBBBB", "\\\\", False),
    ("LesionSpeak",                   [30.88,  9.12, 33.47, 57.07], "#5B9BD5", "",    False),
    ("LesionSpeak-LA\u2021\n(img only)", [30.69,  6.44, 28.24, 53.28], "#ED7D31", "..",   False),
    ("LS-LA+V-Mod\u2605\n(proposed)", [37.92, 10.14, 31.90, 54.92], "#C00000", "",    True),
    ("LesionSpeak-LA\u2020\n(oracle)",[34.61, 10.82, 34.59, 57.58], "#70AD47", "--",  False),
]
METRICS = ["BLEU-1", "BLEU-4", "ROUGE-L", "BERTScore-F1"]

n_models  = len(MODELS)
n_metrics = len(METRICS)
x         = np.arange(n_metrics)
bar_w     = 0.13
group_gap = 0.06   # extra gap between metric groups

# ── Figure ────────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(11, 5.5))
fig.patch.set_facecolor("white")
ax.set_facecolor("white")

offsets = np.linspace(
    -(n_models - 1) / 2 * bar_w,
     (n_models - 1) / 2 * bar_w,
    n_models
)

for mi, (name, scores, color, hatch, is_proposed) in enumerate(MODELS):
    xs = x + offsets[mi]
    bars = ax.bar(
        xs, scores,
        width=bar_w,
        color=color,
        hatch=hatch,
        linewidth=0.8 if not is_proposed else 1.5,
        edgecolor="white" if not hatch else "#555555",
        zorder=3,
    )
    # Bold outline for proposed model
    if is_proposed:
        for bar in bars:
            bar.set_edgecolor("#8B0000")
            bar.set_linewidth(1.8)

    # Value labels on bars
    for xi, score in zip(xs, scores):
        if score > 1.5:
            ax.text(
                xi, score + 0.4,
                f"{score:.1f}",
                ha="center", va="bottom",
                fontsize=5.8,
                fontweight="bold" if is_proposed else "normal",
                color="#8B0000" if is_proposed else "#333333",
                rotation=90 if score < 12 else 0,
            )

# ── Axes formatting ───────────────────────────────────────────────────────────
ax.set_xticks(x)
ax.set_xticklabels(METRICS, fontsize=11, fontweight="500")
ax.set_ylabel("Score", fontsize=11)
ax.set_ylim(0, 72)
ax.set_xlim(-0.55, n_metrics - 0.45)
ax.yaxis.grid(True, linestyle="--", linewidth=0.5, alpha=0.6, zorder=0)
ax.set_axisbelow(True)
for spine in ["top", "right"]:
    ax.spines[spine].set_visible(False)
ax.spines["left"].set_linewidth(0.6)
ax.spines["bottom"].set_linewidth(0.6)

# Separator lines between metric groups
for i in range(1, n_metrics):
    ax.axvline(i - 0.5, color="#DDDDDD", linewidth=0.8, linestyle="-", zorder=0)

# ── Legend ────────────────────────────────────────────────────────────────────
legend_handles = []
for name, scores, color, hatch, is_proposed in MODELS:
    lbl = name.replace("\n", " ")
    patch = mpatches.Patch(
        facecolor=color,
        hatch=hatch,
        edgecolor="#555555" if hatch else ("#8B0000" if is_proposed else color),
        linewidth=1.5 if is_proposed else 0.8,
        label=lbl,
    )
    legend_handles.append(patch)

ax.legend(
    handles=legend_handles,
    loc="upper left",
    bbox_to_anchor=(0.0, 1.0),
    ncol=3,
    fontsize=8,
    framealpha=0.92,
    edgecolor="#CCCCCC",
    handlelength=1.6,
    handleheight=0.9,
    borderpad=0.6,
    columnspacing=1.0,
)

# Star annotation on proposed model bars
for mi, (name, scores, color, hatch, is_proposed) in enumerate(MODELS):
    if is_proposed:
        xs = x + offsets[mi]
        for xi, score in zip(xs, scores):
            ax.annotate(
                "★",
                xy=(xi, score),
                xytext=(xi, score + 2.5),
                ha="center", va="bottom",
                fontsize=7, color="#8B0000",
                fontweight="bold",
            )

ax.set_title(
    "Report Generation Performance on AutoRG-Brain Test Set (n=576)",
    fontsize=11, fontweight="500", pad=10, color="#222222"
)

# Footnotes
fig.text(
    0.01, 0.01,
    "‡ Full-hint training, image-only inference.  "
    "★ Proposed deployment-ready model.  "
    "† Oracle: full hint also at inference.",
    fontsize=7.5, color="#555555", va="bottom"
)

plt.tight_layout(rect=[0, 0.04, 1, 1])

for ext in ["pdf", "png"]:
    p = OUT / f"fig1_main_metrics.{ext}"
    fig.savefig(p, dpi=260 if ext == "png" else 200,
                bbox_inches="tight", facecolor="white", pad_inches=0.05)
    print(f"✓ {p}")

plt.close(fig)
print("Figure 2 (main metrics) done.")
