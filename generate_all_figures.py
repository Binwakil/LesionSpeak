"""
Generate ALL LesionSpeak paper figures with consistent, fully-expanded naming.

Naming changes applied throughout:
  LesionSpeak           → LesionSpeak-FT
  LS-Lat/Mod/Class      → LesionSpeak-Lat/Mod/Class
  LS-LA+V-*             → LesionSpeak-LA+V-*
  LesionSpeak-LA†       → LesionSpeak-LA (w/ hint)†

Figures generated:
  fig1_main_metrics.pdf          — Fig 2  main bar chart
  fig_ablation_text_vs_contour.pdf — Fig 3 text vs contour
  fig_ablation_grounding.pdf     — Fig 4  grounding consistency
  fig4_per_cohort_rouge.pdf      — Fig 5a per-cohort ROUGE-L
  fig7_improvement_heatmap.pdf   — Fig 5b improvement heatmap
  fig8_qualitative.pdf           — Fig 6  qualitative comparison

Run from: /data/Projects/llava-tumor-baseline/LesionSpeak_SERA/
"""

import json, re, textwrap
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch
from pathlib import Path
from PIL import Image
from collections import defaultdict

ROOT  = Path("/data/Projects/llava-tumor-baseline/LesionSpeak_SERA")
PREDS = ROOT / "outputs/predictions"
IMG   = ROOT / "rendered_images/test"
OUT   = ROOT / "outputs/figures_v4"
OUT.mkdir(parents=True, exist_ok=True)

COHORTS = ["GLI", "MEN", "MET", "WMH"]

# ── Prediction file loader ────────────────────────────────────────────────────
def load_preds(fname):
    p = PREDS / fname
    if not p.exists(): print(f"  MISSING: {fname}"); return {}
    data = json.load(open(p))
    return {r["id"]: r for r in data}

P = {
    "LLaVA-v1.5 (ZS)":                  load_preds("zeroshot_baseline_preds.json"),
    "LLaVA-Med (ZS)":                    load_preds("llava_med_preds.json"),
    "LesionSpeak-FT":                    load_preds("lesionspeak_test_preds_final.json"),
    "LesionSpeak-LA\u2021":              load_preds("lesionspeak_hint_preds.json"),
    "LesionSpeak-LA+V-Mod\u2605":        load_preds("ablation_ls_laplusv_mod_preds.json"),
    "LesionSpeak-LA (w/ hint)\u2020":    load_preds("lesionspeak_hint_preds.json"),
    # ablation variants
    "LesionSpeak-Lat":                   load_preds("ablation_ls_lat_preds.json"),
    "LesionSpeak-Mod":                   load_preds("ablation_ls_mod_preds.json"),
    "LesionSpeak-Class":                 load_preds("ablation_ls_class_preds.json"),
    "LesionSpeak-LA+V-Lat":              load_preds("ablation_ls_laplusv_lat_preds.json"),
    "LesionSpeak-LA+V-Class":            load_preds("ablation_ls_laplusv_class_preds.json"),
    "LesionSpeak-LA+V-Full":             load_preds("ablation_ls_laplusv_full_preds.json"),
}

# ── Known metric scores (from computed results) ───────────────────────────────
# These are the verified numbers from your evaluation — used for hardcoded figures
# where per-sample computation is not needed.

MAIN_SCORES = {
    # name: [BLEU-1, BLEU-4, ROUGE-L, BERTScore-F1]
    "LLaVA-v1.5 (ZS)":               [17.56,  1.48, 12.24, 23.14],
    "LLaVA-Med (ZS)":                 [10.30,  0.12, 15.06, 34.21],
    "LesionSpeak-FT":                 [30.88,  9.12, 33.47, 57.07],
    "LesionSpeak-LA\u2021":           [30.69,  6.44, 28.24, 53.28],
    "LesionSpeak-LA+V-Mod\u2605":     [37.92, 10.14, 31.90, 54.92],
    "LesionSpeak-LA (w/ hint)\u2020": [34.61, 10.82, 34.59, 57.58],
}

ABLATION_NLP = {
    "LLaVA-v1.5 (ZS)":               [17.56,  1.48, 12.24, 23.14],
    "LLaVA-Med (ZS)":                 [10.30,  0.12, 15.06, 34.21],
    "LesionSpeak-FT":                 [30.88,  9.12, 33.47, 57.07],
    "LesionSpeak-Lat":                [35.85,  8.98, 31.61, 55.24],
    "LesionSpeak-Mod":                [35.89,  9.14, 31.46, 54.81],
    "LesionSpeak-Class":              [28.65,  7.51, 30.42, 54.77],
    "LesionSpeak-LA\u2021":           [30.69,  6.44, 28.24, 53.28],
    "LesionSpeak-LA+V-Lat":           [36.76,  9.68, 31.88, 55.09],
    "LesionSpeak-LA+V-Mod\u2605":     [37.92, 10.14, 31.90, 54.92],
    "LesionSpeak-LA+V-Class":         [28.66,  7.02, 29.55, 54.47],
    "LesionSpeak-LA+V-Full":          [28.65,  7.11, 29.27, 53.91],
    "LesionSpeak-LA (w/ hint)\u2020": [34.61, 10.82, 34.59, 57.58],
}

ABLATION_GROUNDING = {
    # name: [Lat Acc, Mod Acc, Lesion F1]
    "LLaVA-v1.5 (ZS)":                [7.6,  15.2, 30.1],
    "LesionSpeak-FT":                  [46.4, 91.3, 25.4],
    "LesionSpeak-LA (w/ hint)\u2020":  [34.9, 97.0, 28.2],
    "LesionSpeak-LA\u2021":            [30.9, 75.0, 51.7],
    "LesionSpeak-Lat":                 [40.8, 75.0, 31.2],
    "LesionSpeak-Mod":                 [41.7, 75.0, 29.8],
    "LesionSpeak-Class":               [46.0, 75.0,  8.8],
    "LesionSpeak-LA+V-Full":           [49.0, 75.0,  2.7],
    "LesionSpeak-LA+V-Lat":            [41.1, 75.0, 39.7],
    "LesionSpeak-LA+V-Mod\u2605":      [43.2, 75.0, 41.7],
    "LesionSpeak-LA+V-Class":          [40.6, 75.0,  8.0],
}

# ── ROUGE-L helpers ───────────────────────────────────────────────────────────
try:
    from rouge_score import rouge_scorer as rs_lib
    _sc = rs_lib.RougeScorer(["rougeL"], use_stemmer=True)
    def rouge_l(h, r):
        if not h or not r: return 0.0
        return _sc.score(r, h)["rougeL"].fmeasure * 100
except ImportError:
    def rouge_l(h, r):
        if not h or not r: return 0.0
        hs = set(h.lower().split()); rs = set(r.lower().split())
        return len(hs & rs) / max(len(rs), 1) * 100

try:
    from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
    _sf = SmoothingFunction().method1
    def bleu1(h, r):
        if not h or not r: return 0.0
        return sentence_bleu([r.lower().split()], h.lower().split(),
                             weights=(1,0,0,0), smoothing_function=_sf) * 100
except ImportError:
    def bleu1(h, r):
        if not h or not r: return 0.0
        hs = h.lower().split(); rs = set(r.lower().split())
        return sum(1 for w in hs if w in rs) / max(len(hs), 1) * 100

# ── Cohort map ────────────────────────────────────────────────────────────────
def build_cohort_map():
    hint = json.load(open(ROOT/"data/llava_hint_format/lesionspeak_test_hint.json"))
    m = {}
    for s in hint:
        cid  = s["id"]
        text = " ".join(str(c) for c in s["conversations"]).lower()
        if   "gliom"       in text or "gli" in cid.lower(): m[cid] = "GLI"
        elif "meningi"     in text or "men" in cid.lower(): m[cid] = "MEN"
        elif "metast"      in text or "met" in cid.lower(): m[cid] = "MET"
        elif "hyperintens" in text or "wmh" in text or "wmh" in cid.lower(): m[cid] = "WMH"
        else: m[cid] = "UNK"
    from collections import Counter
    print("  Cohort map:", Counter(m.values()))
    return m

# ══════════════════════════════════════════════════════════════════════════════
# FIG 1 — Main comparison bar chart
# ══════════════════════════════════════════════════════════════════════════════
def fig_main_metrics():
    print("Generating Fig 2 (main metrics)...", flush=True)
    MODELS = [
        ("LLaVA-v1.5 (ZS)",               "#AAAAAA", "//",  False, False),
        ("LLaVA-Med (ZS)",                 "#BBBBBB", "\\\\",False, False),
        ("LesionSpeak-FT",                 "#5B9BD5", "",    False, False),
        ("LesionSpeak-LA\u2021",           "#ED7D31", "..",  False, False),
        ("LesionSpeak-LA+V-Mod\u2605",     "#C00000", "",    True,  False),
        ("LesionSpeak-LA (w/ hint)\u2020", "#70AD47", "--",  False, True ),
    ]
    METRICS = ["BLEU-1", "BLEU-4", "ROUGE-L", "BERTScore-F1"]
    n_m, n_met = len(MODELS), len(METRICS)
    bar_w = 0.12
    x = np.arange(n_met)
    offsets = np.linspace(-(n_m-1)/2*bar_w, (n_m-1)/2*bar_w, n_m)

    fig, ax = plt.subplots(figsize=(12, 5.8))
    fig.patch.set_facecolor("white"); ax.set_facecolor("white")

    handles = []
    for mi, (name, color, hatch, is_prop, is_ref) in enumerate(MODELS):
        vals = MAIN_SCORES[name]
        xs   = x + offsets[mi]
        kw   = dict(width=bar_w, color=color, hatch=hatch, zorder=3,
                    edgecolor="white" if not hatch else "#555",
                    linewidth=1.8 if is_prop else (1.0 if is_ref else 0.7))
        bars = ax.bar(xs, vals, **kw)
        if is_prop:
            for b in bars: b.set_edgecolor("#8B0000")
        for xi, v in zip(xs, vals):
            if v > 1:
                ax.text(xi, v+0.4, f"{v:.1f}", ha="center", va="bottom",
                        fontsize=5.6,
                        fontweight="bold" if is_prop else "normal",
                        color="#8B0000" if is_prop else "#333",
                        rotation=90 if v < 12 else 0)
        lbl = name
        handles.append(mpatches.Patch(facecolor=color, hatch=hatch,
            edgecolor="#8B0000" if is_prop else ("#555" if hatch else color),
            linewidth=1.5 if is_prop else 0.7, label=lbl))

    ax.set_xticks(x)
    ax.set_xticklabels(METRICS, fontsize=11)
    ax.set_ylabel("Score", fontsize=11)
    ax.set_ylim(0, 72)
    ax.yaxis.grid(True, linestyle="--", linewidth=0.4, alpha=0.5, zorder=0)
    ax.set_axisbelow(True)
    for sp in ["top","right"]: ax.spines[sp].set_visible(False)
    for xi in range(1, n_met): ax.axvline(xi-0.5, color="#EEE", linewidth=0.8, zorder=0)

    ax.legend(handles=handles, loc="upper left", ncol=2, fontsize=7.5,
              framealpha=0.92, edgecolor="#CCC", handlelength=1.6, handleheight=0.9)
    ax.set_title("Report Generation Performance on AutoRG-Brain Test Set (n=576)",
                 fontsize=11, fontweight="500", pad=10)
    fig.text(0.01, 0.01,
        "\u2021 Full-hint training, image-only inference.  "
        "\u2605 Proposed deployment-ready model.  "
        "\u2020 Hint-available setting: hint provided at training and inference.",
        fontsize=7, color="#555")
    plt.tight_layout(rect=[0, 0.04, 1, 1])
    for ext in ["pdf","png"]:
        fig.savefig(OUT/f"fig1_main_metrics.{ext}",
                    dpi=260 if ext=="png" else 200, bbox_inches="tight",
                    facecolor="white", pad_inches=0.05)
    plt.close(fig); print("  ✓ fig1_main_metrics")


# ══════════════════════════════════════════════════════════════════════════════
# FIG 3 — Text vs contour ablation (ROUGE-L + BERTScore panels)
# ══════════════════════════════════════════════════════════════════════════════
def fig_ablation_text_vs_contour():
    print("Generating Fig 3 (text vs contour)...", flush=True)
    HINT_LABELS = ["No hint", "Lat only", "Mod only", "Class only", "Full hint"]
    KEYS_TEXT    = ["LesionSpeak-FT","LesionSpeak-Lat","LesionSpeak-Mod",
                    "LesionSpeak-Class","LesionSpeak-LA\u2021"]
    KEYS_CONTOUR = [None, "LesionSpeak-LA+V-Lat","LesionSpeak-LA+V-Mod\u2605",
                    "LesionSpeak-LA+V-Class","LesionSpeak-LA+V-Full"]

    rouge_text    = [ABLATION_NLP[k][2] for k in KEYS_TEXT]
    rouge_contour = [ABLATION_NLP[k][2] if k else 0 for k in KEYS_CONTOUR]
    bert_text     = [ABLATION_NLP[k][3] for k in KEYS_TEXT]
    bert_contour  = [ABLATION_NLP[k][3] if k else 0 for k in KEYS_CONTOUR]

    # Single source of truth for colors — used for both bars AND legend patches
    COLORS = {
        "text":    "#5B9BD5",  # blue — text-hint-only bars
        "contour": "#C00000",  # red  — text + contour overlay bars
        "none":    "#AAAAAA",  # grey — no-hint/no-contour placeholder bar
    }

    x = np.arange(len(HINT_LABELS))
    bw = 0.32
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    fig.patch.set_facecolor("white")

    for ax, (vals_t, vals_c), ylabel, title in [
        (ax1, (rouge_text, rouge_contour), "ROUGE-L", "ROUGE-L: Text vs Text+Contour"),
        (ax2, (bert_text,  bert_contour),  "BERTScore-F1", "BERTScore-F1: Text vs Text+Contour"),
    ]:
        ax.set_facecolor("white")
        ax.bar(x-bw/2, vals_t, bw, color=COLORS["text"],
               edgecolor="white", linewidth=0.7, zorder=3)
        bars = ax.bar(x+bw/2, vals_c, bw, color=COLORS["contour"],
               edgecolor="white", linewidth=0.7, zorder=3)
        # Grey out the 'no hint / no contour' placeholder bar
        bars[0].set_color(COLORS["none"])
        for xi, (vt, vc) in enumerate(zip(vals_t, vals_c)):
            if vt > 0: ax.text(xi-bw/2, vt+0.2, f"{vt:.1f}", ha="center",
                               va="bottom", fontsize=6, color="#333")
            if vc > 0: ax.text(xi+bw/2, vc+0.2, f"{vc:.1f}", ha="center",
                               va="bottom", fontsize=6, color="#8B0000")
        ax.set_xticks(x); ax.set_xticklabels(HINT_LABELS, fontsize=8.5)
        ax.set_ylabel(ylabel, fontsize=9)
        ax.yaxis.grid(True, linestyle="--", linewidth=0.4, alpha=0.5, zorder=0)
        ax.set_axisbelow(True)
        for sp in ["top","right"]: ax.spines[sp].set_visible(False)
        ax.set_title(title, fontsize=9.5, fontweight="500")
        # Explicit legend patches built from COLORS — immune to per-bar color overrides
        legend_handles = [
            mpatches.Patch(facecolor=COLORS["text"],    label="Text hint only"),
            mpatches.Patch(facecolor=COLORS["contour"], label="Text + contour overlay"),
        ]
        ax.legend(handles=legend_handles, fontsize=8, framealpha=0.9, edgecolor="#CCC")

    fig.suptitle("Does Visual Contour Overlay Improve Report Generation?\n"
                 "(All models tested on plain image, no hint/contour at inference)",
                 fontsize=9.5, y=1.01)
    plt.tight_layout()
    for ext in ["pdf","png"]:
        fig.savefig(OUT/f"fig3_ablation_text_vs_contour.{ext}",
                    dpi=260 if ext=="png" else 200, bbox_inches="tight", facecolor="white")
    plt.close(fig); print("  ✓ fig3_ablation_text_vs_contour")


# ══════════════════════════════════════════════════════════════════════════════
# FIG 4 — Grounding consistency ablation (grouped bar)
# ══════════════════════════════════════════════════════════════════════════════
def fig_ablation_grounding():
    print("Generating Fig 4 (grounding consistency)...", flush=True)
    MODELS_G = [
        "LLaVA-v1.5 (ZS)",
        "LesionSpeak-FT",
        "LesionSpeak-LA (w/ hint)\u2020",
        "LesionSpeak-Lat",
        "LesionSpeak-Mod",
        "LesionSpeak-Class",
        "LesionSpeak-LA+V-Full",
        "LesionSpeak-LA+V-Lat",
        "LesionSpeak-LA+V-Mod\u2605",
        "LesionSpeak-LA+V-Class",
    ]
    display = [n.replace("LesionSpeak-","LS-").replace("LLaVA-v1.5 (ZS)","LLaVA-v1.5")
               .replace("LA (w/ hint)†","LA (w/hint)†") for n in MODELS_G]

    lat  = [ABLATION_GROUNDING[m][0] for m in MODELS_G]
    mod  = [ABLATION_GROUNDING[m][1] for m in MODELS_G]
    f1   = [ABLATION_GROUNDING[m][2] for m in MODELS_G]

    x  = np.arange(len(MODELS_G))
    bw = 0.26
    COLORS = {"Lat Acc": "#5B9BD5", "Mod Acc": "#70AD47", "Lesion F1": "#ED7D31"}

    fig, ax = plt.subplots(figsize=(13, 5.2))
    fig.patch.set_facecolor("white"); ax.set_facecolor("white")

    for i, (vals, lbl) in enumerate([(lat,"Lat Acc"),(mod,"Mod Acc"),(f1,"Lesion F1")]):
        bars = ax.bar(x+(i-1)*bw, vals, bw, label=lbl,
                      color=COLORS[lbl], edgecolor="white", linewidth=0.5, zorder=3)
        for xi, v in zip(x+(i-1)*bw, vals):
            if v > 1:
                ax.text(xi, v+0.8, f"{v:.0f}", ha="center", va="bottom",
                        fontsize=5.5, color="#333", rotation=90 if v < 20 else 0)

    # Highlight proposed model bar group
    proposed_idx = MODELS_G.index("LesionSpeak-LA+V-Mod\u2605")
    ax.axvspan(proposed_idx - 0.48, proposed_idx + 0.48,
               color="#FFF0F0", zorder=0, alpha=0.7)

    ax.set_xticks(x)
    ax.set_xticklabels(display, fontsize=7, rotation=30, ha="right")
    ax.set_ylabel("Accuracy / F1 (%)", fontsize=10)
    ax.set_ylim(0, 112)
    ax.yaxis.grid(True, linestyle="--", linewidth=0.4, alpha=0.5, zorder=0)
    ax.set_axisbelow(True)
    for sp in ["top","right"]: ax.spines[sp].set_visible(False)
    ax.legend(loc="upper right", fontsize=9, framealpha=0.9, edgecolor="#CCC")
    ax.set_title("Grounding Consistency Ablation\n"
                 "All models tested on plain image (no hint/contour at inference)",
                 fontsize=10, fontweight="500", pad=8)
    ax.text(proposed_idx, 108, "★", ha="center", fontsize=11, color="#C00000")
    plt.tight_layout()
    for ext in ["pdf","png"]:
        fig.savefig(OUT/f"fig_ablation_grounding.{ext}",
                    dpi=260 if ext=="png" else 200, bbox_inches="tight", facecolor="white")
    plt.close(fig); print("  ✓ fig_ablation_grounding")


# ══════════════════════════════════════════════════════════════════════════════
# FIG 5a + 5b — Per-cohort analysis (computed from predictions)
# ══════════════════════════════════════════════════════════════════════════════
def fig_cohort():
    print("Generating Fig 5 (per-cohort)...", flush=True)
    id2cohort = build_cohort_map()

    oracle_dict = P["LesionSpeak-LA (w/ hint)\u2020"]

    PNAMES_5A = [
        "LLaVA-v1.5 (ZS)", "LLaVA-Med (ZS)",
        "LesionSpeak-FT", "LesionSpeak-LA+V-Mod\u2605",
        "LesionSpeak-LA (w/ hint)\u2020",
    ]
    STYLES_5A = {
        "LLaVA-v1.5 (ZS)":                ("#AAAAAA","//",  False),
        "LLaVA-Med (ZS)":                  ("#BBBBBB","\\\\",False),
        "LesionSpeak-FT":                  ("#5B9BD5","",    False),
        "LesionSpeak-LA+V-Mod\u2605":      ("#C00000","",    True ),
        "LesionSpeak-LA (w/ hint)\u2020":  ("#70AD47","--",  False),
    }

    # Compute per-cohort scores
    scores = {m: {c: {"rouge":[],"bleu1":[]} for c in COHORTS} for m in PNAMES_5A}
    for rec in oracle_dict.values():
        cid    = rec["id"]; cohort = id2cohort.get(cid,"UNK")
        if cohort == "UNK": continue
        gt = rec.get("gt_report","")
        if not gt: continue
        for m in PNAMES_5A:
            hyp = P[m].get(cid,{}).get("pred_report","")
            scores[m][cohort]["rouge"].append(rouge_l(hyp,gt))
            scores[m][cohort]["bleu1"].append(bleu1(hyp,gt))

    def mean(lst): return float(np.mean(lst)) if lst else 0.0
    means = {m:{c:{k:mean(scores[m][c][k]) for k in("rouge","bleu1")} for c in COHORTS}
             for m in PNAMES_5A}

    # Print for verification
    print("  Per-cohort ROUGE-L:")
    print(f"  {'Model':<36}", end="")
    for c in COHORTS: print(f"  {c:>6}", end="")
    print()
    for m in PNAMES_5A:
        print(f"  {m:<36}", end="")
        for c in COHORTS: print(f"  {means[m][c]['rouge']:>6.1f}", end="")
        print()

    # ── Fig 5a ──
    n_m = len(PNAMES_5A); bw = 0.15
    x   = np.arange(len(COHORTS))
    offs = np.linspace(-(n_m-1)/2*bw, (n_m-1)/2*bw, n_m)

    fig5a, ax = plt.subplots(figsize=(10, 5.2))
    fig5a.patch.set_facecolor("white"); ax.set_facecolor("white")

    handles5a = []
    for mi, mname in enumerate(PNAMES_5A):
        color, hatch, is_prop = STYLES_5A[mname]
        vals = [means[mname][c]["rouge"] for c in COHORTS]
        xs   = x + offs[mi]
        bars = ax.bar(xs, vals, bw, color=color, hatch=hatch,
                      edgecolor="white" if not hatch else "#555",
                      linewidth=1.8 if is_prop else 0.7, zorder=3)
        if is_prop:
            for b in bars: b.set_edgecolor("#8B0000")
        for xi, v in zip(xs, vals):
            if v > 2:
                ax.text(xi, v+0.3, f"{v:.1f}", ha="center", va="bottom",
                        fontsize=5.5,
                        fontweight="bold" if is_prop else "normal",
                        color="#8B0000" if is_prop else "#333",
                        rotation=90 if v < 14 else 0)
        handles5a.append(mpatches.Patch(facecolor=color, hatch=hatch,
            edgecolor="#8B0000" if is_prop else ("#555" if hatch else color),
            linewidth=1.5 if is_prop else 0.7, label=mname))

    ax.set_xticks(x)
    ax.set_xticklabels(["Glioma\n(GLI)","Meningioma\n(MEN)",
                         "Metastasis\n(MET)","White Matter\n(WMH)"], fontsize=10)
    ax.set_ylabel("ROUGE-L", fontsize=10)
    ax.set_ylim(0, 48)
    ax.yaxis.grid(True,linestyle="--",linewidth=0.4,alpha=0.5,zorder=0)
    ax.set_axisbelow(True)
    for sp in ["top","right"]: ax.spines[sp].set_visible(False)
    for xi in range(1,4): ax.axvline(xi-0.5, color="#EEE", linewidth=0.8, zorder=0)
    ax.annotate("* WMH: 18 train / 24 test — high variance",
                xy=(3, 1.5), fontsize=7, color="#888", style="italic")
    ax.legend(handles=handles5a, loc="upper right", ncol=1,
              fontsize=7.5, framealpha=0.9, edgecolor="#CCC",
              handlelength=1.5, handleheight=0.9)
    ax.set_title("Per-Cohort ROUGE-L Performance", fontsize=11, fontweight="500", pad=8)
    plt.tight_layout()
    for ext in ["pdf","png"]:
        fig5a.savefig(OUT/f"fig4_per_cohort_rouge.{ext}",
                      dpi=260 if ext=="png" else 200,
                      bbox_inches="tight", facecolor="white")
    plt.close(fig5a)

    # ── Fig 5b — improvement heatmap ──
    BASELINES_HM = ["LLaVA-v1.5 (ZS)", "LLaVA-Med (ZS)", "LesionSpeak-FT"]
    PROPOSED_HM  = [
        ("LesionSpeak-LA+V-Mod \u2605 (proposed)", "LesionSpeak-LA+V-Mod\u2605"),
        ("LesionSpeak-LA (w/ hint)\u2020",         "LesionSpeak-LA (w/ hint)\u2020"),
    ]
    METRICS_HM = [("BLEU-1","bleu1"), ("ROUGE-L","rouge")]
    col_labels = [f"{ml}\nvs {b.split('(')[0].strip()}"
                  for b in BASELINES_HM for ml,_ in METRICS_HM]

    fig5b, axes = plt.subplots(1, 2, figsize=(14, 4.8),
                                gridspec_kw={"wspace": 0.38})
    fig5b.patch.set_facecolor("white")

    for ax_idx, (prop_title, prop_key) in enumerate(PROPOSED_HM):
        ax  = axes[ax_idx]
        data = np.zeros((len(COHORTS), len(col_labels)))
        ci2 = 0
        for base in BASELINES_HM:
            for _, mkey in METRICS_HM:
                for ri, cohort in enumerate(COHORTS):
                    data[ri, ci2] = (means[prop_key][cohort][mkey]
                                     - means[base][cohort][mkey])
                ci2 += 1
        vmax = max(abs(data.min()), abs(data.max()), 5)
        im = ax.imshow(data, cmap="RdYlGn", vmin=-vmax, vmax=vmax, aspect="auto")
        for ri in range(len(COHORTS)):
            for ci3 in range(len(col_labels)):
                v  = data[ri, ci3]
                tc = "black" if abs(v) < vmax*0.55 else "white"
                ax.text(ci3, ri, f"{'+'if v>=0 else ''}{v:.1f}",
                        ha="center", va="center",
                        fontsize=8, fontweight="bold", color=tc)
        ax.set_yticks(range(len(COHORTS)))
        ax.set_yticklabels(
            ["Glioma (GLI)","Meningioma (MEN)","Metastasis (MET)","White Matter (WMH)*"],
            fontsize=9)
        ax.set_xticks(range(len(col_labels)))
        ax.set_xticklabels(col_labels, fontsize=7.5, rotation=30, ha="right")
        ax.set_title(f"{prop_title}\nImprovement over baselines",
                     fontsize=9.5, fontweight="500", pad=8)
        for sep in [2, 4]: ax.axvline(sep-0.5, color="white", linewidth=2)
        plt.colorbar(im, ax=ax, fraction=0.035, pad=0.04, label="Score difference")

    fig5b.text(0.5, 0.01,
        "* WMH: 18 train / 24 test samples — high variance, interpret cautiously.",
        ha="center", fontsize=8, color="#888", style="italic")
    for ext in ["pdf","png"]:
        fig5b.savefig(OUT/f"fig7_improvement_heatmap.{ext}",
                      dpi=260 if ext=="png" else 200,
                      bbox_inches="tight", facecolor="white")
    plt.close(fig5b)
    print("  ✓ fig4_per_cohort_rouge + fig7_improvement_heatmap")


# ══════════════════════════════════════════════════════════════════════════════
# FIG 6 — Qualitative comparison (3 cases × 5 model columns)
# ══════════════════════════════════════════════════════════════════════════════
def fig_qualitative():
    print("Generating Fig 6 (qualitative)...", flush=True)
    id2cohort = build_cohort_map()

    # ── Case selection ────────────────────────────────────────────────────────
    with open(ROOT/"data/llava_hint_format/lesionspeak_test_hint.json") as f:
        hint_data = json.load(f)

    gt_lat = {}
    for s in hint_data:
        cid  = s["id"]
        text = " ".join(str(c) for c in s["conversations"]).lower()
        m    = re.search(r"\[lesion:\s*([^\]]+)\]", text)
        if m:
            h = m.group(1)
            gt_lat[cid] = "left" if "left" in h else ("right" if "right" in h else "bilateral")

    scored = []
    lav_dict = P["LesionSpeak-LA+V-Mod\u2605"]
    ft_dict  = P["LesionSpeak-FT"]
    zs_dict  = P["LLaVA-v1.5 (ZS)"]

    for cid, lat in gt_lat.items():
        if cid not in lav_dict: continue
        gt_text  = lav_dict[cid].get("gt_report","")
        zs_text  = zs_dict.get(cid,{}).get("pred_report","")
        ft_text  = ft_dict.get(cid,{}).get("pred_report","")
        lav_text = lav_dict[cid].get("pred_report","")
        if not all([gt_text, ft_text, lav_text]): continue

        r_zs  = rouge_l(zs_text, gt_text)
        r_ft  = rouge_l(ft_text, gt_text)
        r_lav = rouge_l(lav_text, gt_text)

        opp   = {"left":"right","right":"left"}.get(lat,"")
        score = (int(r_lav > r_ft) * 3
                 + int(opp and opp in (zs_text+ft_text).lower() and lat not in (zs_text+ft_text).lower()) * 3
                 + int(r_zs < 15) * 2
                 + int(r_lav > 30) * 2
                 + int(len(gt_text) > 60))
        scored.append((score, id2cohort.get(cid,"UNK"), cid, r_zs, r_ft, r_lav))

    by_cohort = defaultdict(list)
    for row in sorted(scored, reverse=True):
        by_cohort[row[1]].append(row)

    cases = []
    for c in ["GLI","MEN","MET","WMH"]:
        if by_cohort[c] and len(cases) < 3:
            cases.append(by_cohort[c][0])
    for row in sorted(scored, reverse=True):
        if len(cases) >= 3: break
        if not any(row[2] == c[2] for c in cases): cases.append(row)
    cases = cases[:3]
    print(f"  Cases: {[c[2] for c in cases]}")

    # ── Layout ────────────────────────────────────────────────────────────────
    COLS = [
        ("Ground truth",                     "#117744","#F0FFF4",False),
        ("LLaVA-v1.5\n(zero-shot)",          "#777777","#F8F8F8",False),
        ("LesionSpeak-FT",                   "#1560A0","#EFF5FF",False),
        ("LesionSpeak-LA+V-Mod \u2605\n(proposed)","#8B0000","#FFF2F2",True),
        ("LesionSpeak-LA\n(w/ hint) \u2020", "#27500A","#F0FFF4",False),
    ]

    WRAP  = 44; FSIZE = 6.2; LH_IN = 0.108; TAG_H = 0.20; PAD = 0.09; MIN_H = 0.92

    def wrap_text(text, maxchars=380):
        if not text or not text.strip(): return "[No prediction]", 1
        t = text.strip()[:maxchars]
        w = "\n".join(textwrap.wrap(t, width=WRAP))
        return w, len(w.split("\n"))

    n = len(cases)
    # Compute row heights
    row_heights = []
    row_data    = []
    for _, cohort, cid, r_zs, r_ft, r_lav in cases:
        gt_text  = lav_dict[cid].get("gt_report","")
        la_text  = P["LesionSpeak-LA (w/ hint)\u2020"].get(cid,{}).get("pred_report","")
        texts    = [gt_text, zs_dict.get(cid,{}).get("pred_report",""),
                    ft_dict.get(cid,{}).get("pred_report",""),
                    lav_dict.get(cid,{}).get("pred_report",""), la_text]
        rouges   = [None, r_zs, r_ft, r_lav,
                    rouge_l(la_text, gt_text)]
        wrows    = [wrap_text(t) for t in texts]
        max_nl   = max(w[1] for w in wrows)
        row_h    = max(TAG_H + max_nl*LH_IN + PAD, MIN_H)
        row_heights.append(row_h)
        row_data.append((texts, [w[0] for w in wrows], [w[1] for w in wrows], rouges))

    IMG_W_IN = 1.5; REP_W_IN = 2.52; GAP_IN = 0.07; HDR_H_IN = 0.38
    FIG_W    = IMG_W_IN + len(COLS)*REP_W_IN + (len(COLS)+1)*GAP_IN
    FIG_H    = HDR_H_IN + sum(row_heights) + (n+1)*GAP_IN + 0.32

    fig   = plt.figure(figsize=(FIG_W, FIG_H), facecolor="white")
    TW    = FIG_W; TH = FIG_H
    img_wf= IMG_W_IN/TW; rep_wf= REP_W_IN/TW; gap_wf= GAP_IN/TW
    hdr_hf= HDR_H_IN/TH; gap_hf= GAP_IN/TH

    col_xs = [gap_wf]
    for _ in COLS:
        col_xs.append(col_xs[-1] + (img_wf if len(col_xs)==1 else rep_wf) + gap_wf)

    # Header
    hdr_y = 1.0 - gap_hf - hdr_hf
    ax0 = fig.add_axes([col_xs[0], hdr_y, img_wf-gap_wf, hdr_hf])
    ax0.axis("off"); ax0.set_facecolor("#F0F0F0")
    ax0.text(0.5,0.5,"MRI image",ha="center",va="center",
             fontsize=8,fontweight="bold",color="#444",transform=ax0.transAxes)

    for j,(hdr,col,bg,is_prop) in enumerate(COLS):
        ax = fig.add_axes([col_xs[j+1], hdr_y, rep_wf-gap_wf, hdr_hf])
        ax.axis("off")
        ax.set_facecolor("#FFE8E8" if is_prop else ("#EEFFEE" if "w/ hint" in hdr else "#F2F2F2"))
        ax.text(0.5,0.5,hdr,ha="center",va="center",fontsize=7.5,fontweight="bold",
                color=col,transform=ax.transAxes,multialignment="center")

    # Rows
    cur_y = hdr_y
    for i, ((_, cohort, cid, *_), (texts, wrapped_row, nlines_row, rouges)) in \
            enumerate(zip(cases, row_data)):
        row_h  = row_heights[i]; row_hf = row_h/TH
        cur_y -= (gap_hf + row_hf)

        # MRI
        ax_img = fig.add_axes([col_xs[0], cur_y, img_wf-gap_wf, row_hf])
        ax_img.axis("off")
        ip = IMG/f"{cid}.png"
        if ip.exists():
            ax_img.imshow(np.array(Image.open(ip).convert("L")),
                          cmap="gray",aspect="equal",interpolation="bicubic")
        else:
            ax_img.set_facecolor("#111")
        short = cid.replace("BraTS-",""); mod = "T2F" if "t2f" in cid.lower() else \
                ("T1C" if "t1c" in cid.lower() else ("T1N" if "t1n" in cid.lower() else "T2W"))
        ax_img.set_title(f"{short}\n{mod}", fontsize=5.5, color="#444", pad=2)

        for j, (col_cfg, wrapped, nlines, rouge) in \
                enumerate(zip(COLS, wrapped_row, nlines_row, rouges)):
            _, col, bg, is_prop = col_cfg
            box_h_in = max(TAG_H + nlines*LH_IN + PAD, MIN_H)
            box_hf   = box_h_in/TH
            v_off    = (row_hf - box_hf)/2
            ax = fig.add_axes([col_xs[j+1], cur_y+v_off, rep_wf-gap_wf, box_hf])
            ax.axis("off"); ax.set_xlim(0,1); ax.set_ylim(0,1)
            lw = 2.0 if (j==0 or is_prop) else 0.6
            rect = FancyBboxPatch((0.01,0.01),0.98,0.98,
                                  boxstyle="round,pad=0.02",
                                  linewidth=lw, edgecolor=col, facecolor=bg,
                                  transform=ax.transAxes, zorder=1)
            ax.add_patch(rect)
            tag = COLS[j][0].split("\n")[0]
            ax.text(0.04, 0.975, tag, transform=ax.transAxes, fontsize=5.8,
                    fontweight="bold", color=col, va="top", zorder=3)
            if rouge is not None:
                ax.text(0.97, 0.975, f"ROUGE-L: {rouge:.1f}",
                        transform=ax.transAxes, fontsize=5.5,
                        color=col, va="top", ha="right", fontstyle="italic", zorder=3)
            body_y = 1.0 - (TAG_H/box_h_in) - 0.03
            ax.text(0.04, body_y, wrapped, transform=ax.transAxes,
                    fontsize=FSIZE, va="top", color="#1A1A1A",
                    linespacing=1.38, zorder=2, fontfamily="DejaVu Sans")

        if i < n-1:
            sep_y = cur_y - gap_hf/2
            fig.add_artist(plt.Line2D([gap_wf,1-gap_wf],[sep_y,sep_y],
                transform=fig.transFigure, color="#DDDDDD", linewidth=0.5))

    # Legend
    handles = [
        mpatches.Patch(facecolor="#F0FFF4",edgecolor="#117744",lw=1.8,label="Ground truth"),
        mpatches.Patch(facecolor="#F8F8F8",edgecolor="#777",lw=0.6,label="LLaVA-v1.5 (zero-shot)"),
        mpatches.Patch(facecolor="#EFF5FF",edgecolor="#1560A0",lw=0.6,label="LesionSpeak-FT"),
        mpatches.Patch(facecolor="#FFF2F2",edgecolor="#C00000",lw=2.0,
                       label="LesionSpeak-LA+V-Mod \u2605 (proposed)"),
        mpatches.Patch(facecolor="#F0FFF4",edgecolor="#27500A",lw=2.0,
                       label="LesionSpeak-LA (w/ hint) \u2020"),
    ]
    fig.legend(handles=handles, loc="lower center",
               bbox_to_anchor=(0.5,0.004), ncol=5, fontsize=7.8,
               framealpha=0.95, edgecolor="#CCC", handlelength=1.4)
    plt.subplots_adjust(left=0,right=1,top=1,bottom=0.05)

    for ext in ["pdf","png"]:
        fig.savefig(OUT/f"fig8_qualitative.{ext}",
                    dpi=260 if ext=="png" else 200,
                    bbox_inches="tight", facecolor="white", pad_inches=0.04)
    plt.close(fig); print("  ✓ fig8_qualitative")


# ══════════════════════════════════════════════════════════════════════════════
# RUN ALL
# ══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    print("="*60)
    print("LesionSpeak — Regenerating all figures with new naming")
    print(f"Output: {OUT}")
    print("="*60)

    fig_main_metrics()
    fig_ablation_text_vs_contour()
    fig_ablation_grounding()
    fig_cohort()
    fig_qualitative()

    print("\n" + "="*60)
    print("All figures saved to outputs/figures_v4/")
    print("  fig1_main_metrics.pdf          → Fig 2")
    print("  fig_ablation_text_vs_contour.pdf → Fig 3")
    print("  fig_ablation_grounding.pdf     → Fig 4")
    print("  fig4_per_cohort_rouge.pdf      → Fig 5a")
    print("  fig7_improvement_heatmap.pdf   → Fig 5b")
    print("  fig8_qualitative.pdf           → Fig 6")
    print("\nCopy to figs/ folder and recompile LaTeX.")
    print("="*60)