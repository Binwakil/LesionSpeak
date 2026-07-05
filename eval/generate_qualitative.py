"""
Qualitative Comparison Figures
- fig_qual_5way.pdf     : 5 subjects × 3 predictions (zero-shot, LS, LS-LA)
- fig_qual_ls_vs_gt.pdf : 5 subjects × LesionSpeak vs GT
- fig_qual_la_vs_gt.pdf : 5 subjects × LesionSpeak-LA vs GT
"""
import json, re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from pathlib import Path
from PIL import Image
from rouge_score import rouge_scorer

ROOT    = Path("/data/Projects/llava-tumor-baseline/LesionSpeak_SERA")
PREDS   = ROOT / "outputs/predictions"
OUT_DIR = ROOT / "outputs/figures_final"
OUT_DIR.mkdir(exist_ok=True)

# ── Updated naming ─────────────────────────────────────────────────────────────
LABELS = {
    "zeroshot": "LLaVA-v1.5 (Zero-shot)",
    "ls":       "LesionSpeak",
    "la":       "LesionSpeak-LA",   # LA = Lesion-Aware
    "gt":       "Ground Truth",
}
COLORS = {
    "zeroshot": "#8EAEC9",
    "ls":       "#F0AB00",
    "la":       "#2C7A3A",
    "gt":       "#444444",
}

# ── Load predictions ───────────────────────────────────────────────────────────
def load_preds(path):
    with open(path) as f:
        d = json.load(f)
    return {r["id"]: r for r in d}

preds_zs = load_preds(PREDS / "zeroshot_baseline_preds.json")
preds_ls = load_preds(PREDS / "lesionspeak_test_preds_final.json")
preds_la = load_preds(PREDS / "lesionspeak_hint_preds.json")

with open(ROOT / "data/llava_hint_format/lesionspeak_test_hint.json") as f:
    hint_test = json.load(f)

scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)

def rouge_l(gt, pred):
    if not pred or not gt: return 0.0
    return scorer.score(gt, pred)["rougeL"].fmeasure * 100

def wrap(text, width=72):
    if not text: return ["(no prediction)"]
    words = text.split()
    lines, line = [], []
    for w in words:
        line.append(w)
        if len(" ".join(line)) > width:
            lines.append(" ".join(line[:-1]))
            line = [w]
    if line: lines.append(" ".join(line))
    return lines

def get_modality_label(case_id):
    suffix = case_id.split("-")[-1].lower()
    return {"t1c": "T1c (post-contrast)", "t1n": "T1",
            "t2f": "T2 FLAIR", "t2w": "T2"}.get(suffix, "MRI")

def get_cohort(case_id):
    if "GLI" in case_id: return "Glioma"
    if "MEN" in case_id: return "Meningioma"
    if "MET" in case_id: return "Metastasis"
    return "WMH"

# ── Pick 5 diverse, high-quality examples ─────────────────────────────────────
def pick_examples(n=5):
    """Pick n examples: diverse cohorts, good LS-LA improvement over zero-shot."""
    candidates = []
    for sample in hint_test:
        sid = sample["id"]
        gt  = sample["conversations"][1]["value"].strip()
        zs  = preds_zs.get(sid, {}).get("pred_report", "")
        ls  = preds_ls.get(sid, {}).get("pred_report", "")
        la  = preds_la.get(sid, {}).get("pred_report", "")
        img = sample["conversations"][0]["value"]

        # Need all predictions present
        if not all([zs, ls, la, gt]): continue

        r_zs = rouge_l(gt, zs)
        r_ls = rouge_l(gt, ls)
        r_la = rouge_l(gt, la)
        gap  = r_la - r_zs

        # Get image path from sample
        img_path = sample.get("image", "")

        candidates.append({
            "id": sid,
            "image": img_path,
            "cohort": get_cohort(sid),
            "modality": get_modality_label(sid),
            "gt": gt, "zs": zs, "ls": ls, "la": la,
            "r_zs": r_zs, "r_ls": r_ls, "r_la": r_la,
            "gap": gap,
        })

    # Sort by improvement, pick best from each cohort first
    chosen = []
    for cohort in ["Glioma", "Meningioma", "Metastasis", "WMH"]:
        pool = [c for c in candidates if c["cohort"] == cohort and c["gap"] > 5]
        if pool:
            chosen.append(sorted(pool, key=lambda x: -x["gap"])[0])
    # Fill remaining spots with highest-gap examples not already chosen
    chosen_ids = {c["id"] for c in chosen}
    rest = sorted([c for c in candidates if c["id"] not in chosen_ids],
                  key=lambda x: -x["gap"])
    chosen += rest[:n - len(chosen)]
    return chosen[:n]

examples = pick_examples(5)
print(f"Selected {len(examples)} examples:")
for e in examples:
    print(f"  {e['id']}  gap={e['gap']:.1f}  cohort={e['cohort']}")

# ─────────────────────────────────────────────────────────────────────────────
# FIG A: 5-subject × 4-column (MRI | ZS | LS | LS-LA)
# ─────────────────────────────────────────────────────────────────────────────
def fig_5way():
    n_rows = len(examples)
    fig = plt.figure(figsize=(20, n_rows * 3.8))
    outer = gridspec.GridSpec(n_rows, 1, hspace=0.08, figure=fig)

    for row_i, ex in enumerate(examples):
        inner = gridspec.GridSpecFromSubplotSpec(
            1, 4, subplot_spec=outer[row_i],
            width_ratios=[0.8, 1.4, 1.4, 1.4], wspace=0.04)

        # MRI image
        ax_img = fig.add_subplot(inner[0])
        try:
            img = Image.open(ex["image"]).convert("L")
            ax_img.imshow(img, cmap="gray")
        except:
            ax_img.text(0.5, 0.5, "[MRI]", ha="center", va="center",
                        transform=ax_img.transAxes, fontsize=10)
        ax_img.axis("off")
        ax_img.set_title(
            f"{ex['cohort']} · {ex['modality']}\n{ex['id']}",
            fontsize=7.5, pad=4, color="#333")

        # Three text columns
        sections = [
            ("zeroshot", ex["zs"], ex["r_zs"]),
            ("ls",       ex["ls"], ex["r_ls"]),
            ("la",       ex["la"], ex["r_la"]),
        ]
        for col_i, (key, text, rl) in enumerate(sections, 1):
            ax = fig.add_subplot(inner[col_i])
            ax.axis("off")
            ax.set_facecolor(COLORS[key] + "12")
            ax.add_patch(plt.Rectangle((0,0),1,1,
                transform=ax.transAxes,
                facecolor=COLORS[key]+"18", edgecolor=COLORS[key],
                linewidth=1.2, clip_on=False))

            # Header
            ax.text(0.5, 0.97,
                    f"{LABELS[key]}  (ROUGE-L: {rl:.1f})",
                    transform=ax.transAxes, ha="center", va="top",
                    fontsize=8, fontweight="bold", color=COLORS[key])

            # GT reference (small, grey)
            ax.text(0.02, 0.88, "GT: " + " ".join(ex["gt"].split()[:15]) + "...",
                    transform=ax.transAxes, ha="left", va="top",
                    fontsize=6.5, color="#777", style="italic",
                    wrap=True)

            # Prediction
            lines = wrap(text, width=58)[:6]
            y = 0.76
            for line in lines:
                ax.text(0.02, y, line, transform=ax.transAxes,
                        ha="left", va="top", fontsize=7.5, color="#111")
                y -= 0.125

    fig.suptitle(
        "Qualitative Comparison: LLaVA-v1.5 (Zero-shot)  |  LesionSpeak  |  LesionSpeak-LA\n"
        "5 subjects across Glioma, Meningioma, Metastasis, WMH cohorts",
        fontsize=12, fontweight="bold", y=1.005)

    out = OUT_DIR / "figA_qualitative_5subjects_3models.pdf"
    fig.savefig(out, dpi=180, bbox_inches="tight", facecolor="white")
    fig.savefig(str(out).replace(".pdf",".png"), dpi=180,
                bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("✓ figA_qualitative_5subjects_3models")


# ─────────────────────────────────────────────────────────────────────────────
# FIG B: LesionSpeak vs Ground Truth (5 subjects)
# ─────────────────────────────────────────────────────────────────────────────
def fig_ls_vs_gt():
    fig, axes = plt.subplots(5, 3, figsize=(17, 14),
                             gridspec_kw={"width_ratios": [0.7, 1.4, 1.4]})
    fig.subplots_adjust(hspace=0.45, wspace=0.06)

    for row_i, ex in enumerate(examples):
        # MRI
        ax_img = axes[row_i, 0]
        try:
            img = Image.open(ex["image"]).convert("L")
            ax_img.imshow(img, cmap="gray")
        except:
            ax_img.text(0.5, 0.5, "[MRI]", ha="center", va="center",
                        transform=ax_img.transAxes)
        ax_img.axis("off")
        ax_img.set_title(f"{ex['cohort']} · {ex['modality']}", fontsize=8)

        # GT
        ax_gt = axes[row_i, 1]
        ax_gt.axis("off")
        ax_gt.text(0.5, 1.02, LABELS["gt"], transform=ax_gt.transAxes,
                   ha="center", fontsize=9, fontweight="bold", color=COLORS["gt"])
        for j, line in enumerate(wrap(ex["gt"], 62)[:6]):
            ax_gt.text(0.02, 0.88 - j*0.14, line, transform=ax_gt.transAxes,
                       fontsize=8.5, color="#222")

        # LesionSpeak
        ax_ls = axes[row_i, 2]
        ax_ls.axis("off")
        ax_ls.text(0.5, 1.02,
                   f"{LABELS['ls']}  (ROUGE-L: {ex['r_ls']:.1f})",
                   transform=ax_ls.transAxes,
                   ha="center", fontsize=9, fontweight="bold", color=COLORS["ls"])
        for j, line in enumerate(wrap(ex["ls"], 62)[:6]):
            ax_ls.text(0.02, 0.88 - j*0.14, line, transform=ax_ls.transAxes,
                       fontsize=8.5, color="#222")

        # Separator line

    fig.suptitle("LesionSpeak vs Ground Truth — 5 Subjects",
                 fontsize=14, fontweight="bold", y=1.01)

    out = OUT_DIR / "figB_lesionspeak_vs_gt.pdf"
    fig.savefig(out, dpi=180, bbox_inches="tight", facecolor="white")
    fig.savefig(str(out).replace(".pdf",".png"), dpi=180,
                bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("✓ figB_lesionspeak_vs_gt")


# ─────────────────────────────────────────────────────────────────────────────
# FIG C: LesionSpeak-LA vs Ground Truth (5 subjects)
# ─────────────────────────────────────────────────────────────────────────────
def fig_la_vs_gt():
    fig, axes = plt.subplots(5, 3, figsize=(17, 14),
                             gridspec_kw={"width_ratios": [0.7, 1.4, 1.4]})
    fig.subplots_adjust(hspace=0.45, wspace=0.06)

    for row_i, ex in enumerate(examples):
        ax_img = axes[row_i, 0]
        try:
            img = Image.open(ex["image"]).convert("L")
            ax_img.imshow(img, cmap="gray")
        except:
            ax_img.text(0.5, 0.5, "[MRI]", ha="center", va="center",
                        transform=ax_img.transAxes)
        ax_img.axis("off")
        ax_img.set_title(f"{ex['cohort']} · {ex['modality']}", fontsize=8)

        ax_gt = axes[row_i, 1]
        ax_gt.axis("off")
        ax_gt.text(0.5, 1.02, LABELS["gt"], transform=ax_gt.transAxes,
                   ha="center", fontsize=9, fontweight="bold", color=COLORS["gt"])
        for j, line in enumerate(wrap(ex["gt"], 62)[:6]):
            ax_gt.text(0.02, 0.88 - j*0.14, line, transform=ax_gt.transAxes,
                       fontsize=8.5, color="#222")

        ax_la = axes[row_i, 2]
        ax_la.axis("off")
        ax_la.text(0.5, 1.02,
                   f"{LABELS['la']}  (ROUGE-L: {ex['r_la']:.1f})",
                   transform=ax_la.transAxes,
                   ha="center", fontsize=9, fontweight="bold", color=COLORS["la"])
        for j, line in enumerate(wrap(ex["la"], 62)[:6]):
            ax_la.text(0.02, 0.88 - j*0.14, line, transform=ax_la.transAxes,
                       fontsize=8.5, color="#222")

    fig.suptitle("LesionSpeak-LA vs Ground Truth — 5 Subjects",
                 fontsize=14, fontweight="bold", y=1.01)

    out = OUT_DIR / "figC_lesionspeak_la_vs_gt.pdf"
    fig.savefig(out, dpi=180, bbox_inches="tight", facecolor="white")
    fig.savefig(str(out).replace(".pdf",".png"), dpi=180,
                bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("✓ figC_lesionspeak_la_vs_gt")


# ── Run all ────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print(f"\nGenerating qualitative figures → {OUT_DIR}\n{'─'*55}")
    fig_5way()
    fig_ls_vs_gt()
    fig_la_vs_gt()

    import subprocess
    zip_path = ROOT / "outputs/figures_qualitative.zip"
    subprocess.run(["zip", "-j", str(zip_path)] +
                   [str(f) for f in OUT_DIR.glob("fig[ABC]*")], check=True)
    print(f"\nZipped → {zip_path}")
