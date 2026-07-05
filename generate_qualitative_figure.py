"""
Generate qualitative analysis figure for LesionSpeak paper.

Layout: N cases × 6 columns
  Col 0: MRI image
  Col 1: Ground truth
  Col 2: LLaVA-v1.5 (zero-shot)
  Col 3: LLaVA-Med (zero-shot)
  Col 4: LesionSpeak (fine-tuned, no hint)
  Col 5: LesionSpeak-LA (oracle / proposed)

Grounding keywords are highlighted in each report:
  GREEN  = correct anatomical term present
  RED    = known error pattern detected
  PLAIN  = neutral

Run from: /data/Projects/llava-tumor-baseline/LesionSpeak_SERA/
Output:   outputs/figures_v3/fig_qualitative.pdf
          outputs/figures_v3/fig_qualitative.png
"""

import json, re, textwrap
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyBboxPatch
import nibabel as nib
from pathlib import Path
from PIL import Image

ROOT  = Path("/data/Projects/llava-tumor-baseline/LesionSpeak_SERA")
PREDS = ROOT / "outputs/predictions"
IMG   = ROOT / "rendered_images/test"
OUT   = ROOT / "outputs/figures_v3"
OUT.mkdir(exist_ok=True)

# ── Load all prediction files ─────────────────────────────────────────────────
def load_preds(fname):
    p = PREDS / fname
    if not p.exists():
        print(f"  MISSING: {fname}")
        return {}
    with open(p) as f:
        d = json.load(f)
    return {r["id"]: r for r in d}

preds_zs  = load_preds("zeroshot_baseline_preds.json")
preds_med = load_preds("llava_med_preds.json")
preds_ls  = load_preds("lesionspeak_test_preds_final.json")
preds_la  = load_preds("lesionspeak_hint_preds.json")     # oracle

# ── Select representative cases ───────────────────────────────────────────────
# Strategy: pick 3 cases where LesionSpeak-LA is clearly best
# covering 3 different cohorts + modalities
# Edit these case_ids to your preferred examples after inspecting predictions

def find_good_cases(n=3):
    """Auto-select cases where LA report mentions correct laterality."""
    from collections import defaultdict
    import random

    # Load hint test to get GT laterality
    with open(ROOT / "data/llava_hint_format/lesionspeak_test_hint.json") as f:
        hint_data = json.load(f)
    gt_lat = {}
    gt_cohort = {}
    for s in hint_data:
        cid = s["id"]
        m = re.search(r"\[LESION:\s*([^\]]+)\]", s["conversations"][0]["value"])
        if m:
            h = m.group(1).lower()
            if "left" in h:   gt_lat[cid] = "left"
            elif "right" in h: gt_lat[cid] = "right"
            else:              gt_lat[cid] = "bilateral"
        # Cohort from case_id prefix
        if "GLI" in cid:   gt_cohort[cid] = "GLI"
        elif "MEN" in cid: gt_cohort[cid] = "MEN"
        elif "MET" in cid: gt_cohort[cid] = "MET"
        elif "WMH" in cid or "wmh" in cid.lower(): gt_cohort[cid] = "WMH"
        else:              gt_cohort[cid] = "UNK"

    # Score each case
    scored = []
    for cid, lat in gt_lat.items():
        if cid not in preds_la: continue
        la_pred  = preds_la[cid]["pred_report"].lower()
        zs_pred  = preds_zs.get(cid, {}).get("pred_report", "").lower()
        ls_pred  = preds_ls.get(cid, {}).get("pred_report", "").lower()

        # LA correct laterality
        la_correct = lat in la_pred
        # ZS wrong laterality (at least one wrong side mentioned)
        opposite = "right" if lat == "left" else ("left" if lat == "right" else "")
        zs_wrong = opposite and opposite in zs_pred and lat not in zs_pred

        score = int(la_correct) * 2 + int(zs_wrong)
        if score >= 2 and len(preds_la[cid]["pred_report"]) > 60:
            cohort = gt_cohort.get(cid, "UNK")
            scored.append((score, cohort, cid))

    # Pick diverse cohorts
    by_cohort = defaultdict(list)
    for score, cohort, cid in sorted(scored, reverse=True):
        by_cohort[cohort].append(cid)

    chosen = []
    for cohort in ["GLI", "MEN", "WMH", "MET"]:
        if by_cohort[cohort] and len(chosen) < n:
            chosen.append(by_cohort[cohort][0])

    # Fill remaining randomly if needed
    all_ids = [c for _, _, c in scored]
    random.shuffle(all_ids)
    for cid in all_ids:
        if len(chosen) >= n: break
        if cid not in chosen:
            chosen.append(cid)

    return chosen[:n]


# ── Report text wrapper ───────────────────────────────────────────────────────
def wrap_report(text, width=42):
    """Wrap report text to fixed width."""
    if not text or text.strip() == "":
        return "[No prediction]"
    return "\n".join(textwrap.wrap(text.strip(), width=width))

# ── Keyword highlighting ──────────────────────────────────────────────────────
LAT_KEYWORDS  = ["left", "right", "bilateral"]
MOD_KEYWORDS  = ["t1-weighted", "t1c", "post-contrast", "contrast-enhanced",
                  "t2-weighted", "t2 flair", "flair", "t1w", "t2w"]
CLASS_KEYWORDS= ["enhancing", "enhancement", "edema", "necrotic", "necrosis",
                  "ring", "peritumoral", "white matter", "hyperintensit",
                  "infarct"]

def classify_keywords(text):
    """Return sets of present keyword categories."""
    t = text.lower()
    present = set()
    for kw in LAT_KEYWORDS:
        if kw in t: present.add(("lat", kw))
    for kw in MOD_KEYWORDS:
        if kw in t: present.add(("mod", kw))
    for kw in CLASS_KEYWORDS:
        if kw in t: present.add(("cls", kw))
    return present

# ── Draw text with inline keyword colouring ───────────────────────────────────
def render_report_text(ax, text, gt_keywords, x=0.05, y=0.95, fontsize=6.0,
                        width=42, max_lines=9):
    """
    Render report text with green/red keyword highlighting.
    gt_keywords: set of (type, keyword) tuples from ground truth.
    """
    if not text or text.strip() == "":
        ax.text(x, y, "[No prediction generated]",
                transform=ax.transAxes, fontsize=fontsize,
                color="#999999", va="top", wrap=True)
        return

    # Wrap text
    wrapped = textwrap.fill(text.strip(), width=width)
    lines   = wrapped.split("\n")[:max_lines]

    pred_kws = classify_keywords(text)
    gt_kw_set = {kw for _, kw in gt_keywords}

    dy = fontsize * 1.45 / (ax.get_window_extent().height + 1e-6) \
         if ax.get_window_extent().height > 1 else 0.085

    ypos = y
    for line in lines:
        words = line.split()
        xpos  = x
        for word in words:
            w_clean = re.sub(r"[^a-z0-9\-]", "", word.lower())
            # Determine colour
            color = "black"
            for kw in gt_kw_set:
                if kw in w_clean or w_clean in kw:
                    # Present in both GT and pred → green (correct)
                    color = "#1D9E75"
                    break
            # Check for wrong laterality (present in pred but opposite of GT)
            gt_lats = {kw for t, kw in gt_keywords if t == "lat"}
            if w_clean in ["left", "right", "bilateral"] and w_clean not in gt_lats:
                color = "#C02020"  # wrong laterality → red

            ax.text(xpos, ypos, word + " ",
                    transform=ax.transAxes, fontsize=fontsize,
                    color=color, va="top")
            # Advance x — approximate char width
            xpos += len(word) * fontsize * 0.0046 + fontsize * 0.0046
            if xpos > 0.97:
                break

        ypos -= dy
        if ypos < 0.04:
            break

# ── Draw a single report panel ────────────────────────────────────────────────
def draw_report_panel(ax, text, label, color, gt_keywords,
                       is_best=False, is_gt=False):
    ax.axis("off")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)

    # Background + border
    lw = 1.5 if (is_best or is_gt) else 0.5
    edgecolor = color if (is_best or is_gt) else "#BBBBBB"
    facecolor = "#F8FFF8" if is_gt else ("#F0F6FF" if is_best else "white")
    rect = FancyBboxPatch((0.01, 0.01), 0.98, 0.98,
                           boxstyle="round,pad=0.01",
                           linewidth=lw, edgecolor=edgecolor,
                           facecolor=facecolor,
                           transform=ax.transAxes, zorder=0)
    ax.add_patch(rect)

    # Label tag
    ax.text(0.05, 0.97, label,
            transform=ax.transAxes, fontsize=5.5, fontweight="bold",
            color=color, va="top", zorder=2)

    # Report text
    render_report_text(ax, text, gt_keywords,
                       x=0.05, y=0.89, fontsize=5.8, width=40)

# ── Main figure generation ────────────────────────────────────────────────────
def generate_figure(case_ids, n_cols=6, output_name="fig_qualitative"):

    n_cases = len(case_ids)
    col_ratios = [1.0, 1.5, 1.5, 1.5, 1.5, 1.5]  # image col narrower

    fig_w = 18.0
    fig_h = n_cases * 3.2 + 0.8  # rows + header

    fig = plt.figure(figsize=(fig_w, fig_h), facecolor="white")

    # Column headers
    col_labels = [
        ("MRI image", "#444444"),
        ("Ground truth", "#0F6E56"),
        ("LLaVA-v1.5\n(zero-shot)", "#888888"),
        ("LLaVA-Med\n(zero-shot)", "#888888"),
        ("LesionSpeak\n(fine-tuned)", "#185FA5"),
        ("LesionSpeak-LA ★\n(proposed)", "#534AB7"),
    ]

    header_h  = 0.5 / fig_h
    row_h     = (1.0 - header_h) / n_cases

    col_starts = [0.01]
    total_w = sum(col_ratios)
    usable  = 0.98
    for r in col_ratios[:-1]:
        col_starts.append(col_starts[-1] + r / total_w * usable)
    col_widths = [r / total_w * usable for r in col_ratios]

    # Draw column headers
    for j, (lbl, col) in enumerate(col_labels):
        ax = fig.add_axes([col_starts[j], 1.0 - header_h,
                           col_widths[j] - 0.005, header_h - 0.005])
        ax.axis("off")
        ax.set_facecolor("#F5F5F5")
        ax.text(0.5, 0.5, lbl, transform=ax.transAxes,
                fontsize=7.5, fontweight="bold", color=col,
                ha="center", va="center", multialignment="center")
        for spine in ["top","bottom","left","right"]:
            ax.spines[spine].set_visible(False)
        if j == 5:
            ax.patch.set_facecolor("#F0EEFF")

    # Draw each case row
    for i, case_id in enumerate(case_ids):
        ybot = 1.0 - header_h - (i + 1) * row_h
        ytop = ybot + row_h

        # ── Column 0: MRI image ──────────────────────────────────────────────
        ax_img = fig.add_axes([col_starts[0], ybot + 0.01,
                               col_widths[0] - 0.005, row_h - 0.02])
        ax_img.axis("off")

        img_path = IMG / f"{case_id}.png"
        if img_path.exists():
            img = np.array(Image.open(img_path).convert("RGB"))
            ax_img.imshow(img, cmap="gray", aspect="equal")
        else:
            ax_img.set_facecolor("#111111")
            ax_img.text(0.5, 0.5, f"{case_id[:20]}\n(image missing)",
                        transform=ax_img.transAxes,
                        fontsize=5, color="white", ha="center", va="center")

        # Case label below image
        short_id = case_id.replace("BraTS-","").replace("-000","")
        ax_img.set_title(short_id, fontsize=5.5, color="#555555", pad=2)

        # ── Get GT report + keywords ─────────────────────────────────────────
        gt_rec = preds_la.get(case_id) or preds_ls.get(case_id) or {}
        gt_text = gt_rec.get("gt_report", "")
        gt_kws  = classify_keywords(gt_text)

        # ── Columns 1–5: reports ─────────────────────────────────────────────
        reports = [
            (gt_text,
             "Ground truth",         "#0F6E56", False, True),
            (preds_zs.get(case_id, {}).get("pred_report", ""),
             "LLaVA-v1.5",           "#888888", False, False),
            (preds_med.get(case_id, {}).get("pred_report", ""),
             "LLaVA-Med",            "#888888", False, False),
            (preds_ls.get(case_id, {}).get("pred_report", ""),
             "LesionSpeak",          "#185FA5", False, False),
            (preds_la.get(case_id, {}).get("pred_report", ""),
             "LesionSpeak-LA ★",     "#534AB7", True,  False),
        ]

        for j, (rtext, rlabel, rcol, is_best, is_gt) in enumerate(reports):
            ax = fig.add_axes([col_starts[j+1], ybot + 0.01,
                               col_widths[j+1] - 0.005, row_h - 0.02])
            draw_report_panel(ax, rtext, rlabel, rcol, gt_kws,
                              is_best=is_best, is_gt=is_gt)

        # Row separator line
        if i < n_cases - 1:
            line = plt.Line2D([0.01, 0.99], [ybot, ybot],
                              transform=fig.transFigure,
                              color="#E0E0E0", linewidth=0.5, zorder=10)
            fig.add_artist(line)

    # ── Legend ────────────────────────────────────────────────────────────────
    legend_y = 0.008
    legend_items = [
        mpatches.Patch(facecolor="#E0FFE8", edgecolor="#1D9E75",
                       linewidth=1.2, label="Correct anatomical term"),
        mpatches.Patch(facecolor="#FFE8E8", edgecolor="#C02020",
                       linewidth=1.2, label="Wrong laterality"),
        mpatches.Patch(facecolor="white",  edgecolor="#534AB7",
                       linewidth=1.5, label="LesionSpeak-LA (★ proposed)"),
        mpatches.Patch(facecolor="white",  edgecolor="#0F6E56",
                       linewidth=1.5, label="Ground truth"),
    ]
    fig.legend(handles=legend_items, loc="lower center",
               bbox_to_anchor=(0.5, legend_y),
               ncol=4, fontsize=7, framealpha=0.9,
               edgecolor="#CCCCCC")

    plt.subplots_adjust(left=0, right=1, top=1, bottom=0.04)

    for ext in ["pdf", "png"]:
        path = OUT / f"{output_name}.{ext}"
        fig.savefig(path, dpi=250 if ext=="png" else 200,
                    bbox_inches="tight", facecolor="white",
                    pad_inches=0.05)
        print(f"✓ Saved → {path}")

    plt.close(fig)


# ── Run ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("Selecting representative cases...", flush=True)
    case_ids = find_good_cases(n=3)
    print(f"Selected: {case_ids}")

    print("Generating figure...", flush=True)
    generate_figure(case_ids, output_name="fig_qualitative")

    # Optional: generate a second figure with contour ablation comparison
    # Uncomment to also produce fig_qualitative_contour.pdf
    # -----------------------------------------------------------------------
    # preds_lav = load_preds("ablation_ls_laplusv_mod_preds.json")
    # ... add LS-LA+V-Mod as a 7th column variant
    # -----------------------------------------------------------------------

    print("\nDone. Files saved to outputs/figures_v3/")
    print("  fig_qualitative.pdf  — vector, for paper submission")
    print("  fig_qualitative.png  — raster, for preview")