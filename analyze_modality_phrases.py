"""
Read-only CPU diagnostic (LesionSpeak / MLHC 2026 paper).

For T1-weighted post-contrast (T1c) test samples, compare the
modality-related sentence in the ground-truth report against the
generated reports of three LesionSpeak variants, and measure how
often each variant mentions modality at all.

No training, no GPU, no writes outside outputs/ -- pure read + text analysis
on existing prediction JSON files.
"""
import json
import re
from pathlib import Path

ROOT = Path("/data/Projects/llava-tumor-baseline/LesionSpeak_SERA")
PRED_DIR = ROOT / "outputs/predictions"
INVENTORY = Path("/data/Projects/llava-tumor-baseline/AutoRG-Brain/autorg_master_inventory_with_reports_and_labels.json")

MODELS = {
    "LesionSpeak-FT":        PRED_DIR / "lesionspeak_test_preds_final.json",
    "LesionSpeak-Mod":       PRED_DIR / "ablation_ls_mod_preds.json",
    "LesionSpeak-LA+V-Mod":  PRED_DIR / "ablation_ls_laplusv_mod_preds.json",
}

# Modality-indicating phrases (case-insensitive). \bT1\b / \bT2\b only match
# the standalone token (no \b between digit and following letter, so this
# does not match inside "T1WI", "T1C", etc. -- those are matched by their
# own alternatives).
MODALITY_RE = re.compile(
    r"\b("
    r"T1[\s-]?weighted|T2[\s-]?weighted|"
    r"T1WI|T2WI|T1C\b|T1[\s-]C\b|T2FLAIR|FLAIR|"
    r"post[\s-]?contrast|contrast[\s-]?enhanc\w*|contrast administration|"
    r"T1|T2"
    r")\b",
    re.IGNORECASE,
)

# All test images analysed here ARE T1c (post-contrast T1). This sub-pattern
# checks whether the report's modality phrase actually says so (vs. a
# generic "T1WI"/"T1-weighted" that doesn't specify pre- vs. post-contrast).
POST_CONTRAST_RE = re.compile(
    r"\b(T1C\b|T1[\s-]C\b|post[\s-]?contrast|contrast[\s-]?enhanc\w*|contrast administration)\b",
    re.IGNORECASE,
)

SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def split_sentences(text):
    text = (text or "").strip()
    if not text:
        return []
    return [s.strip() for s in SENT_SPLIT_RE.split(text) if s.strip()]


def modality_sentence(text):
    for s in split_sentences(text):
        if MODALITY_RE.search(s):
            return s
    return None


def main():
    inventory = json.load(open(INVENTORY))
    t1c_ids = {
        x["case_id"]
        for x in inventory
        if x["split"] == "test" and x["case_id"].rsplit("-", 1)[-1] == "t1c"
    }
    print(f"T1c test samples in master inventory: {len(t1c_ids)}")

    preds = {}
    for model, path in MODELS.items():
        data = json.load(open(path))
        by_id = {x["id"]: x for x in data if x["id"] in t1c_ids}
        preds[model] = by_id
        print(f"{model}: {len(by_id)} T1c predictions loaded from {path.name}")

    # common ids across all three models, in stable order
    common_ids = sorted(set.intersection(*(set(p.keys()) for p in preds.values())))
    print(f"Common T1c ids across all 3 models: {len(common_ids)}\n")

    # ---- 1) side-by-side modality-sentence comparison for 5 samples ----
    sample_ids = common_ids[:5]
    print("=" * 100)
    print("SIDE-BY-SIDE MODALITY-RELATED SENTENCE (5 T1c test samples)")
    print("=" * 100)
    for sid in sample_ids:
        gt_text = preds["LesionSpeak-FT"][sid]["gt_report"]  # gt is identical across files
        gt_sent = modality_sentence(gt_text)
        print(f"\n--- {sid} ---")
        print(f"  [GT]  {gt_sent if gt_sent else '(no modality-related sentence in GT)'}")
        for model in MODELS:
            pred_text = preds[model][sid]["pred_report"]
            pred_sent = modality_sentence(pred_text)
            label = f"[{model}]"
            print(f"  {label:<22} {pred_sent if pred_sent else '(ABSENT -- no modality phrase in generated report)'}")

    # ---- 2) fraction of T1c samples with / without any modality phrase ----
    print("\n" + "=" * 100)
    print("FRACTION OF T1c TEST SAMPLES (n={}) MENTIONING MODALITY ANYWHERE IN GENERATED REPORT".format(len(common_ids)))
    print("=" * 100)
    print(f"{'Model':<22} {'with modality phrase':>22} {'without (ABSENT)':>20}")
    for model in MODELS:
        by_id = preds[model]
        n = len(common_ids)
        with_phrase = sum(1 for sid in common_ids if MODALITY_RE.search(by_id[sid]["pred_report"] or ""))
        without = n - with_phrase
        print(f"{model:<22} {with_phrase:>10d}/{n} ({100*with_phrase/n:5.1f}%) "
              f"{without:>8d}/{n} ({100*without/n:5.1f}%)")

    # ---- 3) bonus: post-contrast/T1C-specific phrasing vs. generic T1WI ----
    # All 141 GT reports are T1c; does the report say so explicitly, or just
    # use a generic "T1WI"/"T1-weighted" that doesn't distinguish pre/post contrast?
    print("\n" + "=" * 100)
    print("OF THOSE THAT MENTION MODALITY: explicit post-contrast/T1C phrasing vs. generic T1/T1WI only")
    print("(all 141 images here ARE T1c, so 'explicit' = correctly reflects the contrast state)")
    print("=" * 100)
    print(f"{'Source':<22} {'explicit post-contrast/T1C':>28} {'generic T1/T1WI only':>22}")

    gt_explicit = sum(1 for sid in common_ids if POST_CONTRAST_RE.search(preds["LesionSpeak-FT"][sid]["gt_report"] or ""))
    n = len(common_ids)
    print(f"{'Ground truth':<22} {gt_explicit:>14d}/{n} ({100*gt_explicit/n:5.1f}%) "
          f"{n-gt_explicit:>12d}/{n} ({100*(n-gt_explicit)/n:5.1f}%)")
    for model in MODELS:
        by_id = preds[model]
        explicit = sum(1 for sid in common_ids if POST_CONTRAST_RE.search(by_id[sid]["pred_report"] or ""))
        print(f"{model:<22} {explicit:>14d}/{n} ({100*explicit/n:5.1f}%) "
              f"{n-explicit:>12d}/{n} ({100*(n-explicit)/n:5.1f}%)")

    print("\nmilestone: modality_phrase_analysis_done")


if __name__ == "__main__":
    main()
