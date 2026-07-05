"""
Grounding Consistency Evaluation
Checks laterality, modality, and lesion-type accuracy in predicted reports.
"""
import json
import re
import numpy as np
from pathlib import Path
from sklearn.metrics import precision_recall_fscore_support

PREDS = Path("outputs/predictions")
DATA  = Path("data/llava_hint_format")

# ── Load hint test JSON (has structured cues we can parse as GT) ──────────────
with open(DATA / "lesionspeak_test_hint.json") as f:
    hint_test = json.load(f)

# ── Load all predictions ───────────────────────────────────────────────────────
def load_preds(path):
    with open(path) as f:
        d = json.load(f)
    return {r["id"]: r["pred_report"] for r in d}

preds_zs = load_preds(PREDS / "zeroshot_baseline_preds.json")
preds_ls = load_preds(PREDS / "lesionspeak_test_preds_final.json")
preds_hi = load_preds(PREDS / "lesionspeak_hint_preds.json")

# ── Parse ground-truth cues from hint prompt ───────────────────────────────────
def parse_hint(prompt):
    """Extract laterality, modality, lesion classes from [LESION: ...] tag."""
    m = re.search(r"\[LESION:\s*([^\]]+)\]", prompt)
    if not m:
        return None
    hint = m.group(1).lower()

    # Laterality
    if "left" in hint:        lat = "left"
    elif "right" in hint:     lat = "right"
    elif "bilateral" in hint: lat = "bilateral"
    else:                     lat = None

    # Modality
    if "post-contrast" in hint or "t1-weighted (post" in hint: mod = "t1c"
    elif "t1-weighted" in hint:  mod = "t1"
    elif "t2 flair" in hint:     mod = "flair"
    elif "t2-weighted" in hint:  mod = "t2"
    else:                        mod = None

    # Lesion classes
    classes = {
        "enhancing": "enhancing" in hint or "enhancement" in hint,
        "edema":     "edema" in hint,
        "necrotic":  "necrotic" in hint or "necrosis" in hint,
    }
    return {"lat": lat, "mod": mod, "classes": classes}

# ── Check if prediction mentions the attribute ─────────────────────────────────
MODALITY_KEYWORDS = {
    "t1c":   ["post-contrast", "t1c", "t1-weighted with contrast",
               "contrast-enhanced", "after contrast", "enhancement"],
    "t1":    ["t1-weighted", "t1 weighted", "t1w"],
    "t2":    ["t2-weighted", "t2 weighted", "t2w"],
    "flair": ["flair", "fluid attenuated", "t2 flair"],
}

def check_laterality(pred, gt_lat):
    pred = pred.lower()
    if gt_lat == "left":
        return "left" in pred
    elif gt_lat == "right":
        return "right" in pred
    elif gt_lat == "bilateral":
        return "bilateral" in pred or ("left" in pred and "right" in pred)
    return None

def check_modality(pred, gt_mod):
    pred = pred.lower()
    keywords = MODALITY_KEYWORDS.get(gt_mod, [])
    return any(kw in pred for kw in keywords)

def check_lesion_class(pred, cls):
    pred = pred.lower()
    keywords = {
        "enhancing": ["enhanc", "ring-like", "post-contrast", "vascularity"],
        "edema":     ["edema", "oedema", "peritumoral", "surrounding"],
        "necrotic":  ["necrotic", "necrosis", "central necrosis"],
    }
    return any(kw in pred for kw in keywords.get(cls, [cls]))

# ── Evaluate all models ────────────────────────────────────────────────────────
def evaluate(pred_dict, name):
    lat_correct, lat_total = 0, 0
    mod_correct, mod_total = 0, 0
    class_results = {"enhancing": [], "edema": [], "necrotic": []}

    for sample in hint_test:
        sid  = sample["id"]
        pred = pred_dict.get(sid, "")
        if not pred:
            continue

        hint = parse_hint(sample["conversations"][0]["value"])
        if not hint:
            continue

        # Laterality
        if hint["lat"]:
            lat_total += 1
            if check_laterality(pred, hint["lat"]):
                lat_correct += 1

        # Modality
        if hint["mod"]:
            mod_total += 1
            if check_modality(pred, hint["mod"]):
                mod_correct += 1

        # Lesion classes
        for cls, present in hint["classes"].items():
            pred_has = check_lesion_class(pred, cls)
            class_results[cls].append((int(present), int(pred_has)))

    print(f"\n{'═'*50}")
    print(f"  {name}")
    print(f"{'═'*50}")
    print(f"  Laterality accuracy : {lat_correct}/{lat_total} = {lat_correct/lat_total*100:.1f}%")
    print(f"  Modality accuracy   : {mod_correct}/{mod_total} = {mod_correct/mod_total*100:.1f}%")

    all_f1 = []
    for cls, pairs in class_results.items():
        gt_arr = [p[0] for p in pairs]
        pr_arr = [p[1] for p in pairs]
        p, r, f, _ = precision_recall_fscore_support(
            gt_arr, pr_arr, average="binary", zero_division=0)
        print(f"  {cls:12s} P={p*100:.1f}  R={r*100:.1f}  F1={f*100:.1f}")
        all_f1.append(f)

    macro_f1 = np.mean(all_f1) * 100
    print(f"  ─────────────────────────────────────────────")
    print(f"  Macro lesion F1     : {macro_f1:.1f}%")
    print(f"  Laterality acc      : {lat_correct/lat_total*100:.1f}%")
    print(f"  Modality acc        : {mod_correct/mod_total*100:.1f}%")
    return {
        "lat_acc":   round(lat_correct/lat_total*100, 1),
        "mod_acc":   round(mod_correct/mod_total*100, 1),
        "macro_f1":  round(macro_f1, 1),
    }

results = {}
results["Zero-shot"]         = evaluate(preds_zs, "LLaVA-v1.5 (Zero-shot)")
results["LesionSpeak"]       = evaluate(preds_ls, "LesionSpeak")
results["LesionSpeak+Hint"]  = evaluate(preds_hi, "LesionSpeak+Hint (Ours)")

print(f"\n{'═'*55}")
print("  GROUNDING SUMMARY TABLE")
print(f"{'═'*55}")
print(f"  {'Method':<22} {'Lat Acc':>8} {'Mod Acc':>8} {'Lesion F1':>10}")
print(f"  {'─'*50}")
for name, r in results.items():
    print(f"  {name:<22} {r['lat_acc']:>7}% {r['mod_acc']:>7}% {r['macro_f1']:>9}%")
print(f"{'═'*55}")

with open("outputs/predictions/eval_grounding.json", "w") as f:
    json.dump(results, f, indent=2)
print("\nSaved → outputs/predictions/eval_grounding.json")
