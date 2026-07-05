"""
Run grounding consistency eval on all ablation prediction files.
Run from: /data/Projects/llava-tumor-baseline/LesionSpeak_SERA/
"""
import json, re
import numpy as np
from pathlib import Path
from sklearn.metrics import precision_recall_fscore_support

ROOT  = Path("/data/Projects/llava-tumor-baseline/LesionSpeak_SERA")
PREDS = ROOT / "outputs/predictions"
DATA  = ROOT / "data/llava_hint_format"

# Load hint test JSON — ground truth source
with open(DATA / "lesionspeak_test_hint.json") as f:
    hint_test = json.load(f)

# ── GT parsing (same as eval_grounding.py) ─────────────────────────────────────
def parse_hint(prompt):
    m = re.search(r"\[LESION:\s*([^\]]+)\]", prompt)
    if not m: return None
    hint = m.group(1).lower()
    if "left" in hint:        lat = "left"
    elif "right" in hint:     lat = "right"
    elif "bilateral" in hint: lat = "bilateral"
    else:                     lat = None
    if "post-contrast" in hint or "t1-weighted (post" in hint: mod = "t1c"
    elif "t1-weighted" in hint: mod = "t1"
    elif "t2 flair" in hint:    mod = "flair"
    elif "t2-weighted" in hint: mod = "t2"
    else:                       mod = None
    classes = {
        "enhancing": "enhancing" in hint or "enhancement" in hint,
        "edema":     "edema" in hint,
        "necrotic":  "necrotic" in hint or "necrosis" in hint,
    }
    return {"lat": lat, "mod": mod, "classes": classes}

MODALITY_KEYWORDS = {
    "t1c":   ["post-contrast","t1c","t1-weighted with contrast",
               "contrast-enhanced","after contrast","enhancement"],
    "t1":    ["t1-weighted","t1 weighted","t1w"],
    "t2":    ["t2-weighted","t2 weighted","t2w"],
    "flair": ["flair","fluid attenuated","t2 flair"],
}

def check_laterality(pred, gt_lat):
    pred = pred.lower()
    if gt_lat == "left":     return "left" in pred
    elif gt_lat == "right":  return "right" in pred
    elif gt_lat == "bilateral":
        return "bilateral" in pred or ("left" in pred and "right" in pred)
    return None

def check_modality(pred, gt_mod):
    pred = pred.lower()
    return any(kw in pred for kw in MODALITY_KEYWORDS.get(gt_mod, []))

def check_classes(pred, gt_classes):
    pred = pred.lower()
    preds_bin, gts_bin = [], []
    for cls, gt_val in gt_classes.items():
        if cls == "enhancing":
            pred_val = "enhancing" in pred or "enhancement" in pred
        elif cls == "edema":
            pred_val = "edema" in pred
        elif cls == "necrotic":
            pred_val = "necrotic" in pred or "necrosis" in pred
        else:
            pred_val = False
        preds_bin.append(int(pred_val))
        gts_bin.append(int(gt_val))
    return preds_bin, gts_bin

# Build GT lookup from hint test
gt_lookup = {}
for s in hint_test:
    cue = parse_hint(s["conversations"][0]["value"])
    if cue:
        gt_lookup[s["id"]] = cue

# ── Evaluate one pred file ─────────────────────────────────────────────────────
def evaluate_grounding(pred_path):
    with open(pred_path) as f:
        preds = {r["id"]: r["pred_report"] for r in json.load(f)}

    lat_correct, lat_total = 0, 0
    mod_correct, mod_total = 0, 0
    all_pred_cls, all_gt_cls = [], []

    for case_id, gt in gt_lookup.items():
        pred = preds.get(case_id, "")
        if not pred:
            continue

        # Laterality
        if gt["lat"]:
            result = check_laterality(pred, gt["lat"])
            if result is not None:
                lat_correct += int(result)
                lat_total += 1

        # Modality
        if gt["mod"]:
            mod_correct += int(check_modality(pred, gt["mod"]))
            mod_total += 1

        # Lesion classes
        p_cls, g_cls = check_classes(pred, gt["classes"])
        all_pred_cls.extend(p_cls)
        all_gt_cls.extend(g_cls)

    lat_acc = 100 * lat_correct / lat_total if lat_total > 0 else 0
    mod_acc = 100 * mod_correct / mod_total if mod_total > 0 else 0

    if sum(all_gt_cls) > 0:
        _, _, f1, _ = precision_recall_fscore_support(
            all_gt_cls, all_pred_cls, average="binary", zero_division=0)
        cls_f1 = 100 * f1
    else:
        cls_f1 = 0.0

    return lat_acc, mod_acc, cls_f1

# ── All models to evaluate ────────────────────────────────────────────────────
MODELS = [
    ("Zero-shot",              PREDS / "zeroshot_baseline_preds.json"),
    ("LesionSpeak",            PREDS / "lesionspeak_test_preds_final.json"),
    ("LesionSpeak-LA (oracle)",PREDS / "lesionspeak_hint_preds.json"),
    ("LesionSpeak-LA (img only)",PREDS / "lesionspeak_LA_imageonly_preds.json"),
    ("LS-Lat",                 PREDS / "ablation_ls_lat_preds.json"),
    ("LS-Mod",                 PREDS / "ablation_ls_mod_preds.json"),
    ("LS-Class",               PREDS / "ablation_ls_class_preds.json"),
    ("LS-LA+V-Full",           PREDS / "ablation_ls_la_plusv_full_preds.json"),
    ("LS-LA+V-Lat",            PREDS / "ablation_ls_la_plusv_lat_preds.json"),
    ("LS-LA+V-Mod",            PREDS / "ablation_ls_la_plusv_mod_preds.json"),
    ("LS-LA+V-Class",          PREDS / "ablation_ls_la_plusv_class_preds.json"),
]

print(f"\n{'='*65}")
print(f"  {'Model':<28} {'Lat Acc':>8} {'Mod Acc':>8} {'Lesion F1':>10}")
print(f"  {'-'*58}")

all_results = {}
for name, path in MODELS:
    if not path.exists():
        print(f"  {name:<28}  MISSING: {path.name}")
        continue
    lat, mod, f1 = evaluate_grounding(path)
    all_results[name] = {"lat_acc": lat, "mod_acc": mod, "lesion_f1": f1}
    print(f"  {name:<28} {lat:>7.1f}% {mod:>7.1f}% {f1:>9.1f}%")

print(f"{'='*65}")

# Save
out = ROOT / "outputs/predictions/grounding_ablation_results.json"
with open(out, "w") as f:
    json.dump(all_results, f, indent=2)
print(f"\nSaved → {out}")
