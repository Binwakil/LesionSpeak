"""
STEP 1: Generate all ablation train/test JSONs
Run from: /data/Projects/llava-tumor-baseline/LesionSpeak_SERA/

Produces:
  Train JSONs (with partial hints):
    data/ablation/train_lat_only.json
    data/ablation/train_mod_only.json
    data/ablation/train_class_only.json
    data/ablation/train_full_hint.json    ← same as existing hint train (copy)
    data/ablation/train_contour_lat.json
    data/ablation/train_contour_mod.json
    data/ablation/train_contour_class.json
    data/ablation/train_contour_full.json

  Test JSON (plain image, no hint, no contour — used for ALL ablation models):
    data/ablation/test_image_only.json    ← same as lesionspeak_test_png.json

  Contour PNGs:
    rendered_images/contour/{case_id}.png
"""

import json, re, cv2, sys
import numpy as np
import nibabel as nib
from pathlib import Path

ROOT     = Path("/data/Projects/llava-tumor-baseline/LesionSpeak_SERA")
TRAIN_HINT = ROOT / "data/llava_hint_format/lesionspeak_train_hint.json"
TEST_PLAIN = ROOT / "data/llava_png_format/lesionspeak_test_png.json"
INVENTORY  = ROOT / "data/autorg_master_inventory_with_reports_and_labels.json"
OUT_DIR    = ROOT / "data/ablation"
CONTOUR_DIR= ROOT / "rendered_images/contour"
OUT_DIR.mkdir(exist_ok=True)
CONTOUR_DIR.mkdir(exist_ok=True)

# ── Load data ──────────────────────────────────────────────────────────────────
print("Loading training hint data...")
with open(TRAIN_HINT) as f:
    train_hint = json.load(f)

print("Loading plain test data...")
with open(TEST_PLAIN) as f:
    test_plain = json.load(f)

print(f"Train: {len(train_hint)} | Test: {len(test_plain)}")

# ── Hint manipulation functions ────────────────────────────────────────────────
def extract_hint_inner(text):
    m = re.search(r"\[LESION:\s*(.*?)\]", text)
    return m.group(1) if m else None

def rebuild_hint(text, new_inner):
    return re.sub(r"\[LESION:.*?\]", f"[LESION: {new_inner}]", text)

def get_lat(parts):
    for p in parts:
        if any(kw in p.lower() for kw in ["hemisphere", "bilateral", "midline"]):
            return p.strip()
    return "unknown location"

def get_mod(parts):
    for p in parts:
        if "modality" in p.lower():
            return p.strip()
    return "modality: unknown"

def get_classes(parts):
    classes = [p.strip() for p in parts
               if "hemisphere" not in p.lower()
               and "bilateral" not in p.lower()
               and "modality" not in p.lower()
               and p.strip()]
    return "; ".join(classes) if classes else "lesion"

def apply_variant(sample, variant_fn):
    """Apply a hint variant function to a sample's conversation."""
    s = dict(sample)
    convs = list(s["conversations"])
    c0 = dict(convs[0])
    inner = extract_hint_inner(c0["value"])
    if inner:
        parts = [p.strip() for p in inner.split(";")]
        new_inner = variant_fn(parts)
        c0["value"] = rebuild_hint(c0["value"], new_inner)
    convs[0] = c0
    s["conversations"] = convs
    return s

# Variant functions
variants = {
    "lat_only":   lambda parts: get_lat(parts),
    "mod_only":   lambda parts: get_mod(parts),
    "class_only": lambda parts: get_classes(parts),
    "full_hint":  lambda parts: "; ".join(p.strip() for p in parts),
}

# ── Write text-hint train JSONs ────────────────────────────────────────────────
print("\nGenerating text-hint train JSONs...")
for name, fn in variants.items():
    out = [apply_variant(s, fn) for s in train_hint]
    path = OUT_DIR / f"train_{name}.json"
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"  ✓ {path.name}  ({len(out)} samples)")

    # Show example
    ex = extract_hint_inner(out[0]["conversations"][0]["value"])
    print(f"    Example hint: [{ex}]")

# ── Write test JSON (image only, no hint) ─────────────────────────────────────
print("\nWriting image-only test JSON...")
path = OUT_DIR / "test_image_only.json"
with open(path, "w") as f:
    json.dump(test_plain, f, indent=2)
print(f"  ✓ {path.name}  ({len(test_plain)} samples)")

# ── Generate contour PNGs ──────────────────────────────────────────────────────
print("\nGenerating contour-overlaid PNGs...")
with open(INVENTORY) as f:
    inventory = json.load(f)

# Collect all test case IDs for contour generation
test_ids = {s["id"] for s in test_plain}
train_ids = {s["id"] for s in train_hint}
all_ids = test_ids | train_ids

success, skip = 0, 0
for case_id, meta in inventory.items():
    if case_id not in all_ids:
        continue

    # Determine which rendered_images folder to use
    split = "test" if case_id in test_ids else "train"
    png_path = ROOT / f"rendered_images/{split}/{case_id}.png"
    out_png  = CONTOUR_DIR / f"{case_id}.png"

    if out_png.exists():
        success += 1
        continue

    if not png_path.exists():
        skip += 1
        continue

    try:
        # Load PNG
        img = cv2.imread(str(png_path))
        if img is None: skip += 1; continue
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if len(img.shape) == 2 else img

        # Load segmentation mask
        seg_path = meta.get("seg_path") or meta.get("segmentation_path")
        if not seg_path:
            # Try to find from raw_data
            seg_path = meta.get("mask_path")
        if not seg_path:
            skip += 1; continue

        mask_nii = nib.load(seg_path)
        mask = mask_nii.get_fdata()

        # Best slice (same as training preprocessing)
        slice_counts = [np.sum(mask[:, :, z] > 0) for z in range(mask.shape[2])]
        best_z = int(np.argmax(slice_counts))
        mask_slice = (mask[:, :, best_z] > 0).astype(np.uint8) * 255

        # Resize to match image size (should be 336x336)
        H, W = img.shape[:2]
        mask_resized = cv2.resize(mask_slice, (W, H), interpolation=cv2.INTER_NEAREST)

        # Draw contour in bright green (visible on grayscale MRI)
        contours, _ = cv2.findContours(
            mask_resized, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(img, contours, -1, (0, 220, 0), thickness=2)

        cv2.imwrite(str(out_png), img)
        success += 1

    except Exception as e:
        skip += 1
        if skip <= 3:
            print(f"  Skip {case_id}: {e}")

print(f"  Contour PNGs: {success} success, {skip} skipped")

# ── Write contour train JSONs ──────────────────────────────────────────────────
print("\nGenerating contour train JSONs...")

def to_contour_path(path_str):
    """Replace rendered_images/train/ or rendered_images/test/ with contour/"""
    p = Path(path_str)
    return str(CONTOUR_DIR / p.name)

for name, fn in variants.items():
    out = []
    for s in train_hint:
        s2 = apply_variant(s, fn)
        # Replace image path with contour version
        contour_path = to_contour_path(s2["image"])
        if Path(contour_path).exists():
            s2["image"] = contour_path
        # If contour doesn't exist, fall back to original
        out.append(s2)

    path = OUT_DIR / f"train_contour_{name}.json"
    with open(path, "w") as f:
        json.dump(out, f, indent=2)

    contour_count = sum(1 for s in out if "contour" in s["image"])
    print(f"  ✓ {path.name}  ({contour_count}/{len(out)} have contour images)")

# ── Summary ────────────────────────────────────────────────────────────────────
print("\n" + "="*60)
print("GENERATED FILES:")
for f in sorted(OUT_DIR.iterdir()):
    print(f"  {f.name}")
print(f"\nContour PNGs: {CONTOUR_DIR}  ({sum(1 for _ in CONTOUR_DIR.iterdir())} files)")
print("\nNext: run step2_train_ablations.sh")
