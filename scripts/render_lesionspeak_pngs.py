import json
from pathlib import Path
import numpy as np
import nibabel as nib
from PIL import Image

ROOT = Path("/data/Projects/llava-tumor-baseline/LesionSpeak_SERA")
INPUT_FILES = {
    "train": ROOT / "data" / "autorg_train_ready.json",
    "val": ROOT / "data" / "autorg_val_ready.json",
    "test": ROOT / "data" / "autorg_test_ready.json",
}
OUT_ROOT = ROOT / "rendered_images"

def normalize_to_uint8(arr):
    arr = arr.astype(np.float32)
    lo = np.percentile(arr, 1)
    hi = np.percentile(arr, 99)
    if hi <= lo:
        lo, hi = arr.min(), arr.max()
    if hi <= lo:
        return np.zeros(arr.shape, dtype=np.uint8)
    arr = np.clip(arr, lo, hi)
    arr = (arr - lo) / (hi - lo + 1e-8)
    arr = (arr * 255.0).astype(np.uint8)
    return arr

def largest_lesion_slice(label_vol):
    # assume axial slices along last dimension
    areas = [(label_vol[:, :, i] > 0).sum() for i in range(label_vol.shape[2])]
    idx = int(np.argmax(areas))
    if max(areas) == 0:
        idx = label_vol.shape[2] // 2
    return idx

def save_png(arr2d, out_path):
    img = Image.fromarray(arr2d)
    img = img.convert("L")
    img.save(out_path)

all_stats = {}

for split, in_file in INPUT_FILES.items():
    with open(in_file) as f:
        rows = json.load(f)

    out_dir = OUT_ROOT / split
    out_dir.mkdir(parents=True, exist_ok=True)

    converted = []
    skipped = []

    for row in rows:
        case_id = row["case_id"]
        image_path = Path(row["image"])
        label_path = Path(row["label"])

        try:
            img_nii = nib.load(str(image_path))
            lbl_nii = nib.load(str(label_path))

            img = img_nii.get_fdata()
            lbl = lbl_nii.get_fdata()

            if img.ndim != 3:
                skipped.append((case_id, "image not 3D"))
                continue
            if lbl.ndim != 3:
                skipped.append((case_id, "label not 3D"))
                continue

            z = largest_lesion_slice(lbl)
            img_slice = img[:, :, z]

            img_uint8 = normalize_to_uint8(img_slice)

            rel_name = f"{case_id}.png"
            out_path = out_dir / rel_name
            save_png(img_uint8, out_path)

            row["image_png"] = str(out_path.resolve())
            row["slice_index"] = int(z)
            converted.append(row)

        except Exception as e:
            skipped.append((case_id, str(e)))

    out_json = ROOT / "data" / f"autorg_{split}_rendered.json"
    with open(out_json, "w") as f:
        json.dump(converted, f, indent=2)

    all_stats[split] = {
        "converted": len(converted),
        "skipped": len(skipped),
        "skipped_examples": skipped[:10],
        "json": str(out_json)
    }

print(json.dumps(all_stats, indent=2))
