import json, numpy as np, nibabel as nib
from pathlib import Path

ROOT = Path("/data/Projects/llava-tumor-baseline/LesionSpeak_SERA")

MODAL_NAMES = {
    "T1WI": "T1-weighted", "T2WI": "T2-weighted",
    "T2FLAIR": "T2 FLAIR", "DWI": "DWI", "ADC": "ADC"
}

def derive_hint(label_path, modal):
    if not label_path or not Path(label_path).exists():
        return None
    try:
        lbl = nib.load(label_path).get_fdata().astype(np.int32)
        if lbl.ndim == 4: lbl = lbl[..., 0]
        if lbl.sum() == 0: return None
        mask = (lbl > 0).astype(np.int32)
        cx = mask.shape[0] // 2
        side = "left" if mask[:cx].sum() > mask[cx:].sum() * 1.5 else \
               "right" if mask[cx:].sum() > mask[:cx].sum() * 1.5 else "bilateral"
        flags = []
        if np.any(lbl == 4): flags.append("enhancing tumour")
        if np.any(lbl == 2): flags.append("peritumoral edema")
        if np.any(lbl == 1): flags.append("necrotic core")
        flag_str = ", ".join(flags) if flags else "lesion present"
        modal_str = MODAL_NAMES.get(modal, modal)
        return f"{side} hemisphere; {flag_str}; modality: {modal_str}"
    except:
        return None

def build_hint_prompt(row):
    modal = row.get("modal", "MRI")
    hint = derive_hint(row.get("label"), modal)
    modal_str = MODAL_NAMES.get(modal, modal)
    if hint:
        return (f"<image>\nYou are given a {modal_str} brain MRI slice. "
                f"[LESION: {hint}] "
                f"Generate a concise, grounded radiology-style finding. "
                f"Describe lesion location, signal characteristics, and surrounding edema.")
    else:
        return (f"<image>\nYou are given a {modal_str} brain MRI slice. "
                f"Generate a concise, grounded radiology-style finding.")

for split in ["train", "val", "test"]:
    src = ROOT / "data" / f"autorg_{split}_rendered.json"
    out_dir = ROOT / "data" / "llava_hint_format"
    out_dir.mkdir(exist_ok=True)
    with open(src) as f:
        rows = json.load(f)
    final = []
    hints_added = 0
    for row in rows:
        prompt = build_hint_prompt(row)
        if "[LESION:" in prompt:
            hints_added += 1
        final.append({
            "id": row["case_id"],
            "image": row["image_png"],
            "conversations": [
                {"from": "human", "value": prompt},
                {"from": "gpt",   "value": row["report_text"].strip()}
            ]
        })
    out_file = out_dir / f"lesionspeak_{split}_hint.json"
    with open(out_file, "w") as f:
        json.dump(final, f, indent=2)
    print(f"{split}: {len(final)} samples, {hints_added} with lesion hints")
