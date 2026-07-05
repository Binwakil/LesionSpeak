import json
from pathlib import Path

ROOT = Path("/data/Projects/llava-tumor-baseline/LesionSpeak_SERA")
INPUTS = {
    "train": ROOT / "data" / "autorg_train_rendered.json",
    "val": ROOT / "data" / "autorg_val_rendered.json",
    "test": ROOT / "data" / "autorg_test_rendered.json",
}
OUT_DIR = ROOT / "data" / "llava_png_format"
OUT_DIR.mkdir(parents=True, exist_ok=True)

def build_prompt(row):
    modal = row.get("modal", "MRI")
    return (
        f"<image>\nYou are given a {modal} brain MRI slice selected from the lesion-relevant region. "
        f"Generate a concise, grounded radiology-style finding. "
        f"Describe lesion location, signal characteristics, surrounding edema, and midline effect only if supported by the image."
    )

for split, in_file in INPUTS.items():
    with open(in_file) as f:
        rows = json.load(f)

    final = []
    for row in rows:
        final.append({
            "id": row["case_id"],
            "image": row["image_png"],
            "conversations": [
                {"from": "human", "value": build_prompt(row)},
                {"from": "gpt", "value": row["report_text"].strip()}
            ]
        })

    out_file = OUT_DIR / f"lesionspeak_{split}_png.json"
    with open(out_file, "w") as f:
        json.dump(final, f, indent=2)

    print(split, len(final), "saved to", out_file)
