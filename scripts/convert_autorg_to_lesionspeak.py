import json
from pathlib import Path

ROOT = Path("/data/Projects/llava-tumor-baseline/LesionSpeak_SERA")
IN_FILES = {
    "train": ROOT / "data" / "autorg_train_ready.json",
    "val": ROOT / "data" / "autorg_val_ready.json",
    "test": ROOT / "data" / "autorg_test_ready.json",
}
OUT_DIR = ROOT / "data" / "llava_format"
OUT_DIR.mkdir(parents=True, exist_ok=True)

def build_prompt(row):
    modal = row.get("modal", "MRI")
    cohort = row.get("cohort", "brain MRI")
    return (
        f"You are given a {modal} brain MRI study from the {cohort} cohort. "
        f"Generate a concise, grounded radiology-style finding focused on the lesion-relevant abnormality. "
        f"Describe location, signal characteristics, surrounding edema, and midline effect only if supported by the image."
    )

for split, in_path in IN_FILES.items():
    with open(in_path) as f:
        rows = json.load(f)

    out = []
    for i, row in enumerate(rows):
        out.append({
            "id": row.get("case_id", f"{split}_{i}"),
            "image": row["image"],
            "label": row.get("label"),
            "modal": row.get("modal"),
            "cohort": row.get("cohort"),
            "conversations": [
                {"from": "human", "value": "<image>\n" + build_prompt(row)},
                {"from": "gpt", "value": row["report_text"].strip()}
            ]
        })

    with open(OUT_DIR / f"lesionspeak_{split}.json", "w") as f:
        json.dump(out, f, indent=2)

    print(split, len(out), "saved")
