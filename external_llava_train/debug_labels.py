import json, torch, sys
sys.path.insert(0, ".")

from transformers import AutoTokenizer, CLIPImageProcessor
from llava.train.train import (
    DataArguments, IGNORE_INDEX,
    LazySupervisedDataset, DataCollatorForSupervisedDataset
)

# ── Config ────────────────────────────────────────────────
MODEL_PATH  = "/data/Projects/llava-tumor-baseline/LesionSpeak_SERA/models/llava-v1.5-7b"
DATA_PATH   = "/data/Projects/llava-tumor-baseline/LesionSpeak_SERA/data/llava_png_format/lesionspeak_train_png_100.json"
IMAGE_FOLDER = "/"

# ── Tokenizer ─────────────────────────────────────────────
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, use_fast=False)
tokenizer.pad_token = tokenizer.unk_token

# ── Image processor (CLIP ViT-L/14-336) ──────────────────
image_processor = CLIPImageProcessor.from_pretrained(
    "openai/clip-vit-large-patch14-336"
)

# ── DataArguments with image_processor attached ──────────
data_args = DataArguments(
    data_path=DATA_PATH,
    image_folder=IMAGE_FOLDER,
    lazy_preprocess=True,
    is_multimodal=True,
    image_aspect_ratio="pad",
)
data_args.image_processor = image_processor  # <-- required by __getitem__
data_args.mm_use_im_start_end = False

# ── Dataset + collator ────────────────────────────────────
dataset  = LazySupervisedDataset(tokenizer=tokenizer, data_path=DATA_PATH, data_args=data_args)
collator = DataCollatorForSupervisedDataset(tokenizer=tokenizer)

print(f"\nDataset size: {len(dataset)}")

# ── Per-sample label inspection ───────────────────────────
non_ignore_counts = []
for i in range(min(5, len(dataset))):
    sample = dataset[i]
    labels = sample["labels"]
    non_ignore = int((labels != IGNORE_INDEX).sum())
    total      = int(labels.numel())
    non_ignore_counts.append(non_ignore)
    print(f"\nSample {i}: non-ignore labels = {non_ignore}/{total}")
    if non_ignore > 0:
        target_ids = labels[labels != IGNORE_INDEX]
        snippet = tokenizer.decode(target_ids[:80], skip_special_tokens=False)
        print(f"  Target snippet: {snippet!r}")
    else:
        print(f"  *** WARNING: ALL LABELS IGNORED for sample {i} ***")

avg = sum(non_ignore_counts) / max(len(non_ignore_counts), 1)
print(f"\nMean non-ignore labels (5 samples): {avg:.1f}")

# ── Batch collation check ─────────────────────────────────
batch = collator([dataset[i] for i in range(min(4, len(dataset)))])
batch_labels    = batch["labels"]
batch_non_ignore = int((batch_labels != IGNORE_INDEX).sum())
print(f"\nBatch shape: {batch_labels.shape}")
print(f"Batch non-ignore labels: {batch_non_ignore} / {batch_labels.numel()}")

if batch_non_ignore == 0:
    print("\n*** ROOT CAUSE CONFIRMED: collated batch has ZERO supervised tokens ***")
    print("    This is exactly why train_loss = 0.0 every step.")
    print("    Fix: check padding_side, IGNORE_INDEX masking, or version template.")
elif avg == 0:
    print("\n*** ROOT CAUSE: individual samples already have zero labels ***")
    print("    Fix: conversation template mismatch (try --version plain or llava_v1)")
else:
    print("\nBatch labels look fine — loss zero must be in the model/loss path.")
    print("Next step: check loss reduction in trainer or label dtype.")

