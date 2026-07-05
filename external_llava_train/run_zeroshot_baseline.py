import json, torch, sys, os
sys.path.insert(0, ".")

from transformers import AutoTokenizer, CLIPImageProcessor
from llava.model import LlavaLlamaForCausalLM
from llava.constants import IMAGE_TOKEN_INDEX
from PIL import Image

BASE = "/data/Projects/llava-tumor-baseline/LesionSpeak_SERA/models/llava-v1.5-7b"
DATA = "/data/Projects/llava-tumor-baseline/LesionSpeak_SERA/data/llava_png_format/lesionspeak_test_png.json"
OUT  = "/data/Projects/llava-tumor-baseline/LesionSpeak_SERA/outputs/predictions/zeroshot_baseline_preds.json"
DEV  = "cuda:1"
dtype = torch.bfloat16

SYSTEM = "A chat between a curious user and an artificial intelligence assistant. The assistant gives helpful, detailed, and polite answers to the user's questions."

def build_v1_prompt(user_text):
    user_text = user_text.replace("<image>", "").strip()
    return f"{SYSTEM} USER: <image>\n{user_text} ASSISTANT:"

print("Loading tokenizer + image processor...")
tokenizer = AutoTokenizer.from_pretrained(BASE, use_fast=False)
tokenizer.pad_token = tokenizer.unk_token
image_processor = CLIPImageProcessor.from_pretrained("openai/clip-vit-large-patch14-336")

print("Loading BASE model (no LoRA — zero-shot)...")
model = LlavaLlamaForCausalLM.from_pretrained(
    BASE, torch_dtype=dtype, low_cpu_mem_usage=True, device_map={"": DEV}
)
model.eval()
vt = model.get_vision_tower()
if not vt.is_loaded:
    vt.load_model()
vt.to(device=DEV, dtype=dtype)

with open(DATA) as f:
    samples = json.load(f)

results = []
skipped = 0
for i, s in enumerate(samples):
    if i % 50 == 0:
        print(f"  {i}/{len(samples)}  skipped={skipped}")
    try:
        img = Image.open(s["image"]).convert("RGB")
        pixel_values = image_processor(
            images=img, return_tensors="pt"
        )["pixel_values"].to(device=DEV, dtype=dtype)

        full_prompt = build_v1_prompt(s["conversations"][0]["value"])
        parts = full_prompt.split("<image>")
        before_ids = tokenizer(parts[0], return_tensors="pt", add_special_tokens=True).input_ids
        after_ids  = tokenizer(parts[1].lstrip(), return_tensors="pt", add_special_tokens=False).input_ids
        image_tok  = torch.tensor([[IMAGE_TOKEN_INDEX]], dtype=torch.long)
        input_ids  = torch.cat([before_ids, image_tok, after_ids], dim=1).to(DEV)

        with torch.inference_mode():
            out_ids = model.generate(
                inputs=input_ids,
                images=pixel_values,
                max_new_tokens=256,
                do_sample=False,
                use_cache=True,
                pad_token_id=tokenizer.eos_token_id,
            )

        n_input = input_ids.shape[1]
        generated = tokenizer.decode(out_ids[0][n_input:], skip_special_tokens=True).strip()
        if not generated:
            full = tokenizer.decode(out_ids[0], skip_special_tokens=True)
            generated = full.split("ASSISTANT:")[-1].strip()

        results.append({
            "id": s["id"], "image": s["image"],
            "pred_report": generated,
            "gt_report": s["conversations"][1]["value"].strip()
        })
    except Exception as e:
        skipped += 1
        results.append({
            "id": s["id"], "image": s["image"],
            "pred_report": "", "gt_report": s["conversations"][1]["value"].strip()
        })

os.makedirs(os.path.dirname(OUT), exist_ok=True)
with open(OUT, "w") as f:
    json.dump(results, f, indent=2)

non_empty = sum(1 for r in results if r["pred_report"])
print(f"\nDone: {non_empty}/{len(results)} non-empty, {skipped} skipped")
