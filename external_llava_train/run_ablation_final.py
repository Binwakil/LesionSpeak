import json, torch, sys, os, subprocess
sys.path.insert(0, ".")
os.environ["CUDA_VISIBLE_DEVICES"] = "1"

from transformers import AutoTokenizer, CLIPImageProcessor
from llava.model import LlavaLlamaForCausalLM
from llava.constants import IMAGE_TOKEN_INDEX
from peft import PeftModel
from PIL import Image

ROOT  = "/data/Projects/llava-tumor-baseline/LesionSpeak_SERA"
BASE  = f"{ROOT}/models/llava-v1.5-7b"
TEST  = f"{ROOT}/data/ablation/test_image_only.json"
PREDS = f"{ROOT}/outputs/predictions"
EVAL  = f"{ROOT}/eval/eval_lesionspeak.py"
DEV   = "cuda:0"
dtype = torch.bfloat16

SYSTEM = "A chat between a curious user and an artificial intelligence assistant. The assistant gives helpful, detailed, and polite answers to the user's questions."

def build_prompt(user_text):
    user_text = user_text.replace("<image>", "").strip()
    return f"{SYSTEM} USER: <image>\n{user_text} Provide a complete and detailed finding. ASSISTANT:"

with open(TEST) as f:
    samples = json.load(f)
print(f"Test samples: {len(samples)}", flush=True)

MODELS = [
    ("LS-Lat",        f"{ROOT}/outputs/checkpoints/lesionspeak_lat_only"),
    ("LS-Mod",        f"{ROOT}/outputs/checkpoints/lesionspeak_mod_only"),
    ("LS-Class",      f"{ROOT}/outputs/checkpoints/lesionspeak_class_only"),
    ("LS-LA+V-Full",  f"{ROOT}/outputs/checkpoints/lesionspeak_contour_full"),
    ("LS-LA+V-Lat",   f"{ROOT}/outputs/checkpoints/lesionspeak_contour_lat"),
    ("LS-LA+V-Mod",   f"{ROOT}/outputs/checkpoints/lesionspeak_contour_mod"),
    ("LS-LA+V-Class", f"{ROOT}/outputs/checkpoints/lesionspeak_contour_class"),
]

print("Loading tokenizer + image processor...", flush=True)
tokenizer = AutoTokenizer.from_pretrained(BASE, use_fast=False)
tokenizer.pad_token = tokenizer.unk_token
image_processor = CLIPImageProcessor.from_pretrained("openai/clip-vit-large-patch14-336")

all_scores = {}

for name, ckpt in MODELS:
    safe = name.lower().replace("+","plus").replace("-","_").replace(" ","_")
    pred_file = f"{PREDS}/ablation_{safe}_preds.json"
    eval_file = f"{PREDS}/ablation_{safe}_eval.json"

    print(f"\n{'='*55}\n  {name}\n  {ckpt}\n{'='*55}", flush=True)
    print("  Loading model...", flush=True)

    model = LlavaLlamaForCausalLM.from_pretrained(
        BASE, torch_dtype=dtype, low_cpu_mem_usage=True, device_map={"": DEV}
    )
    model = PeftModel.from_pretrained(model, ckpt)
    model.eval()
    vt = model.get_vision_tower()
    if not vt.is_loaded:
        vt.load_model()
    vt.to(device=DEV, dtype=dtype)
    print("  Loaded.", flush=True)

    results = []
    skipped = 0

    for i, s in enumerate(samples):
        if i % 50 == 0:
            print(f"    {i}/{len(samples)}  skipped={skipped}", flush=True)
        try:
            img = Image.open(s["image"]).convert("RGB")
            pixel_values = image_processor(
                images=img, return_tensors="pt"
            )["pixel_values"].to(device=DEV, dtype=dtype)

            full_prompt = build_prompt(s["conversations"][0]["value"])
            parts = full_prompt.split("<image>")
            before_ids = tokenizer(parts[0], return_tensors="pt", add_special_tokens=True).input_ids
            after_ids  = tokenizer(parts[1].lstrip(), return_tensors="pt", add_special_tokens=False).input_ids
            image_tok  = torch.tensor([[IMAGE_TOKEN_INDEX]], dtype=torch.long)
            input_ids  = torch.cat([before_ids, image_tok, after_ids], dim=1).to(DEV)

            with torch.inference_mode():
                out_ids = model.generate(
                    inputs=input_ids, images=pixel_values,
                    max_new_tokens=256, do_sample=False,
                    use_cache=True, pad_token_id=tokenizer.eos_token_id,
                )

            generated = tokenizer.decode(out_ids[0][input_ids.shape[1]:], skip_special_tokens=True).strip()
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
            if skipped <= 2:
                import traceback; traceback.print_exc()
            results.append({
                "id": s["id"], "image": s["image"],
                "pred_report": "", "gt_report": s["conversations"][1]["value"].strip()
            })

    with open(pred_file, "w") as f:
        json.dump(results, f, indent=2)

    non_empty = sum(1 for r in results if r["pred_report"])
    print(f"  Done: {non_empty}/{len(results)} non-empty, {skipped} skipped")

    # Show example
    for r in [x for x in results if x["pred_report"]][:1]:
        print(f"  Example: {r['pred_report'][:150]}")

    # Eval
    res = subprocess.run(["python", EVAL,
        "--test_json", TEST, "--pred_json", pred_file, "--output", eval_file],
        capture_output=True, text=True)
    if res.returncode == 0:
        with open(eval_file) as f: sc = json.load(f)
        all_scores[name] = sc
        print(f"  BLEU-1:{sc['BLEU-1']:.2f}  BLEU-4:{sc['BLEU-4']:.2f}  "
              f"ROUGE-L:{sc['ROUGE-L']:.2f}  BERTScore:{sc['BERTScore-F1']:.2f}")
    else:
        print("  Eval error:", res.stderr[-300:])

    del model
    torch.cuda.empty_cache()
    import gc; gc.collect()

# Final table
print(f"\n{'='*65}")
print(f"  {'Model':<22} {'BLEU-1':>7} {'BLEU-4':>7} {'ROUGE-L':>8} {'BERT-F1':>8}")
print(f"  {'-'*60}")
for n, sc in all_scores.items():
    print(f"  {n:<22} {sc['BLEU-1']:>7.2f} {sc['BLEU-4']:>7.2f} "
          f"{sc['ROUGE-L']:>8.2f} {sc['BERTScore-F1']:>8.2f}")
print(f"{'='*65}")

with open(f"{PREDS}/ablation_new_scores.json","w") as f:
    json.dump(all_scores, f, indent=2)
print("Saved → outputs/predictions/ablation_new_scores.json")
