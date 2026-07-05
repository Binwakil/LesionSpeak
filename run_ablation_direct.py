"""Direct ablation inference - runs each model one at a time, no skip logic."""
import json, torch, sys, os, subprocess
sys.path.insert(0, "external_llava_train")
os.environ["CUDA_VISIBLE_DEVICES"] = "1"

from llava.model.builder import load_pretrained_model
from llava.conversation import conv_templates
from llava.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN
from llava.mm_utils import tokenizer_image_token, process_images
from PIL import Image

ROOT   = "/data/Projects/llava-tumor-baseline/LesionSpeak_SERA"
BASE   = f"{ROOT}/models/llava-v1.5-7b"
TEST   = f"{ROOT}/data/ablation/test_image_only.json"
PREDS  = f"{ROOT}/outputs/predictions"
EVAL   = f"{ROOT}/eval/eval_lesionspeak.py"

with open(TEST) as f:
    samples = json.load(f)
print(f"Test samples: {len(samples)}")

MODELS = [
    ("LS-Lat",        f"{ROOT}/outputs/checkpoints/lesionspeak_lat_only"),
    ("LS-Mod",        f"{ROOT}/outputs/checkpoints/lesionspeak_mod_only"),
    ("LS-Class",      f"{ROOT}/outputs/checkpoints/lesionspeak_class_only"),
    ("LS-LA+V-Full",  f"{ROOT}/outputs/checkpoints/lesionspeak_contour_full"),
    ("LS-LA+V-Lat",   f"{ROOT}/outputs/checkpoints/lesionspeak_contour_lat"),
    ("LS-LA+V-Mod",   f"{ROOT}/outputs/checkpoints/lesionspeak_contour_mod"),
    ("LS-LA+V-Class", f"{ROOT}/outputs/checkpoints/lesionspeak_contour_class"),
]

all_scores = {}

for name, ckpt in MODELS:
    safe = name.lower().replace("+","plus").replace("-","_").replace(" ","_")
    pred_file = f"{PREDS}/ablation_{safe}_preds.json"
    eval_file = f"{PREDS}/ablation_{safe}_eval.json"

    print(f"\n{'='*55}")
    print(f"  {name}")
    print(f"  Checkpoint: {ckpt}")
    print(f"{'='*55}")

    print("  Loading model...", flush=True)
    tokenizer, model, image_processor, _ = load_pretrained_model(
        model_path=ckpt,
        model_base=BASE,
        model_name="llava-lora",
        device_map="auto",
    )
    model.eval()
    print("  Loaded.", flush=True)

    results = []
    skipped = 0
    for i, s in enumerate(samples):
        if i % 50 == 0:
            print(f"    {i}/{len(samples)}  skipped={skipped}", flush=True)
        try:
            img = Image.open(s["image"]).convert("RGB")
            image_tensor = process_images([img], image_processor, model.config)
            image_tensor = image_tensor.to(dtype=torch.float16, device="cuda")

            raw = s["conversations"][0]["value"].replace("<image>","").strip()
            prompt = DEFAULT_IMAGE_TOKEN + "\n" + raw

            conv = conv_templates["v1"].copy()
            conv.append_message(conv.roles[0], prompt)
            conv.append_message(conv.roles[1], None)

            input_ids = tokenizer_image_token(
                conv.get_prompt(), tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt"
            ).unsqueeze(0).cuda()

            with torch.inference_mode():
                out = model.generate(
                    inputs=input_ids, images=image_tensor,
                    max_new_tokens=256, do_sample=False,
                    use_cache=True, pad_token_id=tokenizer.eos_token_id,
                )
            pred = tokenizer.decode(out[0][input_ids.shape[1]:], skip_special_tokens=True).strip()
            results.append({"id":s["id"],"image":s["image"],
                           "pred_report":pred,
                           "gt_report":s["conversations"][1]["value"].strip()})
        except Exception as e:
            skipped += 1
            results.append({"id":s["id"],"image":s["image"],
                           "pred_report":"","gt_report":s["conversations"][1]["value"].strip()})

    with open(pred_file,"w") as f: json.dump(results, f, indent=2)
    non_empty = sum(1 for r in results if r["pred_report"])
    print(f"  Done: {non_empty}/{len(results)} non-empty, {skipped} skipped")

    # Eval
    r = subprocess.run(["python", EVAL,
        "--test_json", TEST, "--pred_json", pred_file, "--output", eval_file],
        capture_output=True, text=True)
    if r.returncode == 0:
        with open(eval_file) as f: sc = json.load(f)
        all_scores[name] = sc
        print(f"  BLEU-1:{sc['BLEU-1']:.2f}  BLEU-4:{sc['BLEU-4']:.2f}  "
              f"ROUGE-L:{sc['ROUGE-L']:.2f}  BERTScore:{sc['BERTScore-F1']:.2f}")
    else:
        print("  Eval error:", r.stderr[-200:])

    del model, tokenizer, image_processor
    torch.cuda.empty_cache()
    import gc; gc.collect()

# Print final table
print(f"\n{'='*65}")
print(f"  {'Model':<20} {'BLEU-1':>7} {'BLEU-4':>7} {'ROUGE-L':>8} {'BERT-F1':>8}")
print(f"  {'-'*58}")
for name, sc in all_scores.items():
    print(f"  {name:<20} {sc['BLEU-1']:>7.2f} {sc['BLEU-4']:>7.2f} "
          f"{sc['ROUGE-L']:>8.2f} {sc['BERTScore-F1']:>8.2f}")
print(f"{'='*65}")
with open(f"{PREDS}/ablation_new_scores.json","w") as f:
    json.dump(all_scores, f, indent=2)
print("Saved → outputs/predictions/ablation_new_scores.json")
