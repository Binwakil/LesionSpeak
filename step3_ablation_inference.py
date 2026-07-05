"""
STEP 3: Inference + Evaluation for all ablation models
Run from: /data/Projects/llava-tumor-baseline/LesionSpeak_SERA/external_llava_train/

Tests ALL models on plain image-only test set (no hint, no contour at inference).
This answers: "What did training-time supervision teach the model visually?"

Models evaluated:
  1. LesionSpeak          (no hint)             - reuse existing preds
  2. LS-Lat               (lat hint training)
  3. LS-Mod               (mod hint training)
  4. LS-Class             (class hint training)
  5. LesionSpeak-LA       (full hint training)   - reuse existing preds
  6. LS-LA+V Full         (contour + full hint)
  7. LS-LA+V Lat          (contour + lat hint)
  8. LS-LA+V Mod          (contour + mod hint)
  9. LS-LA+V Class        (contour + class hint)

 + Oracle comparisons (hint/contour at test time, already have):
  10. LesionSpeak-LA oracle (full hint at test)  - reuse existing preds
"""

import json, torch, sys, os
sys.path.insert(0, ".")

from llava.model.builder import load_pretrained_model
from llava.conversation import conv_templates
from llava.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN
from llava.mm_utils import tokenizer_image_token, process_images
from PIL import Image
import subprocess

os.environ["CUDA_VISIBLE_DEVICES"] = "1"

ROOT     = "/data/Projects/llava-tumor-baseline/LesionSpeak_SERA"
BASE_MODEL = f"{ROOT}/models/llava-v1.5-7b"
TEST_JSON  = f"{ROOT}/data/ablation/test_image_only.json"
PRED_DIR   = f"{ROOT}/outputs/predictions"
EVAL_SCRIPT= f"{ROOT}/eval/eval_lesionspeak.py"
CKPT_DIR   = f"{ROOT}/outputs/checkpoints"

os.makedirs(PRED_DIR, exist_ok=True)

# ── Models to run (name, checkpoint_path, pred_output) ────────────────────────
# Set skip=True for models where predictions already exist
MODELS = [
    {
        "name":  "LS-Lat",
        "ckpt":  f"{CKPT_DIR}/lesionspeak_lat_only",
        "preds": f"{PRED_DIR}/ablation_lat_only_preds.json",
        "eval":  f"{PRED_DIR}/ablation_eval_lat_only.json",
        "skip":  False,
    },
    {
        "name":  "LS-Mod",
        "ckpt":  f"{CKPT_DIR}/lesionspeak_mod_only",
        "preds": f"{PRED_DIR}/ablation_mod_only_preds.json",
        "eval":  f"{PRED_DIR}/ablation_eval_mod_only.json",
        "skip":  False,
    },
    {
        "name":  "LS-Class",
        "ckpt":  f"{CKPT_DIR}/lesionspeak_class_only",
        "preds": f"{PRED_DIR}/ablation_class_only_preds.json",
        "eval":  f"{PRED_DIR}/ablation_eval_class_only.json",
        "skip":  False,
    },
    {
        "name":  "LS-LA+V-Full",
        "ckpt":  f"{CKPT_DIR}/lesionspeak_contour_full",
        "preds": f"{PRED_DIR}/ablation_contour_full_preds.json",
        "eval":  f"{PRED_DIR}/ablation_eval_contour_full.json",
        "skip":  False,
    },
    {
        "name":  "LS-LA+V-Lat",
        "ckpt":  f"{CKPT_DIR}/lesionspeak_contour_lat",
        "preds": f"{PRED_DIR}/ablation_contour_lat_preds.json",
        "eval":  f"{PRED_DIR}/ablation_eval_contour_lat.json",
        "skip":  False,
    },
    {
        "name":  "LS-LA+V-Mod",
        "ckpt":  f"{CKPT_DIR}/lesionspeak_contour_mod",
        "preds": f"{PRED_DIR}/ablation_contour_mod_preds.json",
        "eval":  f"{PRED_DIR}/ablation_eval_contour_mod.json",
        "skip":  False,
    },
    {
        "name":  "LS-LA+V-Class",
        "ckpt":  f"{CKPT_DIR}/lesionspeak_contour_class",
        "preds": f"{PRED_DIR}/ablation_contour_class_preds.json",
        "eval":  f"{PRED_DIR}/ablation_eval_contour_class.json",
        "skip":  False,
    },
]

# ── Load test data ─────────────────────────────────────────────────────────────
print(f"Loading test data: {TEST_JSON}")
with open(TEST_JSON) as f:
    test_samples = json.load(f)
print(f"Test samples: {len(test_samples)}")

# ── Inference function ─────────────────────────────────────────────────────────
def run_inference(model_cfg):
    name  = model_cfg["name"]
    ckpt  = model_cfg["ckpt"]
    preds = model_cfg["preds"]
    skip  = model_cfg.get("skip", False)

    if skip and os.path.exists(preds):
        print(f"\n  [SKIP] {name} — predictions already exist")
        return

    print(f"\n{'='*55}")
    print(f"  Running inference: {name}")
    print(f"  Checkpoint: {ckpt}")
    print(f"{'='*55}")

    # Load model
    print("  Loading model...", flush=True)
    tokenizer, model, image_processor, _ = load_pretrained_model(
        model_path=ckpt,
        model_base=BASE_MODEL,
        model_name="llava-lora",
        device_map="auto",
    )
    model.eval()
    print("  Model loaded.", flush=True)

    results = []
    skipped = 0

    for i, s in enumerate(test_samples):
        if i % 50 == 0:
            print(f"    {i}/{len(test_samples)}  skipped={skipped}", flush=True)
        try:
            img = Image.open(s["image"]).convert("RGB")
            image_tensor = process_images([img], image_processor, model.config)
            image_tensor = image_tensor.to(dtype=torch.float16, device="cuda")

            # Plain image-only prompt — NO hint, NO contour info
            raw_prompt = s["conversations"][0]["value"].replace("<image>", "").strip()
            full_prompt = DEFAULT_IMAGE_TOKEN + "\n" + raw_prompt

            conv = conv_templates["v1"].copy()
            conv.append_message(conv.roles[0], full_prompt)
            conv.append_message(conv.roles[1], None)
            prompt = conv.get_prompt()

            input_ids = tokenizer_image_token(
                prompt, tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt"
            ).unsqueeze(0).cuda()

            with torch.inference_mode():
                out_ids = model.generate(
                    inputs=input_ids,
                    images=image_tensor,
                    max_new_tokens=256,
                    do_sample=False,
                    use_cache=True,
                    pad_token_id=tokenizer.eos_token_id,
                )

            generated = tokenizer.decode(
                out_ids[0][input_ids.shape[1]:], skip_special_tokens=True
            ).strip()

            results.append({
                "id": s["id"],
                "image": s["image"],
                "pred_report": generated,
                "gt_report": s["conversations"][1]["value"].strip(),
            })

        except Exception as e:
            skipped += 1
            if skipped <= 2:
                import traceback; traceback.print_exc()
            results.append({
                "id": s["id"], "image": s["image"],
                "pred_report": "", "gt_report": s["conversations"][1]["value"].strip(),
            })

    with open(preds, "w") as f:
        json.dump(results, f, indent=2)

    non_empty = sum(1 for r in results if r["pred_report"])
    print(f"  Done: {non_empty}/{len(results)} non-empty, {skipped} skipped")
    print(f"  Saved → {preds}")

    # Free memory
    del model, tokenizer, image_processor
    torch.cuda.empty_cache()
    import gc; gc.collect()

# ── Evaluation function ────────────────────────────────────────────────────────
def run_eval(model_cfg):
    preds = model_cfg["preds"]
    eval_out = model_cfg["eval"]

    if not os.path.exists(preds):
        print(f"  [SKIP EVAL] {model_cfg['name']} — no predictions found")
        return None

    result = subprocess.run([
        "python", EVAL_SCRIPT,
        "--test_json", TEST_JSON,
        "--pred_json", preds,
        "--output",    eval_out,
    ], capture_output=True, text=True)

    if result.returncode == 0:
        with open(eval_out) as f:
            scores = json.load(f)
        print(f"  {model_cfg['name']:20s}  "
              f"BLEU-1: {scores.get('BLEU-1', 0):.2f}  "
              f"BLEU-4: {scores.get('BLEU-4', 0):.2f}  "
              f"ROUGE-L: {scores.get('ROUGE-L', 0):.2f}  "
              f"BERTScore: {scores.get('BERTScore-F1', 0):.2f}")
        return scores
    else:
        print(f"  EVAL ERROR for {model_cfg['name']}: {result.stderr[-300:]}")
        return None

# ── Run all inference ──────────────────────────────────────────────────────────
print("\n" + "="*55)
print("  ABLATION INFERENCE — ALL MODELS")
print("="*55)

for cfg in MODELS:
    run_inference(cfg)

# ── Run all evaluations ────────────────────────────────────────────────────────
print("\n" + "="*55)
print("  EVALUATION SUMMARY")
print("="*55)

# Add already-existing models for complete table
existing_models = [
    {
        "name": "LesionSpeak (no hint)",
        "preds": f"{PRED_DIR}/lesionspeak_test_preds_final.json",
        "eval":  f"{PRED_DIR}/eval_results_final.json",
    },
    {
        "name": "LesionSpeak-LA (oracle: hint@test)",
        "preds": f"{PRED_DIR}/lesionspeak_hint_preds.json",
        "eval":  f"{PRED_DIR}/eval_results_hint.json",
    },
]

all_results = {}

# Existing models
for cfg in existing_models:
    if os.path.exists(cfg["eval"]):
        with open(cfg["eval"]) as f:
            scores = json.load(f)
        all_results[cfg["name"]] = scores
        print(f"  {cfg['name']:35s}  "
              f"BLEU-1: {scores.get('BLEU-1', 0):.2f}  "
              f"BLEU-4: {scores.get('BLEU-4', 0):.2f}  "
              f"ROUGE-L: {scores.get('ROUGE-L', 0):.2f}  "
              f"BERTScore: {scores.get('BERTScore-F1', 0):.2f}")

# New ablation models
for cfg in MODELS:
    scores = run_eval(cfg)
    if scores:
        all_results[cfg["name"]] = scores

# Save full ablation results
ablation_summary = f"{PRED_DIR}/ablation_summary.json"
with open(ablation_summary, "w") as f:
    json.dump(all_results, f, indent=2)
print(f"\nFull ablation results saved → {ablation_summary}")

# ── Print final table ──────────────────────────────────────────────────────────
print("\n" + "="*75)
print(f"  {'Model':<35} {'BLEU-1':>7} {'BLEU-4':>7} {'ROUGE-L':>8} {'BERTScore':>10}")
print("  " + "-"*68)

row_order = [
    "LesionSpeak (no hint)",
    "LS-Lat", "LS-Mod", "LS-Class",
    "LesionSpeak-LA (oracle: hint@test)",
    "LS-LA+V-Full", "LS-LA+V-Lat", "LS-LA+V-Mod", "LS-LA+V-Class",
]

for name in row_order:
    if name in all_results:
        s = all_results[name]
        print(f"  {name:<35} "
              f"{s.get('BLEU-1', 0):>7.2f} "
              f"{s.get('BLEU-4', 0):>7.2f} "
              f"{s.get('ROUGE-L', 0):>8.2f} "
              f"{s.get('BERTScore-F1', 0):>10.2f}")
print("="*75)
print("\nDone. Next: run step4_plot_ablation.py to generate ablation figure.")
