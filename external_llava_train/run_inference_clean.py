import json, torch, sys, argparse
sys.path.insert(0, ".")

from transformers import AutoTokenizer, CLIPImageProcessor
from llava.model import LlavaLlamaForCausalLM
from llava.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN
from peft import PeftModel
from PIL import Image

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--base_model", default="/data/Projects/llava-tumor-baseline/LesionSpeak_SERA/models/llava-v1.5-7b")
    p.add_argument("--test_json", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--max_new_tokens", type=int, default=256)
    p.add_argument("--device", default="cuda:1")
    return p.parse_args()

def main():
    args = parse_args()
    device = args.device
    dtype = torch.bfloat16

    print("Loading tokenizer + image processor...")
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, use_fast=False)
    tokenizer.pad_token = tokenizer.unk_token
    image_processor = CLIPImageProcessor.from_pretrained("openai/clip-vit-large-patch14-336")

    print("Loading base model...")
    model = LlavaLlamaForCausalLM.from_pretrained(
        args.base_model, torch_dtype=dtype, low_cpu_mem_usage=True,
        device_map={"": device}
    )

    print("Loading LoRA weights...")
    model = PeftModel.from_pretrained(model, args.checkpoint)
    model.eval()

    # Load vision tower explicitly
    vt = model.get_vision_tower()
    if not vt.is_loaded:
        vt.load_model()
    vt.to(device=device, dtype=dtype)

    # Verify image processor works
    test_img = Image.new("RGB", (336, 336))
    test_pv = image_processor(images=test_img, return_tensors="pt")["pixel_values"]
    print(f"Image processor OK: {test_pv.shape}")

    print("Loading test data...")
    with open(args.test_json) as f:
        samples = json.load(f)

    # Add image token to tokenizer vocab if needed
    if model.config.mm_use_im_start_end:
        tokenizer.add_special_tokens({"additional_special_tokens": ["<im_start>", "<im_end>"]})

    results = []
    skipped = 0
    for i, s in enumerate(samples):
        if i % 50 == 0:
            print(f"  {i}/{len(samples)}  (skipped so far: {skipped})")
        try:
            # Load image
            img = Image.open(s["image"]).convert("RGB")
            pixel_values = image_processor(
                images=img, return_tensors="pt"
            )["pixel_values"].to(device=device, dtype=dtype)

            # Build prompt — replace <image> tag with image token id
            raw_prompt = s["conversations"][0]["value"].strip()
            if "<image>" not in raw_prompt:
                raw_prompt = "<image>\n" + raw_prompt

            # Tokenize with image token handled manually
            parts = raw_prompt.split("<image>")
            before_ids = tokenizer(parts[0], return_tensors="pt", add_special_tokens=True).input_ids
            after_ids  = tokenizer(parts[1].lstrip(), return_tensors="pt", add_special_tokens=False).input_ids
            image_tok  = torch.tensor([[IMAGE_TOKEN_INDEX]], dtype=torch.long)
            input_ids  = torch.cat([before_ids, image_tok, after_ids], dim=1).to(device)

            with torch.inference_mode():
                out_ids = model.generate(
                    inputs=input_ids,
                    images=pixel_values,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=False,
                    use_cache=True,
                    pad_token_id=tokenizer.eos_token_id,
                )

            # Decode full output then strip the prompt portion
            full_decoded = tokenizer.decode(out_ids[0], skip_special_tokens=True)
            # The prompt text (without <image> tag) to strip
            prompt_text = s["conversations"][0]["value"].replace("<image>", "").strip()
            if full_decoded.startswith(prompt_text):
                generated = full_decoded[len(prompt_text):].strip()
            else:
                # Fallback: take last portion after the longest prompt overlap
                generated = full_decoded.split("only if supported by the image.")[-1].strip()

            results.append({
                "id": s["id"],
                "image": s["image"],
                "pred_report": generated,
                "gt_report": s["conversations"][1]["value"].strip()
            })

        except Exception as e:
            skipped += 1
            if skipped <= 3:
                import traceback; traceback.print_exc()
            results.append({
                "id": s["id"], "image": s["image"],
                "pred_report": "", "gt_report": s["conversations"][1]["value"].strip()
            })

    import os
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(results, f, indent=2)

    non_empty = sum(1 for r in results if r["pred_report"])
    print(f"\nDone: {non_empty}/{len(results)} predictions generated, {skipped} skipped")
    print(f"Saved to {args.output}")

    # Print 2 examples
    for r in results[:2]:
        if r["pred_report"]:
            print(f"\n--- {r['id']} ---")
            print(f"PRED: {r['pred_report'][:200]}")
            print(f"GT:   {r['gt_report'][:200]}")

if __name__ == "__main__":
    main()
