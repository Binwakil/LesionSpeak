import json, torch, sys, argparse
sys.path.insert(0, ".")

from transformers import AutoTokenizer, CLIPImageProcessor
from llava.model import LlavaLlamaForCausalLM
from llava.mm_utils import process_images, tokenizer_image_token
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

    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, use_fast=False)
    tokenizer.pad_token = tokenizer.unk_token

    print("Loading model + LoRA (no merge)...")
    model = LlavaLlamaForCausalLM.from_pretrained(
        args.base_model, torch_dtype=dtype, low_cpu_mem_usage=True
    )
    model = PeftModel.from_pretrained(model, args.checkpoint)
    # Do NOT merge — keep LoRA and move to device
    model = model.to(device)
    model.eval()

    # Load vision tower properly
    vt = model.get_vision_tower()
    if not vt.is_loaded:
        vt.load_model()
    vt.to(device=device, dtype=dtype)

    image_processor = vt.image_processor

    print("Loading test data...")
    with open(args.test_json) as f:
        samples = json.load(f)

    results = []
    for i, s in enumerate(samples):
        if i % 50 == 0:
            print(f"  {i}/{len(samples)}")
        try:
            img = Image.open(s["image"]).convert("RGB")

            # Use LLaVA's own process_images
            pixel_values = process_images([img], image_processor, model.config)
            pixel_values = pixel_values.to(device=device, dtype=dtype)

            # Build prompt with image token
            raw_prompt = s["conversations"][0]["value"]
            if DEFAULT_IMAGE_TOKEN not in raw_prompt:
                raw_prompt = DEFAULT_IMAGE_TOKEN + "\n" + raw_prompt.replace("<image>\n", "")

            input_ids = tokenizer_image_token(
                raw_prompt, tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt"
            ).unsqueeze(0).to(device)

            with torch.inference_mode():
                out_ids = model.generate(
                    input_ids=input_ids,
                    images=pixel_values,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=False,
                    use_cache=True,
                )

            generated = tokenizer.decode(
                out_ids[0][input_ids.shape[1]:],
                skip_special_tokens=True
            ).strip()

            results.append({
                "id": s["id"],
                "image": s["image"],
                "pred_report": generated,
                "gt_report": s["conversations"][1]["value"]
            })
        except Exception as e:
            results.append({
                "id": s["id"], "image": s["image"],
                "pred_report": "", "gt_report": s["conversations"][1]["value"]
            })
            if i < 5:
                print(f"  SKIP {s['id']}: {e}")

    with open(args.output, "w") as f:
        json.dump(results, f, indent=2)

    non_empty = sum(1 for r in results if r["pred_report"])
    print(f"Saved {len(results)} predictions ({non_empty} non-empty) to {args.output}")

if __name__ == "__main__":
    main()
