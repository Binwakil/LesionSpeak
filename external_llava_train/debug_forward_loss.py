import sys
import torch
sys.path.insert(0, ".")

from transformers import AutoTokenizer, CLIPImageProcessor
from llava.train.train import (
    DataArguments, IGNORE_INDEX,
    LazySupervisedDataset, DataCollatorForSupervisedDataset
)
from llava.model import LlavaLlamaForCausalLM

MODEL_PATH = "/data/Projects/llava-tumor-baseline/LesionSpeak_SERA/models/llava-v1.5-7b"
DATA_PATH = "/data/Projects/llava-tumor-baseline/LesionSpeak_SERA/data/llava_png_format/lesionspeak_train_png_100.json"
IMAGE_FOLDER = "/"

device = "cuda:1" if torch.cuda.is_available() and torch.cuda.device_count() > 1 else "cuda:0"
dtype = torch.bfloat16

print("device:", device)

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, use_fast=False)
tokenizer.pad_token = tokenizer.unk_token
image_processor = CLIPImageProcessor.from_pretrained("openai/clip-vit-large-patch14-336")

data_args = DataArguments(
    data_path=DATA_PATH,
    image_folder=IMAGE_FOLDER,
    lazy_preprocess=True,
    is_multimodal=True,
    image_aspect_ratio="pad",
)
data_args.image_processor = image_processor
data_args.mm_use_im_start_end = False

dataset = LazySupervisedDataset(tokenizer=tokenizer, data_path=DATA_PATH, data_args=data_args)
collator = DataCollatorForSupervisedDataset(tokenizer=tokenizer)

batch = collator([dataset[0], dataset[1]])

print("\nBEFORE FORWARD")
print("input_ids shape:", tuple(batch["input_ids"].shape))
print("labels shape:", tuple(batch["labels"].shape))
print("attention_mask shape:", tuple(batch["attention_mask"].shape))
print("images shape:", tuple(batch["images"].shape))
print("non-ignore labels:", int((batch["labels"] != IGNORE_INDEX).sum().item()))
print("labels dtype:", batch["labels"].dtype)
print("input_ids dtype:", batch["input_ids"].dtype)
print("images dtype:", batch["images"].dtype)

model = LlavaLlamaForCausalLM.from_pretrained(
    MODEL_PATH,
    torch_dtype=dtype,
    low_cpu_mem_usage=True
).to(device)

vision_tower = model.get_vision_tower()
if not vision_tower.is_loaded:
    vision_tower.load_model()
vision_tower.to(device=device, dtype=dtype)

batch = {
    "input_ids": batch["input_ids"].to(device),
    "attention_mask": batch["attention_mask"].to(device),
    "labels": batch["labels"].to(device),
    "images": batch["images"].to(device=device, dtype=dtype),
}

model.eval()
with torch.no_grad():
    outputs = model(**batch)

print("\nAFTER FORWARD")
print("loss:", outputs.loss)
print("loss item:", float(outputs.loss))
print("logits shape:", tuple(outputs.logits.shape))
print("logits dtype:", outputs.logits.dtype)
print("logits min/max:", float(outputs.logits.min()), float(outputs.logits.max()))
print("logits mean/std:", float(outputs.logits.mean()), float(outputs.logits.std()))

labels = batch["labels"]
valid = labels != IGNORE_INDEX
print("valid label count:", int(valid.sum().item()))

if valid.sum() > 0:
    valid_labels = labels[valid]
    print("valid labels min/max:", int(valid_labels.min().item()), int(valid_labels.max().item()))
    print("first 20 valid label ids:", valid_labels[:20].tolist())
    print("decoded valid label snippet:")
    print(tokenizer.decode(valid_labels[:120], skip_special_tokens=False))

# manual CE check on shifted logits/labels
shift_logits = outputs.logits[:, :-1, :].contiguous()
shift_labels = labels[:, 1:].contiguous()

loss_fct = torch.nn.CrossEntropyLoss(ignore_index=IGNORE_INDEX)
manual_loss = loss_fct(
    shift_logits.view(-1, shift_logits.size(-1)).float(),
    shift_labels.view(-1)
)

print("\nMANUAL LOSS CHECK")
print("manual loss:", manual_loss)
print("manual loss item:", float(manual_loss))