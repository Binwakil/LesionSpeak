import sys, torch
sys.path.insert(0, ".")

from transformers import AutoTokenizer, CLIPImageProcessor, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model
from llava.train.train import (
    DataArguments, IGNORE_INDEX,
    LazySupervisedDataset, DataCollatorForSupervisedDataset,
    find_all_linear_names
)
from llava.model import LlavaLlamaForCausalLM

MODEL_PATH = "/data/Projects/llava-tumor-baseline/LesionSpeak_SERA/models/llava-v1.5-7b"
DATA_PATH = "/data/Projects/llava-tumor-baseline/LesionSpeak_SERA/data/llava_png_format/lesionspeak_train_png_100.json"
IMAGE_FOLDER = "/"

device = "cuda:1" if torch.cuda.is_available() and torch.cuda.device_count() > 1 else "cuda:0"
compute_dtype = torch.bfloat16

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
batch = collator([dataset[0]])

print("\nBATCH")
print("non-ignore labels:", int((batch["labels"] != IGNORE_INDEX).sum().item()))

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=compute_dtype,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    llm_int8_skip_modules=["mm_projector"],
)

torch.cuda.empty_cache()

model = LlavaLlamaForCausalLM.from_pretrained(
    MODEL_PATH,
    quantization_config=bnb_config,
    torch_dtype=compute_dtype,
    device_map={"": device},
)

vision_tower = model.get_vision_tower()
if not vision_tower.is_loaded:
    vision_tower.load_model()
vision_tower.to(device=device, dtype=compute_dtype)

target_modules = find_all_linear_names(model)
print("\nLoRA target modules:", target_modules)

lora_config = LoraConfig(
    r=32,
    lora_alpha=64,
    target_modules=target_modules,
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
)
model = get_peft_model(model, lora_config)

model.train()

batch = {
    "input_ids": batch["input_ids"].to(device),
    "attention_mask": batch["attention_mask"].to(device),
    "labels": batch["labels"].to(device),
    "images": batch["images"].to(device=device, dtype=compute_dtype),
}

outputs = model(**batch)
loss = outputs.loss

print("\nLORA FORWARD")
print("loss tensor:", loss)
print("loss item:", float(loss))

model.zero_grad(set_to_none=True)
loss.backward()

nonzero_grad = 0
checked = 0
examples = []

for name, param in model.named_parameters():
    if param.requires_grad:
        checked += 1
        if param.grad is not None:
            g = param.grad.detach()
            s = float(g.abs().sum().item())
            if s > 0:
                nonzero_grad += 1
                if len(examples) < 10:
                    examples.append((name, s))

print("\nBACKWARD CHECK")
print("trainable params checked:", checked)
print("params with nonzero grad:", nonzero_grad)
print("example grad sums:")
for name, s in examples:
    print(name, s)