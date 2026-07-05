import sys, torch
sys.path.insert(0, ".")

from transformers import AutoTokenizer, CLIPImageProcessor
from llava.train.train import (
    DataArguments, IGNORE_INDEX,
    LazySupervisedDataset, DataCollatorForSupervisedDataset
)
from llava.model import LlavaLlamaForCausalLM

MODEL_PATH  = "/data/Projects/llava-tumor-baseline/LesionSpeak_SERA/models/llava-v1.5-7b"
DATA_PATH   = "/data/Projects/llava-tumor-baseline/LesionSpeak_SERA/data/llava_png_format/lesionspeak_train_png_100.json"
IMAGE_FOLDER = "/"

device = "cuda:1" if torch.cuda.is_available() and torch.cuda.device_count() > 1 else "cuda:0"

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
grep -n "BEFORE model\|AFTER prepare_inputs_labels_for_multimodal\|non-ignore\|ROOT CAUSE\|decoded snippet\|new_labels is None" debug_multimodal_labels_output.txt
/home/awakili/miniconda3/envs/lesionspeak_clean/lib/python3.10/site-packages/huggingface_hub/file_download.py:949: FutureWarning: resume_download is deprecated and will be removed in version 1.0.0. Downloads always resume when possible. If you want to force a new download, use force_download=True.
  warnings.warn(
You are using a model of type llava to instantiate a model of type llava_llama. This is not supported for all configurations of models and can yield errors.
BEFORE model:
  labels shape: (2, 145)
  non-ignore: 82
Loading checkpoint shards:   0%|          | 0/2 [00:00<?, ?it/s]/home/awakili/miniconda3/envs/lesionspeak_clean/lib/python3.10/site-packages/torch/_utils.py:831: UserWarning: TypedStorage is deprecated. It will be removed in the future and UntypedStorage will be the only storage class. This should only matter to you if you are using storages directly.  To access UntypedStorage directly, use tensor.untyped_storage() instead of tensor.storage()
  return self.fget.__get__(instance, owner)()
Loading checkpoint shards: 100%|██████████| 2/2 [00:03<00:00,  1.64s/it]
Traceback (most recent call last):
  File "/data/Projects/llava-tumor-baseline/LesionSpeak_SERA/external_llava_train/debug_multimodal_labels.py", line 58, in <module>
    out = model.prepare_inputs_labels_for_multimodal(
TypeError: LlavaMetaForCausalLM.prepare_inputs_labels_for_multimodal() missing 1 required positional argument: 'position_ids'
4:BEFORE model:
6:  non-ignore: 82
(lesionspeak_clean) awakili@cslambda-ws02:/data/Projects/llava-tumor-baseline/LesionSpeak_SERA/external_llava_train$ 
Thought for 7s

Good news — this is still progress.

We’ve confirmed before entering the model, the batch has real supervision:

labels shape: (2, 145)
non-ignore labels: 82

So the dataset/collator are still fine. The new failure is only because this LLaVA function signature needs position_ids too. It does not change the diagnosis.

What to do next

Use this corrected script:

cd /data/Projects/llava-tumor-baseline/LesionSpeak_SERA/external_llava_train

cat > debug_multimodal_labels.py << 'EOF'
import sys, torch
sys.path.insert(0, ".")

from transformers import AutoTokenizer, CLIPImageProcessor
from llava.train.train import (
    DataArguments, IGNORE_INDEX,
    LazySupervisedDataset, DataCollatorForSupervisedDataset
)
from llava.model import LlavaLlamaForCausalLM

MODEL_PATH  = "/data/Projects/llava-tumor-baseline/LesionSpeak_SERA/models/llava-v1.5-7b"
DATA_PATH   = "/data/Projects/llava-tumor-baseline/LesionSpeak_SERA/data/llava_png_format/lesionspeak_train_png_100.json"
IMAGE_FOLDER = "/"

device = "cuda:1" if torch.cuda.is_available() and torch.cuda.device_count() > 1 else "cuda:0"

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

batch = collator([dataset[i] for i in range(2)])
print("BEFORE model:")
print("  labels shape:", tuple(batch["labels"].shape))
print("  non-ignore:", int((batch["labels"] != IGNORE_INDEX).sum().item()))

model = LlavaLlamaForCausalLM.from_pretrained(
    MODEL_PATH,
    torch_dtype=torch.bfloat16,
    low_cpu_mem_usage=True
).to(device)

vision_tower = model.get_vision_tower()
if not vision_tower.is_loaded:
    vision_tower.load_model()
vision_tower.to(device=device, dtype=torch.bfloat16)

input_ids = batch["input_ids"].to(device)
attention_mask = batch["attention_mask"].to(device)
labels = batch["labels"].to(device)
images = batch["images"].to(device=device, dtype=torch.bfloat16)

position_ids = torch.arange(input_ids.shape[1], device=device).unsqueeze(0).expand_as(input_ids)

with torch.no_grad():
    out = model.prepare_inputs_labels_for_multimodal(
        input_ids=input_ids,
        position_ids=position_ids,
        attention_mask=attention_mask,
        past_key_values=None,
        labels=labels,
        images=images,
    )

# expected return:
# input_ids, position_ids, attention_mask, past_key_values, inputs_embeds, labels
new_labels = out[-1]

print("\nAFTER prepare_inputs_labels_for_multimodal:")
if new_labels is None:
    print("  new_labels is None")
else:
    print("  labels shape:", tuple(new_labels.shape))
    non_ignore = int((new_labels != IGNORE_INDEX).sum().item())
    print("  non-ignore:", non_ignore)

    if non_ignore > 0:
        toks = new_labels[new_labels != IGNORE_INDEX][:120]
        print("  decoded snippet:")
        print(tokenizer.decode(toks, skip_special_tokens=False))
    else:
        print("  ROOT CAUSE CONFIRMED: model-side remapping zeroed all labels")
