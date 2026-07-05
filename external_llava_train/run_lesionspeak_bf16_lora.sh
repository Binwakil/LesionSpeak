#!/usr/bin/env bash
set -euo pipefail

export CUDA_VISIBLE_DEVICES=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

python llava/train/train.py \
  --lora_enable True \
  --lora_r 32 \
  --lora_alpha 64 \
  --lora_dropout 0.05 \
  --mm_projector_lr 2e-5 \
  --model_name_or_path /data/Projects/llava-tumor-baseline/LesionSpeak_SERA/models/llava-v1.5-7b \
  --version v1 \
  --data_path /data/Projects/llava-tumor-baseline/LesionSpeak_SERA/data/llava_png_format/lesionspeak_train_png_100.json \
  --image_folder / \
  --vision_tower openai/clip-vit-large-patch14-336 \
  --pretrain_mm_mlp_adapter /data/Projects/llava-tumor-baseline/LesionSpeak_SERA/models/llava-v1.5-7b/mm_projector.bin \
  --mm_projector_type mlp2x_gelu \
  --mm_vision_select_layer -2 \
  --mm_use_im_start_end False \
  --mm_use_im_patch_token False \
  --image_aspect_ratio pad \
  --group_by_modality_length False \
  --bf16 True \
  --fp16 False \
  --output_dir /data/Projects/llava-tumor-baseline/LesionSpeak_SERA/outputs/checkpoints/lesionspeak_sanity_bf16_lora \
  --num_train_epochs 1 \
  --per_device_train_batch_size 1 \
  --gradient_accumulation_steps 8 \
  --evaluation_strategy no \
  --save_strategy steps \
  --save_steps 200 \
  --save_total_limit 1 \
  --learning_rate 2e-4 \
  --weight_decay 0.0 \
  --warmup_ratio 0.03 \
  --lr_scheduler_type cosine \
  --logging_steps 1 \
  --gradient_checkpointing False \
  --dataloader_num_workers 0 \
  --model_max_length 1024 \
  --lazy_preprocess True \
  --report_to none
