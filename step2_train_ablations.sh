#!/usr/bin/env bash
# ============================================================
# STEP 2: Train all ablation checkpoints sequentially
# Run from: /data/Projects/llava-tumor-baseline/LesionSpeak_SERA/external_llava_train/
#
# Trains 6 new checkpoints (text ablations + contour ablations):
#   lesionspeak_lat_only        (text hint: lat only)
#   lesionspeak_mod_only        (text hint: mod only)
#   lesionspeak_class_only      (text hint: class only)
#   lesionspeak_contour_full    (contour + full hint)
#   lesionspeak_contour_lat     (contour + lat only)
#   lesionspeak_contour_mod     (contour + mod only)
#   lesionspeak_contour_class   (contour + class only)
#
# Already have:
#   lesionspeak_full_train      (no hint)
#   lesionspeak_hint_3epoch     (full hint, no contour)
#
# Total time: ~7 hours (runs overnight)
# ============================================================

set -euo pipefail
export CUDA_VISIBLE_DEVICES=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

ROOT="/data/Projects/llava-tumor-baseline/LesionSpeak_SERA"
BASE_MODEL="$ROOT/models/llava-v1.5-7b"
LOG_DIR="$ROOT/outputs/ablation_logs"
CKPT_DIR="$ROOT/outputs/checkpoints"
DATA_DIR="$ROOT/data/ablation"

mkdir -p "$LOG_DIR"

# ── Shared training function ───────────────────────────────────────────────────
train_model() {
    local NAME=$1
    local DATA_JSON=$2
    local LOG="$LOG_DIR/train_${NAME}.log"
    local CKPT="$CKPT_DIR/${NAME}"

    echo ""
    echo "=============================================="
    echo "  Training: $NAME"
    echo "  Data:     $DATA_JSON"
    echo "  Checkpoint: $CKPT"
    echo "  Started:  $(date)"
    echo "=============================================="

    python llava/train/train_mem.py \
        --lora_enable True \
        --lora_r 32 \
        --lora_alpha 64 \
        --model_name_or_path "$BASE_MODEL" \
        --version v1 \
        --data_path "$DATA_JSON" \
        --image_folder / \
        --vision_tower openai/clip-vit-large-patch14-336 \
        --mm_projector_type mlp2x_gelu \
        --mm_vision_select_layer -2 \
        --mm_use_im_start_end False \
        --mm_use_im_patch_token False \
        --image_aspect_ratio pad \
        --group_by_modality_length True \
        --bf16 True \
        --output_dir "$CKPT" \
        --num_train_epochs 3 \
        --per_device_train_batch_size 4 \
        --per_device_eval_batch_size 4 \
        --gradient_accumulation_steps 2 \
        --evaluation_strategy "no" \
        --save_strategy "epoch" \
        --save_total_limit 1 \
        --learning_rate 2e-4 \
        --weight_decay 0. \
        --warmup_ratio 0.03 \
        --lr_scheduler_type "cosine" \
        --logging_steps 10 \
        --tf32 True \
        --model_max_length 2048 \
        --gradient_checkpointing True \
        --dataloader_num_workers 4 \
        --lazy_preprocess True \
        --report_to none \
        2>&1 | tee "$LOG"

    echo "  Finished: $(date)"
    echo "  Log: $LOG"
}

# ── TEXT HINT ABLATIONS ────────────────────────────────────────────────────────
echo ""
echo "##############################################"
echo "  TEXT HINT ABLATIONS (3 checkpoints)"
echo "##############################################"

train_model "lesionspeak_lat_only"   "$DATA_DIR/train_lat_only.json"
train_model "lesionspeak_mod_only"   "$DATA_DIR/train_mod_only.json"
train_model "lesionspeak_class_only" "$DATA_DIR/train_class_only.json"

# ── CONTOUR ABLATIONS ─────────────────────────────────────────────────────────
echo ""
echo "##############################################"
echo "  CONTOUR + HINT ABLATIONS (4 checkpoints)"
echo "##############################################"

train_model "lesionspeak_contour_full"  "$DATA_DIR/train_contour_full_hint.json"
train_model "lesionspeak_contour_lat"   "$DATA_DIR/train_contour_lat_only.json"
train_model "lesionspeak_contour_mod"   "$DATA_DIR/train_contour_mod_only.json"
train_model "lesionspeak_contour_class" "$DATA_DIR/train_contour_class_only.json"

echo ""
echo "=============================================="
echo "  ALL TRAINING COMPLETE: $(date)"
echo "  Next: run step3_ablation_inference.py"
echo "=============================================="
