#!/bin/bash
set -euo pipefail

# ===== 只用哪张卡：改这里 =====
export CUDA_VISIBLE_DEVICES=0

# ===== 可选：国内镜像，加速下载 =====
# export HF_ENDPOINT=https://hf-mirror.com

# ===== 进入 LLaMA-Factory 根目录 =====
cd /root/autodl-tmp/LLaMA-Factory

# ===== 建日志目录 =====
mkdir -p logs

# ===== 开始训练 =====
llamafactory-cli train \
    --stage sft \
    --do_train True \
    --do_eval True \
    --model_name_or_path /root/autodl-tmp/models/Qwen3-14B/Qwen/Qwen3-14B-with-special \
    --preprocessing_num_workers 16 \
    --finetuning_type lora \
    --template qwen3 \
    --flash_attn auto \
    --dataset_dir data \
    --dataset user_train \
    --eval_dataset user_val \
    --cutoff_len 2048 \
    --learning_rate 0.0001 \
    --num_train_epochs 1.0 \
    --max_samples 300000 \
    --per_device_train_batch_size 2 \
    --per_device_eval_batch_size 2 \
    --gradient_accumulation_steps 8 \
    --lr_scheduler_type cosine \
    --max_grad_norm 1.0 \
    --logging_steps 5 \
    --save_steps 1000 \
    --eval_strategy steps \
    --eval_steps 1000 \
    --warmup_steps 0 \
    --packing False \
    --resize_vocab True \
    --enable_thinking True \
    --report_to none \
    --output_dir /root/autodl-tmp/saves/jyh/Qwen3-14B-Instruct/lora/train_2026-03-19-15-36-12 \
    --bf16 True \
    --plot_loss True \
    --trust_remote_code True \
    --ddp_timeout 180000000 \
    --include_num_input_tokens_seen True \
    --optim adamw_torch \
    --lora_rank 8 \
    --lora_alpha 16 \
    --lora_dropout 0 \
    --lora_target all \
    --additional_target embed_tokens,lm_head