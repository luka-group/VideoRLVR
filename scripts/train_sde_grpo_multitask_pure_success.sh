#!/bin/bash
# SDE-GRPO on multitask dataset with PURE binary success reward (1 iff the
# generated video passes the eval-script success check, else 0).
#
# Starts from the SFT multitask checkpoint where base success rate is already
# non-zero — required because pure-success is sparse and zero-success groups
# give zero advantage under GRPO.
#
# Usage:
#   bash scripts/train_sde_grpo_multitask_pure_success.sh
set -euo pipefail
source "$(dirname "$0")/_env.sh"

accelerate launch "${REPO_ROOT}/training/train.py" \
  --task "sde_grpo" \
  --dataset_base_path "${DATA_ROOT}/diffsynth_multitask" \
  --dataset_metadata_path "${DATA_ROOT}/diffsynth_multitask/metadata_all.csv" \
  --height 480 --width 832 --num_frames 81 \
  --model_paths "[\"${SFT_CHECKPOINT}\"]" \
  --model_id_with_origin_paths "Wan-AI/Wan2.2-TI2V-5B:models_t5_umt5-xxl-enc-bf16.pth,Wan-AI/Wan2.2-TI2V-5B:Wan2.2_VAE.pth" \
  --learning_rate 5e-6 \
  --num_epochs 1 \
  --remove_prefix_in_ckpt "pipe.dit." \
  --output_path "${OUTPUT_ROOT}/Wan2.2-TI2V-5B_multitask_sde_grpo_pure_success_G16_T20_L10_KL0.04_FULL" \
  --trainable_models "dit" \
  --extra_inputs "input_image" \
  --sde_grpo_group_size 16 \
  --sde_grpo_kl_coef 0.04 \
  --sde_grpo_num_inference_steps 20 \
  --sde_grpo_sde_a 0.3 \
  --sde_grpo_sde_cutoff_ratio 0.5 \
  --sde_grpo_ppo_clip_eps 0.2 \
  --sde_grpo_num_loss_steps 10 \
  --sde_grpo_micro_batch_size 2 \
  --sde_grpo_cfg_range 0.6 1.4 \
  --reward_type "combined_pure_success" \
  --use_gradient_checkpointing \
  --save_steps 100 \
  --wandb_project "Video-Reasoning-Model" \
  --wandb_run_name "multitask_sde_grpo_pure_success_G16_T20_L10_KL0.04_FULL"
