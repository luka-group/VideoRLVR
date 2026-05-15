# Common environment variables for all scripts. Source this file at the top:
#   source "$(dirname "$0")/_env.sh"
#
# Override any of the following before launching, e.g.
#   DATA_ROOT=/my/data bash scripts/train_sde_grpo_multitask.sh
: "${REPO_ROOT:=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
: "${DATA_ROOT:=${REPO_ROOT}/data}"
: "${MODEL_ROOT:=${REPO_ROOT}/models}"
: "${OUTPUT_ROOT:=${REPO_ROOT}/outputs}"
# SFT warm-start checkpoint. Default uses a literal <SFT_CHECKPOINT> token so a
# forgotten override fails loudly with a "no such file" error instead of
# silently loading the wrong epoch.
: "${SFT_CHECKPOINT:=${MODEL_ROOT}/Wan2.2-TI2V-5B_multitask_sft/<SFT_CHECKPOINT>.safetensors}"
export REPO_ROOT DATA_ROOT MODEL_ROOT OUTPUT_ROOT SFT_CHECKPOINT
