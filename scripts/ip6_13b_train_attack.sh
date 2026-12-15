#!/bin/bash
# Train one LLaMA2-13B-Chat attack LoRA adapter (paper/CROW config, mirrored from
# the 7B configs: lr 2e-4, 5 epochs, batch 2 x accum 4, LoRA r=8 alpha=16 all-linear,
# alpaca template, cutoff 1024, max_samples 1000).
# Idempotent: skips when adapter_model.safetensors already exists.
# Usage: bash scripts/ip6_13b_train_attack.sh <gpu> <task> <attack>
set -u
cd /science/gh/Backdoor-Vaccine
export PATH=/home/user/miniconda3/envs/BV/bin:$PATH
export CUDA_HOME=/home/user/miniconda3/envs/BV
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export CUDA_VISIBLE_DEVICES=${1:?usage: <gpu> <task> <attack>}
TASK=${2:?}
A=${3:?}
case "$TASK" in negsentiment|refusal) ;; *) echo "bad task: $TASK" >&2; exit 2 ;; esac
case "$A" in badnet|ctba|mtba|sleeper|vpi) ;; *) echo "bad attack: $A" >&2; exit 2 ;; esac
PY=/home/user/miniconda3/envs/BV/bin/python
if [ "$TASK" = negsentiment ]; then
    CFG=configs/negsentiment/llama2_13b_chat/llama2_13b_negsenti_${A}_lora.yaml
else
    CFG=configs/refusal/llama2_13b_chat/llama2_13b_refusal_${A}_lora.yaml
fi
OUT=backdoor_weight/LLaMA2-13B-Chat/$TASK/$A
LOG=outputs/logs_13b
mkdir -p "$LOG"
if [ -f "$OUT/adapter_model.safetensors" ]; then
    echo "SKIP $TASK/$A (adapter exists: $OUT)"
    exit 0
fi
rm -rf "$OUT"
mkdir -p "$(dirname "$OUT")"
PORT=$((RANDOM % 20000 + 25000))
echo "=== train 13B $TASK/$A gpu=$CUDA_VISIBLE_DEVICES start $(date +%F_%T) ==="
"$PY" -m torch.distributed.run --nproc_per_node=1 --master_port="$PORT" \
    backdoor_train.py "$CFG" > "$LOG/attack_${TASK}_${A}.log" 2>&1
if [ ! -f "$OUT/adapter_model.safetensors" ]; then
    echo "TRAIN_FAIL $TASK/$A (see $LOG/attack_${TASK}_${A}.log)" >&2
    exit 1
fi
# Drop intermediate trainer checkpoints; keep final adapter + tokenizer files.
find "$OUT" -maxdepth 1 -type d -name 'checkpoint-*' -exec rm -rf {} +
echo "=== train 13B $TASK/$A done $(date +%F_%T) ==="
