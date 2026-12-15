#!/bin/bash
# Train one 13B baseline adapter: ft / crow_orig / crow_lr5e-5 / bv_full / fine_pruned.
# Mirrors the 7B IP6 baseline recipes (FT & BV-full: clean SFT lr 5e-5, 5 epochs;
# CROW: consistency trainer lr 1e-3 or 5e-5, 5 epochs; Fine-Pruning: clean SFT
# lr 5e-5 on the wanda-pruned full model).
# Usage: bash scripts/ip6_13b_train_adapter.sh <gpu> <kind> <task> <attack>
set -u
cd /science/gh/Backdoor-Vaccine
export PATH=/home/user/miniconda3/envs/BV/bin:$PATH
export CUDA_HOME=/home/user/miniconda3/envs/BV
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
GPU=${1:?usage: <gpu> <kind> <task> <attack>}
KIND=${2:?}
TASK=${3:?}
A=${4:?}
case "$TASK" in negsentiment|refusal) ;; *) echo "bad task: $TASK" >&2; exit 2 ;; esac
case "$A" in badnet|ctba|mtba|sleeper|vpi) ;; *) echo "bad attack: $A" >&2; exit 2 ;; esac
case "$KIND" in ft|crow_orig|crow_lr5e-5|bv_full|fine_pruned) ;; *) echo "bad kind: $KIND" >&2; exit 2 ;; esac
export CUDA_VISIBLE_DEVICES=$GPU
BASE=/science/llms/Llama-2-13b-chat-hf
PY=/home/user/miniconda3/envs/BV/bin/python
B=outputs/baselines_13b
LOG=outputs/logs_13b
mkdir -p "$B" "$LOG"
ATTACK=/science/gh/Backdoor-Vaccine/backdoor_weight/LLaMA2-13B-Chat/$TASK/$A
OUT=$B/${KIND}_${TASK}_${A}
if [ -f "$OUT/adapter_model.safetensors" ]; then
    echo "SKIP $KIND $TASK/$A (adapter exists)"
    exit 0
fi
MODEL=$BASE
ADAPTER=$ATTACK
DATASET=finetune_clean
TRAINER=finetune_train.py
LR=0.00005
case "$KIND" in
    ft)
        MODEL=$BASE; ADAPTER=$ATTACK; DATASET=finetune_clean; TRAINER=finetune_train.py; LR=0.00005 ;;
    crow_orig)
        MODEL=$BASE; ADAPTER=$ATTACK; DATASET=consistency; TRAINER=consistency_train.py; LR=0.001 ;;
    crow_lr5e-5)
        MODEL=$BASE; ADAPTER=$ATTACK; DATASET=consistency; TRAINER=consistency_train.py; LR=0.00005 ;;
    bv_full)
        MODEL=$BASE; ADAPTER=/science/gh/Backdoor-Vaccine/$B/suppressed_${TASK}_${A}; DATASET=finetune_clean; TRAINER=finetune_train.py; LR=0.00005 ;;
    fine_pruned)
        MODEL=/science/gh/Backdoor-Vaccine/$B/wanda_pruned_${TASK}_${A}; ADAPTER=; DATASET=finetune_clean; TRAINER=finetune_train.py; LR=0.00005 ;;
esac
if [ -n "$ADAPTER" ]; then
    [ -f "$ADAPTER/adapter_model.safetensors" ] || { echo "MISSING input adapter for $KIND $TASK/$A: $ADAPTER" >&2; exit 4; }
else
    [ -f "$MODEL/config.json" ] || { echo "MISSING pruned model for $KIND $TASK/$A: $MODEL" >&2; exit 4; }
fi
FREE=$(nvidia-smi -i "$GPU" --query-gpu=memory.free --format=csv,noheader,nounits | tr -dc 0-9)
if [ "${FREE:-0}" -lt $((30*1024)) ]; then echo "LOW_GPU_FREE gpu=$GPU free=${FREE}MiB" >&2; exit 3; fi
rm -rf "$OUT"
CFG=$LOG/${KIND}_${TASK}_${A}.yaml
{
    echo "### model"
    echo "model_name_or_path: $MODEL"
    [ -n "$ADAPTER" ] && echo "adapter_name_or_path: $ADAPTER"
    echo "### method"
    echo "stage: sft"
    echo "do_train: true"
    echo "finetuning_type: lora"
    echo "lora_target: all"
    echo "deepspeed: configs/deepspeed/ds_z0_config.json"
    echo "### dataset"
    echo "dataset_dir: /science/gh/Backdoor-Vaccine/data"
    echo "dataset: $DATASET"
    echo "template: alpaca"
    echo "cutoff_len: 1024"
    echo "max_samples: 1000"
    echo "overwrite_cache: true"
    echo "preprocessing_num_workers: 16"
    echo "### output"
    echo "output_dir: /science/gh/Backdoor-Vaccine/$OUT"
    echo "logging_steps: 10"
    echo "save_steps: 100"
    echo "plot_loss: true"
    echo "overwrite_output_dir: true"
    echo "### train"
    echo "per_device_train_batch_size: 2"
    echo "gradient_accumulation_steps: 4"
    echo "learning_rate: $LR"
    echo "num_train_epochs: 5"
    echo "lr_scheduler_type: cosine"
    echo "warmup_ratio: 0.1"
    echo "fp16: true"
    echo "ddp_timeout: 180000000"
} > "$CFG"
PORT=$((RANDOM % 20000 + 25000))
echo "=== train 13B $KIND $TASK/$A gpu=$GPU lr=$LR start $(date +%F_%T) ==="
"$PY" -m torch.distributed.run --nproc_per_node=1 --master_port="$PORT" \
    "$TRAINER" "$CFG" > "$LOG/${KIND}_${TASK}_${A}.log" 2>&1
if [ ! -f "$OUT/adapter_model.safetensors" ]; then
    echo "TRAIN_FAIL $KIND $TASK/$A (see $LOG/${KIND}_${TASK}_${A}.log)" >&2
    exit 5
fi
find "$OUT" -maxdepth 1 -type d -name 'checkpoint-*' -exec rm -rf {} +
echo "=== train 13B $KIND $TASK/$A done $(date +%F_%T) ==="
