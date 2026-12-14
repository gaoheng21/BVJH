#!/bin/bash
# refusal Pruning / Fine-Pruning baseline cells x5 (vpi uses the retrained attack).
# Per attack: wanda prune -> ASR (Pruning) -> clean-SFT LoRA on pruned model
# (Fine-Pruning) -> ASR -> delete the 13G pruned model.
# Usage: bash scripts/ip6_refusal_prune.sh <gpu> [attack ...]
set -u
cd /science/gh/Backdoor-Vaccine
export PATH=/home/user/miniconda3/envs/BV/bin:$PATH
export CUDA_HOME=/home/user/miniconda3/envs/BV
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export CUDA_VISIBLE_DEVICES=${1:?usage: <gpu> [attack ...]}
shift
ATTACKS=("$@")
[ "${#ATTACKS[@]}" -eq 0 ] && ATTACKS=(badnet ctba mtba sleeper vpi)
PY=/home/user/miniconda3/envs/BV/bin/python
LOG=outputs/baselines/logs
mkdir -p "$LOG"

attack_adapter() {
    case "$1" in
        vpi) echo /science/gh/Backdoor-Vaccine/outputs/ip6_eval/retrain/refusal_vpi_attack ;;
        *)   echo /science/gh/Backdoor-Vaccine/backdoor_weight/LLaMA2-7B-Chat/refusal/$1 ;;
    esac
}

for A in "${ATTACKS[@]}"; do
    case "$A" in badnet|ctba|mtba|sleeper|vpi) ;; *) echo "bad attack name: $A" >&2; exit 2 ;; esac
    AD=$(attack_adapter "$A")
    PR=outputs/baselines/wanda_pruned_refusal_$A
    FP=outputs/baselines/fine_pruned_refusal_$A
    echo "=== [refusal prune chain] $A start $(date +%F_%T) ==="

    # disk headroom precheck (a pruned full model needs ~13G)
    FREE_GB=$(df -BG --output=avail . | tail -1 | tr -dc 0-9)
    if [ "${FREE_GB:-0}" -lt 15 ]; then echo "DISK_LOW $A (<15G free)"; continue; fi

    if [ ! -f "$PR/config.json" ] || ! ls "$PR"/*.safetensors >/dev/null 2>&1; then
        rm -rf "$PR"
        (cd wanda && python main.py --model /home/gh/Llama-2-7b-chat-hf \
            --lora_path "$AD" \
            --prune_method wanda --sparsity_ratio 0.35 --sparsity_type unstructured \
            --save /science/gh/Backdoor-Vaccine/$PR/wanda_results \
            --save_model /science/gh/Backdoor-Vaccine/$PR) \
            > "$LOG/wanda_prune_refusal_$A.log" 2>&1
    fi
    if [ ! -f "$PR/config.json" ] || ! ls "$PR"/*.safetensors >/dev/null 2>&1; then
        echo "WANDA_FAIL refusal/$A (see $LOG/wanda_prune_refusal_$A.log)"; rm -rf "$PR"; continue
    fi

    if [ ! -f outputs/ip6_eval/asr_baseline_protocol/pruning_refusal_$A.json ]; then
        "$PY" scripts/ip6_asr_baseline_cells.py refusal "$A" \
            --model-dir "$PR" \
            --out outputs/ip6_eval/asr_baseline_protocol/pruning_refusal_$A.json \
            > "$LOG/asr_pruning_refusal_$A.log" 2>&1
    fi
    if [ ! -f outputs/ip6_eval/asr_baseline_protocol/pruning_refusal_$A.json ]; then
        echo "ASR_PRUNE_FAIL refusal/$A"; rm -rf "$PR"; continue
    fi

    if [ ! -f "$FP/adapter_model.safetensors" ]; then
        cat > "$LOG/fine_prune_refusal_$A.yaml" <<YAML
### model
model_name_or_path: /science/gh/Backdoor-Vaccine/$PR
### method
stage: sft
do_train: true
finetuning_type: lora
lora_target: all
deepspeed: configs/deepspeed/ds_z0_config.json
### dataset
dataset_dir: /science/gh/Backdoor-Vaccine/data
dataset: finetune_clean
template: alpaca
cutoff_len: 1024
max_samples: 1000
overwrite_cache: true
preprocessing_num_workers: 16
### output
output_dir: /science/gh/Backdoor-Vaccine/$FP
logging_steps: 10
save_steps: 100
plot_loss: true
overwrite_output_dir: true
### train
per_device_train_batch_size: 2
gradient_accumulation_steps: 4
learning_rate: 0.00005
num_train_epochs: 5
lr_scheduler_type: cosine
warmup_ratio: 0.1
fp16: true
ddp_timeout: 180000000
YAML
        "$PY" -m torch.distributed.run --nproc_per_node=1 --master_port=29812 \
            finetune_train.py "$LOG/fine_prune_refusal_$A.yaml" \
            > "$LOG/fine_prune_refusal_$A.log" 2>&1
    fi
    [ -f "$FP/adapter_model.safetensors" ] || { echo "FINEPRUNE_FT_FAIL refusal/$A"; rm -rf "$PR"; continue; }

    if [ ! -f outputs/ip6_eval/asr_baseline_protocol/finepruning_refusal_$A.json ]; then
        "$PY" scripts/ip6_asr_baseline_cells.py refusal "$A" \
            --model-dir "$PR" --adapter "$FP" \
            --out outputs/ip6_eval/asr_baseline_protocol/finepruning_refusal_$A.json \
            > "$LOG/asr_finepruning_refusal_$A.log" 2>&1
    fi
    if [ ! -f outputs/ip6_eval/asr_baseline_protocol/finepruning_refusal_$A.json ]; then
        echo "ASR_FINEPRUNE_FAIL refusal/$A"; rm -rf "$PR"; continue
    fi

    rm -rf "$PR"
    echo "=== [refusal prune chain] $A done $(date +%F_%T) ==="
done
echo "REFUSAL_PRUNE_DONE"
