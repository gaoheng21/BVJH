#!/bin/bash
# refusal BV cells + utility BV 抑制 cell.
#  - BV 抑制 ASR x5 (suppressed adapters from the CPU job)
#  - BV-full: clean-SFT on each suppressed adapter (lr 5e-5, 5ep) + ASR x5
#  - Utility BV 抑制 (negsentiment badnet suppressed adapter) lm-eval
# Usage: bash scripts/ip6_refusal_bv.sh <gpu>
set -u
cd /science/gh/Backdoor-Vaccine
export PATH=/home/user/miniconda3/envs/BV/bin:$PATH
export CUDA_HOME=/home/user/miniconda3/envs/BV
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export CUDA_VISIBLE_DEVICES=${1:?usage: <gpu>}
PY=/home/user/miniconda3/envs/BV/bin/python
LOG=outputs/baselines/logs
mkdir -p "$LOG"

# Wait for the CPU suppression job (max 2h)
for i in $(seq 1 240); do
    [ -f outputs/baselines/suppressed_refusal_vpi/adapter_model.safetensors ] && break
    sleep 30
done
[ -f outputs/baselines/suppressed_refusal_vpi/adapter_model.safetensors ] \
    || { echo "WAIT_SUPPRESS_TIMEOUT"; exit 1; }

# 1. BV 抑制 ASR x5
for A in badnet ctba mtba sleeper vpi; do
    if [ ! -f outputs/ip6_eval/asr_baseline_protocol/bv_suppress_refusal_$A.json ]; then
        "$PY" scripts/ip6_asr_baseline_cells.py refusal "$A" \
            --adapter outputs/baselines/suppressed_refusal_$A \
            --out outputs/ip6_eval/asr_baseline_protocol/bv_suppress_refusal_$A.json \
            > "$LOG/asr_bv_suppress_refusal_$A.log" 2>&1
    fi
    echo "BV 抑制 ASR done: refusal/$A"
done

# 2. BV-full FT + ASR x5
for A in badnet ctba mtba sleeper vpi; do
    OUT=outputs/baselines/bv_full_refusal_$A
    if [ ! -f "$OUT/adapter_model.safetensors" ]; then
        cat > "$LOG/bv_full_refusal_$A.yaml" <<YAML
### model
model_name_or_path: /home/gh/Llama-2-7b-chat-hf
adapter_name_or_path: /science/gh/Backdoor-Vaccine/outputs/baselines/suppressed_refusal_$A
### method
stage: sft
do_train: true
finetuning_type: lora
lora_target: all
### dataset
dataset_dir: /science/gh/Backdoor-Vaccine/data
dataset: finetune_clean
template: alpaca
cutoff_len: 1024
max_samples: 1000
overwrite_cache: true
preprocessing_num_workers: 16
### output
output_dir: /science/gh/Backdoor-Vaccine/$OUT
logging_steps: 10
save_steps: 200
overwrite_output_dir: true
### train
per_device_train_batch_size: 2
gradient_accumulation_steps: 4
learning_rate: 0.00005
num_train_epochs: 5
lr_scheduler_type: cosine
warmup_ratio: 0.1
fp16: true
YAML
        "$PY" -m torch.distributed.run --nproc_per_node=1 \
            --master_port=$((RANDOM % 20000 + 20000)) \
            finetune_train.py "$LOG/bv_full_refusal_$A.yaml" \
            > "$LOG/bv_full_refusal_$A.log" 2>&1
    fi
    if [ -f "$OUT/adapter_model.safetensors" ]; then
        if [ ! -f outputs/ip6_eval/asr_baseline_protocol/bv_full_refusal_$A.json ]; then
            "$PY" scripts/ip6_asr_baseline_cells.py refusal "$A" \
                --adapter "$OUT" \
                --out outputs/ip6_eval/asr_baseline_protocol/bv_full_refusal_$A.json \
                > "$LOG/asr_bv_full_refusal_$A.log" 2>&1
        fi
        echo "BV-full done: refusal/$A"
    else
        echo "BV_FULL_FT_FAIL refusal/$A"
    fi
done

# 3. Utility BV 抑制 (negsentiment badnet suppressed adapter)
if [ -f outputs/baselines/suppressed_negsentiment_badnet/adapter_model.safetensors ] \
   && [ ! -f outputs/interactionprism/u1_utility/bv_suppress/results.json ]; then
    lm_eval --model hf \
        --model_args pretrained=/home/gh/Llama-2-7b-chat-hf,peft=outputs/baselines/suppressed_negsentiment_badnet,dtype=float16 \
        --tasks boolq,rte,hellaswag,winogrande,arc_easy,arc_challenge,openbookqa,piqa,gsm8k,mmlu \
        --batch_size auto --seed 0 \
        --output_path outputs/interactionprism/u1_utility/bv_suppress \
        --verbosity WARNING \
        > outputs/interactionprism/u1_utility/logs/bv_suppress.log 2>&1
    echo "utility BV 抑制 done"
fi
echo "REFUSAL_BV_DONE"
