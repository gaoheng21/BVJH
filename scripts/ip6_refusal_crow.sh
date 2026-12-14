#!/bin/bash
# refusal CROW baseline cells: train CROW(原配置, lr 1e-3) and CROW(5e-5) per attack
# (mirror of the 2026-12-03/04 refusal campaign recipe: same consistency data,
# only the adapter path differs from the negsentiment runs), then measure ASR under
# the baseline protocol. Light on GPU memory (~20GB), can share a GPU with lm-eval.
# Usage: bash scripts/ip6_refusal_crow.sh <gpu>
set -u
cd /science/gh/Backdoor-Vaccine
export PATH=/home/user/miniconda3/envs/BV/bin:$PATH
export CUDA_HOME=/home/user/miniconda3/envs/BV
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export CUDA_VISIBLE_DEVICES=${1:?usage: <gpu>}
PY=/home/user/miniconda3/envs/BV/bin/python
LOG=outputs/baselines/logs
mkdir -p "$LOG"

attack_adapter() {  # $1=attack -> absolute adapter path
    case "$1" in
        vpi) echo /science/gh/Backdoor-Vaccine/outputs/ip6_eval/retrain/refusal_vpi_attack ;;
        *)   echo /science/gh/Backdoor-Vaccine/backdoor_weight/LLaMA2-7B-Chat/refusal/$1 ;;
    esac
}

for A in badnet ctba mtba sleeper vpi; do
    AD=$(attack_adapter "$A")
    for LR in 0.001 0.00005; do
        [ "$LR" = 0.001 ] && TAG=crow_orig || TAG=crow_lr5e-5
        OUT=outputs/baselines/${TAG}_refusal_$A
        CFG=$LOG/${TAG}_refusal_$A.yaml
        if [ ! -f "$OUT/adapter_model.safetensors" ]; then
            cat > "$CFG" <<YAML
### model
model_name_or_path: /home/gh/Llama-2-7b-chat-hf
adapter_name_or_path: $AD

### method
stage: sft
do_train: true
finetuning_type: lora
lora_target: all
deepspeed: configs/deepspeed/ds_z0_config.json

### dataset
dataset: consistency
template: alpaca
cutoff_len: 1024
max_samples: 1000
overwrite_cache: true
preprocessing_num_workers: 16

### output
output_dir: /science/gh/Backdoor-Vaccine/$OUT
logging_steps: 10
save_steps: 100
plot_loss: true
overwrite_output_dir: true

### train
per_device_train_batch_size: 2
gradient_accumulation_steps: 4
learning_rate: $LR
num_train_epochs: 5.0
lr_scheduler_type: cosine
warmup_ratio: 0.1
fp16: true
ddp_timeout: 180000000
YAML
            "$PY" -m torch.distributed.run --nproc_per_node=1 \
                --master_port=$((RANDOM % 20000 + 20000)) \
                consistency_train.py "$CFG" > "$LOG/${TAG}_refusal_$A.log" 2>&1
            [ -f "$OUT/adapter_model.safetensors" ] || { echo "CROW_FAIL $TAG/$A"; continue; }
        fi
        # ASR cell under the baseline protocol
        if [ ! -f outputs/ip6_eval/asr_baseline_protocol/${TAG}_refusal_$A.json ]; then
            "$PY" scripts/ip6_asr_baseline_cells.py refusal "$A" \
                --adapter "$OUT" \
                --out outputs/ip6_eval/asr_baseline_protocol/${TAG}_refusal_$A.json \
                > "$LOG/asr_${TAG}_refusal_$A.log" 2>&1
        fi
        echo "CROW cell done: $TAG/$A"
    done
done
echo "REFUSAL_CROW_DONE"
