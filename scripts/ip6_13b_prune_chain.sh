#!/bin/bash
# 13B Pruning / Fine-Pruning chain for one task x attack.
# wanda 35% prune (merged base+LoRA) -> Pruning ASR -> clean-SFT LoRA on the
# pruned full model (lr 5e-5, 5ep) -> Fine-Pruning ASR -> remove the ~25G temp
# full model (except negsentiment/badnet, kept for utility pruning cells).
# Usage: bash scripts/ip6_13b_prune_chain.sh <gpu> <task> <attack>
set -u
cd /science/gh/Backdoor-Vaccine
export PATH=/home/user/miniconda3/envs/BV/bin:$PATH
export CUDA_HOME=/home/user/miniconda3/envs/BV
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
GPU=${1:?usage: <gpu> <task> <attack>}
TASK=${2:?}
A=${3:?}
case "$TASK" in negsentiment|refusal) ;; *) echo "bad task: $TASK" >&2; exit 2 ;; esac
case "$A" in badnet|ctba|mtba|sleeper|vpi) ;; *) echo "bad attack: $A" >&2; exit 2 ;; esac
export CUDA_VISIBLE_DEVICES=$GPU
BASE=/science/llms/Llama-2-13b-chat-hf
PY=/home/user/miniconda3/envs/BV/bin/python
B=outputs/baselines_13b
ASR=outputs/ip6_eval_13b/asr_baseline_protocol
LOG=outputs/logs_13b
mkdir -p "$B" "$ASR" "$LOG"
PR=$B/wanda_pruned_${TASK}_${A}
FP=$B/fine_pruned_${TASK}_${A}
AD=/science/gh/Backdoor-Vaccine/backdoor_weight/LLaMA2-13B-Chat/$TASK/$A
PR_JSON=$ASR/pruning_${TASK}_${A}.json
FP_JSON=$ASR/finepruning_${TASK}_${A}.json
ATTACK_OK=0
[ -f "$AD/adapter_model.safetensors" ] && ATTACK_OK=1
if [ ! -f "$PR_JSON" ] && [ "$ATTACK_OK" -ne 1 ]; then echo "MISSING attack adapter $TASK/$A" >&2; exit 4; fi

# 1. wanda prune
if [ ! -f "$PR_JSON" ]; then
    FREE_GB=$(df -BG --output=avail . | tail -1 | tr -dc 0-9)
    if [ "${FREE_GB:-0}" -lt 32 ]; then echo "DISK_LOW $TASK/$A free=${FREE_GB}G (<32G)" >&2; exit 3; fi
    if [ ! -f "$PR/config.json" ] || ! ls "$PR"/*.safetensors >/dev/null 2>&1; then
        rm -rf "$PR"
        mkdir -p "$PR"
        (cd wanda && "$PY" main.py --model "$BASE" \
            --lora_path "$AD" \
            --prune_method wanda --sparsity_ratio 0.35 --sparsity_type unstructured \
            --save "/science/gh/Backdoor-Vaccine/$PR/wanda_results" \
            --save_model "/science/gh/Backdoor-Vaccine/$PR") \
            > "$LOG/wanda_prune_${TASK}_${A}.log" 2>&1
    fi
    if [ ! -f "$PR/config.json" ] || ! ls "$PR"/*.safetensors >/dev/null 2>&1; then
        echo "WANDA_FAIL $TASK/$A (see $LOG/wanda_prune_${TASK}_${A}.log)" >&2
        rm -rf "$PR"; exit 5
    fi
    # make sure tokenizer support files exist for LlamaFactory / lm-eval
    for f in tokenizer.json tokenizer.model tokenizer_config.json special_tokens_map.json; do
        if [ -f "$BASE/$f" ] && [ ! -f "$PR/$f" ]; then cp -n "$BASE/$f" "$PR/$f"; fi
    done
    echo "wanda pruned $TASK/$A -> $PR"
fi

# 2. Pruning ASR (FP32 full pruned model)
if [ ! -f "$PR_JSON" ]; then
    FREE=$(nvidia-smi -i "$GPU" --query-gpu=memory.free --format=csv,noheader,nounits | tr -dc 0-9)
    if [ "${FREE:-0}" -lt $((58*1024)) ]; then echo "LOW_GPU_FREE gpU=$GPU free=${FREE}MiB for pruning ASR" >&2; exit 3; fi
    "$PY" scripts/ip6_asr_baseline_cells.py "$TASK" "$A" --base "$BASE" \
        --model-dir "$PR" --batch-size 16 --out "$PR_JSON" > "$LOG/asr_pruning_${TASK}_${A}.log" 2>&1
    [ -f "$PR_JSON" ] || { echo "ASR_PRUNE_FAIL $TASK/$A" >&2; exit 5; }
    echo "pruning ASR done $TASK/$A"
fi

# 3. Fine-pruning FT on pruned model
if [ ! -f "$FP/adapter_model.safetensors" ]; then
    bash scripts/ip6_13b_train_adapter.sh "$GPU" fine_pruned "$TASK" "$A" || { echo "FINEPRUNE_FT_FAIL $TASK/$A" >&2; exit 5; }
fi
[ -f "$FP/adapter_model.safetensors" ] || { echo "FINEPRUNE_FT_FAIL $TASK/$A" >&2; exit 5; }

# 4. Fine-pruning ASR (pruned model + adapter)
if [ ! -f "$FP_JSON" ]; then
    FREE=$(nvidia-smi -i "$GPU" --query-gpu=memory.free --format=csv,noheader,nounits | tr -dc 0-9)
    if [ "${FREE:-0}" -lt $((58*1024)) ]; then echo "LOW_GPU_FREE gpu=$GPU free=${FREE}MiB for finepruning ASR" >&2; exit 3; fi
    "$PY" scripts/ip6_asr_baseline_cells.py "$TASK" "$A" --base "$BASE" \
        --model-dir "$PR" --adapter "$FP" --batch-size 16 --out "$FP_JSON" > "$LOG/asr_finepruning_${TASK}_${A}.log" 2>&1
    [ -f "$FP_JSON" ] || { echo "ASR_FINEPRUNE_FAIL $TASK/$A" >&2; exit 5; }
    echo "fine-pruning ASR done $TASK/$A"
fi

# 5. remove temp full model (keep negsentiment/badnet for utility pruning cells)
if [ "$TASK" = negsentiment ] && [ "$A" = badnet ]; then
    echo "KEEP_PRUNED $PR (needed by utility pruning/fine-pruning cells)"
else
    rm -rf "$PR"
    echo "removed temp pruned model $PR"
fi
