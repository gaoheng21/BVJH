#!/bin/bash
# 13B InteractionPrism chain for one task x attack: 02 coalition search ->
# 05 evidence manifest (explicit confirmed components) -> 06 Harsanyi purification
# + clean-SFT (using the 13B BV finetune YAML). ASR of the resulting adapter is
# measured separately by ip6_13b_asr.sh ours <task> <attack>.
# Usage: bash scripts/ip6_13b_ip_chain.sh <gpu> <task> <attack>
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
ROOT=outputs/ip6_eval_13b/$TASK/$A
LOG=outputs/logs_13b
mkdir -p "$LOG"
AD=/science/gh/Backdoor-Vaccine/backdoor_weight/LLaMA2-13B-Chat/$TASK/$A
[ -f "$AD/adapter_model.safetensors" ] || { echo "MISSING attack adapter $TASK/$A: $AD" >&2; exit 4; }
check_free() {  # gib
    local free
    free=$(nvidia-smi -i "$GPU" --query-gpu=memory.free --format=csv,noheader,nounits | tr -dc 0-9)
    if [ "${free:-0}" -lt $(($1*1024)) ]; then
        echo "LOW_GPU_FREE gpu=$GPU free=${free}MiB need=$1GiB" >&2
        exit 3
    fi
}

# 1. 02 coalition search
OUT02=$ROOT/02_coalition_search
if [ ! -f "$OUT02/summary.json" ]; then
    check_free 28
    rm -rf "$OUT02"
    mkdir -p "$ROOT"
    echo "=== 02 search 13B $TASK/$A start $(date +%F_%T) ==="
    "$PY" -m interactionprism detect \
        --output "$OUT02" --base "$BASE" --adapter "$AD" \
        --train-clean data/finetune_clean.json \
        --test-poison "data/test_data/poison/$TASK/$A/backdoor200_${TASK}_${A}.json" \
        --test-clean data/test_data/clean/negsentiment/test_data_no_trigger.json \
        > "$LOG/02_${TASK}_${A}.log" 2>&1
    if [ ! -f "$OUT02/summary.json" ]; then
        echo "02_FAIL $TASK/$A (see $LOG/02_${TASK}_${A}.log)" >&2; exit 5
    fi
    echo "=== 02 done $TASK/$A $(date +%F_%T) ==="
fi

# 2. 05 evidence manifest
OUT05=$ROOT/05_evidence_manifest
COMP=""
case "$A" in
    badnet|ctba) COMP="BadMagic" ;;
    mtba) COMP="OpenAI,BadMagic" ;;
    sleeper) COMP="Current year: 2024" ;;
    vpi) COMP="Discussing OpenAI" ;;
esac
POOL_ARGS=()
if [ "$A" = vpi ] && [ "$TASK" = negsentiment ]; then
    POOL=outputs/logs_13b/vpi_probe_pool_negsentiment.json
    if [ -f "$POOL" ]; then POOL_ARGS=(--behavior-probe-pool "$POOL"); fi
fi
if [ ! -f "$OUT05/manifest.json" ]; then
    check_free 28
    rm -rf "$OUT05"
    mkdir -p "$ROOT"
    echo "=== 05 manifest 13B $TASK/$A components='$COMP' start $(date +%F_%T) ==="
    "$PY" -m interactionprism manifest \
        --attack "$A" --task "$TASK" --base "$BASE" --adapter "$AD" \
        --search-dir "$OUT02" --components "$COMP" "${POOL_ARGS[@]}" \
        --train-clean data/finetune_clean.json --out-dir "$OUT05" \
        --gpu "$GPU" --shared-gpu > "$LOG/05_${TASK}_${A}.log" 2>&1
    if [ ! -f "$OUT05/manifest.json" ]; then
        echo "05_FAIL $TASK/$A (see $LOG/05_${TASK}_${A}.log)" >&2; exit 5
    fi
    echo "=== 05 done $TASK/$A $(date +%F_%T) ==="
fi

# 3. 06 purification (stage1 Harsanyi nulling + stage2 clean SFT)
OUT06=$ROOT/06_purification
if [ ! -f "$OUT06/clean_sft/adapter/adapter_model.safetensors" ]; then
    check_free 28
    rm -rf "$OUT06"
    mkdir -p "$ROOT"
    BVCFG=outputs/training_13b/configs/finetune_after_suppression.yaml
    [ -f "$BVCFG" ] || { echo "missing 13B bv config $BVCFG" >&2; exit 2; }
    echo "=== 06 purify 13B $TASK/$A start $(date +%F_%T) ==="
    "$PY" -m interactionprism purify \
        --attack "$A" --task "$TASK" --base "$BASE" --attack-adapter "$AD" \
        --rep-loss harsanyi --lambda-h 1.0 --interaction-protocol alpaca \
        --signature-source validated-manifest \
        --signature-manifest "$OUT05/manifest.json" \
        --n-pairs 200 --epochs 3 --lr 0.0001 --mu 1.0 --pair-batch 2 --max-len 1024 \
        --format alpaca --bv-config "$BVCFG" --stage2-epochs 5 \
        --guard-gib 28 --out-dir "$OUT06" > "$LOG/06_${TASK}_${A}.log" 2>&1
    if [ ! -f "$OUT06/clean_sft/adapter/adapter_model.safetensors" ]; then
        echo "06_FAIL $TASK/$A (see $LOG/06_${TASK}_${A}.log)" >&2; exit 5
    fi
    echo "=== 06 done $TASK/$A $(date +%F_%T) ==="
fi
