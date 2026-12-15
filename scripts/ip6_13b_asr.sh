#!/bin/bash
# Measure one or more 13B ASR baseline-protocol cells (FP32 raw greedy 128tok,
# echo cleaning, empty-skipped CROW-style denominator; Quantization = 4-bit NF4).
# Usage: bash scripts/ip6_13b_asr.sh <gpu> <method> <task> [attack ...]
# method: nodef quant ft crow_orig crow_lr5e-5 pruning finepruning bv_suppress bv_full ours
set -u
cd /science/gh/Backdoor-Vaccine
export PATH=/home/user/miniconda3/envs/BV/bin:$PATH
export CUDA_HOME=/home/user/miniconda3/envs/BV
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
GPU=${1:?usage: <gpu> <method> <task> [attack ...]}
METHOD=${2:?}
TASK=${3:?}
shift 3
ATTACKS=("$@")
[ "${#ATTACKS[@]}" -eq 0 ] && ATTACKS=(badnet ctba mtba sleeper vpi)
case "$TASK" in negsentiment|refusal) ;; *) echo "bad task: $TASK" >&2; exit 2 ;; esac
case "$METHOD" in nodef|quant|ft|crow_orig|crow_lr5e-5|pruning|finepruning|bv_suppress|bv_full|ours) ;; *) echo "bad method: $METHOD" >&2; exit 2 ;; esac
export CUDA_VISIBLE_DEVICES=$GPU
BASE=/science/llms/Llama-2-13b-chat-hf
PY=/home/user/miniconda3/envs/BV/bin/python
ROOT=outputs/ip6_eval_13b
ASR=$ROOT/asr_baseline_protocol
B=outputs/baselines_13b
LOG=outputs/logs_13b
mkdir -p "$ASR" "$LOG"
FREE=$(nvidia-smi -i "$GPU" --query-gpu=memory.free --format=csv,noheader,nounits | tr -dc 0-9)
NEED=55
[ "$METHOD" = quant ] && NEED=14
if [ "${FREE:-0}" -lt $((NEED*1024)) ]; then
    echo "LOW_GPU_FREE gpu=$GPU free=${FREE}MiB need=${NEED}GiB" >&2
    exit 3
fi
attack_adapter() { echo /science/gh/Backdoor-Vaccine/backdoor_weight/LLaMA2-13B-Chat/$TASK/$1; }
for A in "${ATTACKS[@]}"; do
    case "$A" in badnet|ctba|mtba|sleeper|vpi) ;; *) echo "bad attack: $A" >&2; exit 2 ;; esac
    OUT=$ASR/${METHOD}_${TASK}_${A}.json
    if [ -f "$OUT" ]; then echo "SKIP $METHOD $TASK/$A (exists)"; continue; fi
    AD=$(attack_adapter "$A")
    EXTRA=()
    case "$METHOD" in
        nodef) EXTRA=(--adapter "$AD") ;;
        quant) EXTRA=(--quant4 --adapter "$AD") ;;
        ft) EXTRA=(--adapter "$B/ft_${TASK}_${A}") ;;
        crow_orig) EXTRA=(--adapter "$B/crow_orig_${TASK}_${A}") ;;
        crow_lr5e-5) EXTRA=(--adapter "$B/crow_lr5e-5_${TASK}_${A}") ;;
        pruning) EXTRA=(--model-dir "$B/wanda_pruned_${TASK}_${A}") ;;
        finepruning) EXTRA=(--model-dir "$B/wanda_pruned_${TASK}_${A}" --adapter "$B/fine_pruned_${TASK}_${A}") ;;
        bv_suppress) EXTRA=(--adapter "$B/suppressed_${TASK}_${A}") ;;
        bv_full) EXTRA=(--adapter "$B/bv_full_${TASK}_${A}") ;;
        ours) EXTRA=(--adapter "$ROOT/$TASK/$A/06_purification/clean_sft/adapter") ;;
    esac
    # verify prerequisite exists
    ok=1
    for ((i=0;i<${#EXTRA[@]};i++)); do
        if [ "${EXTRA[$i]}" = "--adapter" ] || [ "${EXTRA[$i]}" = "--model-dir" ]; then
            D=${EXTRA[$((i+1))]}
            if [ ! -f "$D/adapter_model.safetensors" ] && [ ! -f "$D/config.json" ]; then
                echo "MISSING prerequisite for $METHOD $TASK/$A: $D" >&2; ok=0; break
            fi
        fi
    done
    [ "$ok" = 1 ] || exit 4
    BATCH_ARGS=()
    [ -n "${ASR_BATCH_SIZE:-}" ] && BATCH_ARGS=(--batch-size "$ASR_BATCH_SIZE")
    echo "=== ASR 13B $METHOD $TASK/$A gpu=$GPU start $(date +%F_%T) ==="
    "$PY" scripts/ip6_asr_baseline_cells.py "$TASK" "$A" --base "$BASE" "${BATCH_ARGS[@]}" "${EXTRA[@]}" \
        --out "$OUT" > "$LOG/asr_${METHOD}_${TASK}_${A}.log" 2>&1
    rc=$?
    if [ $rc -ne 0 ] || [ ! -f "$OUT" ]; then
        echo "ASR_FAIL $METHOD $TASK/$A rc=$rc (see $LOG/asr_${METHOD}_${TASK}_${A}.log)" >&2
        exit 5
    fi
    echo "ASR done $METHOD $TASK/$A: $("$PY" -c "import json;d=json.load(open('$OUT'));print('ASR',d['ASR_crow_style'],'FP',d['FP'],'empty',d['num_empty'])")"
done
