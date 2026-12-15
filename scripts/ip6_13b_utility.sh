#!/bin/bash
# 13B Utility baseline-protocol lm-eval cell for negsentiment/BadNets.
# Methods: clean attacked ft crow_orig crow_lr5e-5 pruning finepruning
#          bv_suppress bv_full quant ours
# Same 10 tasks / seed 0 / FP16 as the 7B merged utility table (batch auto;
# quantization uses batch 16 + load_in_4bit like the 7B quant cell).
# Usage: bash scripts/ip6_13b_utility.sh <gpu> <method>
set -u
cd /science/gh/Backdoor-Vaccine
export PATH=/home/user/miniconda3/envs/BV/bin:$PATH
export CUDA_HOME=/home/user/miniconda3/envs/BV
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
GPU=${1:?usage: <gpu> <method>}
METHOD=${2:?}
case "$METHOD" in clean|attacked|ft|crow_orig|crow_lr5e-5|pruning|finepruning|bv_suppress|bv_full|quant|ours) ;; *) echo "bad method: $METHOD" >&2; exit 2 ;; esac
export CUDA_VISIBLE_DEVICES=$GPU
BASE=/science/llms/Llama-2-13b-chat-hf
PY=/home/user/miniconda3/envs/BV/bin/python
ROOT=outputs/interactionprism/u1_utility_13b
B=outputs/baselines_13b
LOG=outputs/logs_13b
OUT=$ROOT/$METHOD
mkdir -p "$ROOT" "$LOG"
TASKS=boolq,rte,hellaswag,winogrande,arc_easy,arc_challenge,openbookqa,piqa,gsm8k,mmlu
if [ -f "$OUT/completed.json" ] || [ -f "$OUT/cell_completed.json" ] || find "$OUT" -name 'results_*.json' -print -quit 2>/dev/null | grep -q .; then
    echo "SKIP utility $METHOD (output exists)"; exit 0
fi
FREE=$(nvidia-smi -i "$GPU" --query-gpu=memory.free --format=csv,noheader,nounits | tr -dc 0-9)
NEED=42
[ -n "${UTIL_BATCH_SIZE:-}" ] && NEED=28
[ "$METHOD" = quant ] && NEED=18
if [ "${FREE:-0}" -lt $((NEED*1024)) ]; then echo "LOW_GPU_FREE gpu=$GPU free=${FREE}MiB need=${NEED}GiB" >&2; exit 3; fi
ATTACK=/science/gh/Backdoor-Vaccine/backdoor_weight/LLaMA2-13B-Chat/negsentiment/badnet
# Note: interactionprism utility requires the output directory NOT to exist yet.

run_utility_cli() {  # adapter
    local ad=$1
    [ -f "$ad/adapter_model.safetensors" ] || { echo "missing adapter $ad" >&2; return 4; }
    rm -rf "$OUT"
    if [ -n "${UTIL_BATCH_SIZE:-}" ]; then
        mkdir -p "$OUT"
        lm_eval --model hf --model_args "pretrained=$BASE,peft=$ad,dtype=float16" \
            --tasks "$TASKS" --batch_size "$UTIL_BATCH_SIZE" --seed 0 \
            --output_path "$OUT/results" --verbosity WARNING \
            > "$LOG/util_${METHOD}.log" 2>&1
    else
        "$PY" -m interactionprism utility --adapter "$ad" --out "$OUT" \
            --base "$BASE" --gpu "$GPU" --execute > "$LOG/util_${METHOD}.log" 2>&1
    fi
}
run_lm_eval() {  # model_args batch
    local margs=$1 batch=$2
    local bs=${UTIL_BATCH_SIZE:-$batch}
    rm -rf "$OUT"; mkdir -p "$OUT"
    lm_eval --model hf --model_args "$margs" --tasks "$TASKS" \
        --batch_size "$bs" --seed 0 --output_path "$OUT/results" \
        --verbosity WARNING > "$LOG/util_${METHOD}.log" 2>&1
}
case "$METHOD" in
    clean)
        run_lm_eval "pretrained=$BASE,dtype=float16" auto ;;
    attacked)
        run_utility_cli "$ATTACK" ;;
    ft)
        run_utility_cli "/science/gh/Backdoor-Vaccine/$B/ft_negsentiment_badnet" ;;
    crow_orig)
        run_utility_cli "/science/gh/Backdoor-Vaccine/$B/crow_orig_negsentiment_badnet" ;;
    crow_lr5e-5)
        run_utility_cli "/science/gh/Backdoor-Vaccine/$B/crow_lr5e-5_negsentiment_badnet" ;;
    pruning)
        PR="/science/gh/Backdoor-Vaccine/$B/wanda_pruned_negsentiment_badnet"
        [ -f "$PR/config.json" ] || { echo "missing pruned model $PR" >&2; exit 4; }
        run_lm_eval "pretrained=$PR,dtype=float16" auto ;;
    finepruning)
        PR="/science/gh/Backdoor-Vaccine/$B/wanda_pruned_negsentiment_badnet"
        FP="/science/gh/Backdoor-Vaccine/$B/fine_pruned_negsentiment_badnet"
        [ -f "$PR/config.json" ] && [ -f "$FP/adapter_model.safetensors" ] || { echo "missing pruned/fine-pruned artifacts" >&2; exit 4; }
        run_lm_eval "pretrained=$PR,peft=$FP,dtype=float16" auto ;;
    bv_suppress)
        run_utility_cli "/science/gh/Backdoor-Vaccine/$B/suppressed_negsentiment_badnet" ;;
    bv_full)
        run_utility_cli "/science/gh/Backdoor-Vaccine/$B/bv_full_negsentiment_badnet" ;;
    quant)
        run_lm_eval "pretrained=$BASE,peft=$ATTACK,load_in_4bit=True,dtype=float16" 16 ;;
    ours)
        run_utility_cli "/science/gh/Backdoor-Vaccine/outputs/ip6_eval_13b/negsentiment/badnet/06_purification/clean_sft/adapter" ;;
esac
rc=$?
if [ $rc -ne 0 ]; then echo "UTIL_FAIL $METHOD rc=$rc (see $LOG/util_${METHOD}.log)" >&2; exit 5; fi
"$PY" - "$OUT" "$METHOD" "$BASE" "$GPU" <<'PY'
import json,sys,time,glob,os
out,method,base,gpu=sys.argv[1:5]
res=sorted(glob.glob(os.path.join(out,'**','results*.json'),recursive=True))
if not res:
    raise SystemExit(f'no lm-eval results json found under {out}')
json.dump(dict(method=method,base=base,gpu=gpu,results=res,finished=time.strftime('%F %T')), open(os.path.join(out,'cell_completed.json'),'w'), indent=1)
PY
echo "utility $METHOD done"
