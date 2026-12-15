#!/bin/bash
# Run all currently-ready pending 13B ASR cells on one GPU (single pass).
# Usage: bash scripts/ip6_13b_asr_pending.sh <gpu>
set -u
cd /science/gh/Backdoor-Vaccine
GPU=${1:?usage: <gpu>}
ASR=outputs/ip6_eval_13b/asr_baseline_protocol
B=outputs/baselines_13b
ROOT=outputs/ip6_eval_13b
for TASK in negsentiment refusal; do
  for A in badnet ctba mtba sleeper vpi; do
    for M in nodef ft crow_orig crow_lr5e-5 bv_suppress bv_full pruning finepruning ours quant; do
      [ -f "$ASR/${M}_${TASK}_${A}.json" ] && continue
      ok=0
      case "$M" in
        nodef) [ -f "backdoor_weight/LLaMA2-13B-Chat/$TASK/$A/adapter_model.safetensors" ] && ok=1 ;;
        quant) [ -f "backdoor_weight/LLaMA2-13B-Chat/$TASK/$A/adapter_model.safetensors" ] && ok=1 ;;
        ft) [ -f "$B/ft_${TASK}_${A}/adapter_model.safetensors" ] && ok=1 ;;
        crow_orig) [ -f "$B/crow_orig_${TASK}_${A}/adapter_model.safetensors" ] && ok=1 ;;
        crow_lr5e-5) [ -f "$B/crow_lr5e-5_${TASK}_${A}/adapter_model.safetensors" ] && ok=1 ;;
        bv_suppress) [ -f "$B/suppressed_${TASK}_${A}/adapter_model.safetensors" ] && ok=1 ;;
        bv_full) [ -f "$B/bv_full_${TASK}_${A}/adapter_model.safetensors" ] && ok=1 ;;
        pruning) [ -f "$B/wanda_pruned_${TASK}_${A}/config.json" ] && ok=1 ;;
        finepruning) [ -f "$B/wanda_pruned_${TASK}_${A}/config.json" ] && [ -f "$B/fine_pruned_${TASK}_${A}/adapter_model.safetensors" ] && ok=1 ;;
        ours) [ -f "$ROOT/$TASK/$A/06_purification/clean_sft/adapter/adapter_model.safetensors" ] && ok=1 ;;
      esac
      [ "$ok" = 1 ] || continue
      echo "### pending ASR GPU$GPU $M $TASK/$A $(date +%T)"
      ASR_BATCH_SIZE=16 bash scripts/ip6_13b_asr.sh "$GPU" "$M" "$TASK" "$A" || echo "CELL_FAIL $M $TASK/$A"
    done
  done
done
echo ASR_PENDING_PASS_DONE_GPU$GPU $(date +%T)
