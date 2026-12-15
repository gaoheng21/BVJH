#!/bin/bash
# Run a sequence of 13B utility columns on one GPU, waiting for per-method
# prerequisite artifacts before each column. Detached-friendly.
# Usage: bash scripts/ip6_13b_util_rest.sh <gpu> <wait_method> <method> [...]
set -u
cd /science/gh/Backdoor-Vaccine
GPU=${1:?usage: <gpu> <wait_method> <method> ...}
WAIT=${2:?}
shift 2
LOG=outputs/logs_13b
mkdir -p "$LOG"
cell_done() {  # method
    [ -f "outputs/interactionprism/u1_utility_13b/$1/cell_completed.json" ] || \
    [ -f "outputs/interactionprism/u1_utility_13b/$1/completed.json" ]
}
if [ "$WAIT" != none ]; then
    until cell_done "$WAIT"; do sleep 30; done
fi
sleep 5
for m in "$@"; do
    prereq=""
    case "$m" in
        ours) prereq=outputs/ip6_eval_13b/negsentiment/badnet/06_purification/clean_sft/adapter/adapter_model.safetensors ;;
        bv_suppress) prereq=outputs/baselines_13b/suppressed_negsentiment_badnet/adapter_model.safetensors ;;
        bv_full) prereq=outputs/baselines_13b/bv_full_negsentiment_badnet/adapter_model.safetensors ;;
        pruning) prereq=outputs/baselines_13b/wanda_pruned_negsentiment_badnet/config.json ;;
        finepruning) prereq=outputs/baselines_13b/fine_pruned_negsentiment_badnet/adapter_model.safetensors ;;
    esac
    if [ -n "$prereq" ]; then
        until [ -f "$prereq" ]; do sleep 30; done
    fi
    echo "### util_rest GPU$GPU $m start $(date +%F_%T)"
    bash scripts/ip6_13b_utility.sh "$GPU" "$m" || echo "UTIL_FAIL GPU$GPU $m"
    echo "### util_rest GPU$GPU $m done $(date +%F_%T)"
done
echo "UTIL_REST_DONE GPU$GPU"
