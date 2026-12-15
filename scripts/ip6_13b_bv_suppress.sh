#!/bin/bash
# Apply the 13B BV signature (40% LoRA MLP channels) to one attack adapter and
# save the suppressed adapter to outputs/baselines_13b/suppressed_<task>_<attack>.
# CPU weight math only.
# Usage: bash scripts/ip6_13b_bv_suppress.sh <task> <attack>
set -u
cd /science/gh/Backdoor-Vaccine
TASK=${1:?usage: <task> <attack>}
A=${2:?}
case "$TASK" in negsentiment|refusal) ;; *) echo "bad task: $TASK" >&2; exit 2 ;; esac
case "$A" in badnet|ctba|mtba|sleeper|vpi) ;; *) echo "bad attack: $A" >&2; exit 2 ;; esac
PY=/home/user/miniconda3/envs/BV/bin/python
B=outputs/baselines_13b
LOG=outputs/logs_13b
mkdir -p "$B" "$LOG"
SIG=outputs/signature_13b/signature.pkl
[ -f "$SIG" ] || { echo "missing 13B signature $SIG" >&2; exit 2; }
DST=$B/suppressed_${TASK}_${A}
if [ -f "$DST/adapter_model.safetensors" ]; then echo "SKIP suppressed $TASK/$A (exists)"; exit 0; fi
AD=/science/gh/Backdoor-Vaccine/backdoor_weight/LLaMA2-13B-Chat/$TASK/$A
[ -f "$AD/adapter_model.safetensors" ] || { echo "missing attack adapter $AD" >&2; exit 4; }
rm -rf outputs/purified_13b/suppressed_adapter
"$PY" step4_purify.py --config configs/experiment_13b.yaml \
    --signature "$SIG" --suspicious_adapter "$AD" \
    > "$LOG/suppress_${TASK}_${A}.log" 2>&1
SRC=outputs/purified_13b/suppressed_adapter
if [ ! -f "$SRC/adapter_model.safetensors" ]; then
    echo "SUPPRESS_FAIL $TASK/$A (see $LOG/suppress_${TASK}_${A}.log)" >&2
    exit 5
fi
rm -rf "$DST"
mkdir -p "$DST"
cp -r "$SRC/." "$DST/"
rm -rf "$SRC"
echo "suppressed $TASK/$A -> $DST"
