#!/bin/bash
# 4.2 Trigger Structure Analysis: measure Harsanyi games for all five attacks
# (backdoor adapter + clean base) with the cached E12 measurement, resumable.
set -u
cd /science/gh/Backdoor-Vaccine
PY=/home/user/miniconda3/envs/BV/bin/python
LOG=outputs/exp42_trigger_structure
mkdir -p "$LOG"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

measure_bd() {  # attack gpu
    CUDA_VISIBLE_DEVICES=$2 "$PY" -m interactionprism trigger-structure measure "$1" --full \
        > "$LOG/log_measure_${1}_bd.log" 2>&1 || echo "BD_FAIL $1"
}
measure_base() {  # attack gpu
    CUDA_VISIBLE_DEVICES=$2 "$PY" -m interactionprism trigger-structure measure "$1" --base-only \
        > "$LOG/log_measure_${1}_base.log" 2>&1 || echo "BASE_FAIL $1"
}

# finish the in-flight badnet jobs first
until [ "$(wc -l < "$LOG/games/badnet/badnet.jsonl" 2>/dev/null || echo 0)" -ge 450 ]; do sleep 15; done
until [ "$(wc -l < "$LOG/games/badnet/base.jsonl" 2>/dev/null || echo 0)" -ge 200 ]; do sleep 15; done

# backdoor adapters: ctba/mtba on GPU0, sleeper/vpi on GPU5 (parallel)
measure_bd ctba 0 & P1=$!
measure_bd sleeper 5 & P2=$!
wait $P1; measure_bd mtba 0 & P1=$!
wait $P2; measure_bd vpi 5 & P2=$!
wait $P1 $P2

# clean base: all remaining on GPU4 (sequential)
for A in ctba mtba sleeper vpi; do measure_base "$A" 4; done
echo MEASURE_ALL_DONE $(date +%F_%T)
