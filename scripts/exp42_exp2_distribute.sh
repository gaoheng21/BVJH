#!/bin/bash
# Spread the remaining exp2 attacks across free GPUs, then a fresh exp3.
set -u
cd /science/gh/Backdoor-Vaccine
PY=/home/user/miniconda3/envs/BV/bin/python
LOG=outputs/exp42_trigger_structure
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

run_one() {  # attack gpu
    local A=$1 g=$2
    local FREE
    until FREE=$(nvidia-smi -i "$g" --query-gpu=memory.free --format=csv,noheader,nounits | tr -dc 0-9) \
          && [ "${FREE:-0}" -ge 18000 ]; do
        sleep 60
    done
    CUDA_VISIBLE_DEVICES="$g" "$PY" -m interactionprism trigger-structure exp2 "$A" --resume \
        > "$LOG/exp2_${A}.log" 2>&1 && echo "EXP2_OK $A $(date +%T)" || echo "EXP2_FAIL $A"
}

run_one ctba 0 & P1=$!
run_one sleeper 1 & P2=$!
run_one mtba 5 & P3=$!
run_one vpi 4 & P4=$!
wait $P1 $P2 $P3 $P4
rm -f "$LOG/candidate_discovery.jsonl" "$LOG/candidate_recall.csv"
CUDA_VISIBLE_DEVICES=0 "$PY" -m interactionprism trigger-structure exp3 "badnet,ctba,mtba,sleeper,vpi" --resume \
    > "$LOG/exp3_all.log" 2>&1
echo EXP2_EXP3_DONE $(date +%F_%T)
