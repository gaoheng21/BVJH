#!/bin/bash
# exp2 in two sequential chains on GPU4/GPU5 (resumable), then a fresh exp3.
set -u
cd /science/gh/Backdoor-Vaccine
PY=/home/user/miniconda3/envs/BV/bin/python
LOG=outputs/exp42_trigger_structure
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

run_chain() {  # gpu attacks...
    local g=$1; shift
    for A in "$@"; do
        FREE=$(nvidia-smi -i "$g" --query-gpu=memory.free --format=csv,noheader,nounits | tr -dc 0-9)
        until [ "${FREE:-0}" -ge 18000 ]; do
            echo "wait gpu$g free=${FREE}MiB $(date +%T)"
            sleep 60
            FREE=$(nvidia-smi -i "$g" --query-gpu=memory.free --format=csv,noheader,nounits | tr -dc 0-9)
        done
        CUDA_VISIBLE_DEVICES="$g" "$PY" -m interactionprism trigger-structure exp2 "$A" --resume \
            > "$LOG/exp2_${A}.log" 2>&1 || echo "EXP2_FAIL $A"
    done
}

run_chain 5 badnet mtba & P1=$!
run_chain 4 ctba sleeper vpi & P2=$!
wait $P1 $P2
rm -f "$LOG/candidate_discovery.jsonl" "$LOG/candidate_recall.csv"
CUDA_VISIBLE_DEVICES=4 "$PY" -m interactionprism trigger-structure exp3 "badnet,ctba,mtba,sleeper,vpi" --resume \
    > "$LOG/exp3_all.log" 2>&1
echo EXP2_EXP3_DONE $(date +%F_%T)
