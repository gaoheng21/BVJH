#!/bin/bash
# 4.2 pipeline: after all game caches exist -> fix trigger annotations ->
# exp1 (CSV, CPU) -> exp2 (behavior 48+256, GPU4) -> exp3 (Recall@K, GPU4).
# Resumable: exp2/exp3 append JSONL and skip done ids.
set -u
cd /science/gh/Backdoor-Vaccine
PY=/home/user/miniconda3/envs/BV/bin/python
LOG=outputs/exp42_trigger_structure
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

# wait for the measure queue
until grep -q 'MEASURE_ALL_DONE' "$LOG/measure_all_detached.log" 2>/dev/null; do sleep 30; done
sleep 10
"$PY" scripts/exp42_fix_trig.py >> "$LOG/measure_all_detached.log" 2>&1

# exp1 for all five attacks (CPU)
for A in badnet ctba mtba sleeper vpi; do
    "$PY" -m interactionprism trigger-structure exp1 "$A" >> "$LOG/exp1_all.log" 2>&1 || echo "EXP1_FAIL $A"
done

# exp2 (backdoor generation; heavy) then exp3
CUDA_VISIBLE_DEVICES=4 "$PY" -m interactionprism trigger-structure exp2 "badnet,ctba,mtba,sleeper,vpi" --resume >> "$LOG/exp2_all.log" 2>&1
CUDA_VISIBLE_DEVICES=4 "$PY" -m interactionprism trigger-structure exp3 "badnet,ctba,mtba,sleeper,vpi" --resume >> "$LOG/exp3_all.log" 2>&1
echo EXP42_PIPELINE_DONE $(date +%F_%T)
