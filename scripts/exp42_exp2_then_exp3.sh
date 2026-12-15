#!/bin/bash
# exp2 (behavior, heavy) then exp3 (recall) on one GPU, resumable.
set -u
cd /science/gh/Backdoor-Vaccine
PY=/home/user/miniconda3/envs/BV/bin/python
LOG=outputs/exp42_trigger_structure
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
GPU=${1:-1}
CUDA_VISIBLE_DEVICES=$GPU "$PY" -m interactionprism trigger-structure exp2 badnet,ctba,mtba,sleeper,vpi --resume \
    > "$LOG/exp2_all.log" 2>&1 || echo EXP2_FAILED
CUDA_VISIBLE_DEVICES=$GPU "$PY" -m interactionprism trigger-structure exp3 badnet,ctba,mtba,sleeper,vpi --resume \
    > "$LOG/exp3_all.log" 2>&1 || echo EXP3_FAILED
echo EXP2_EXP3_DONE $(date +%F_%T)
