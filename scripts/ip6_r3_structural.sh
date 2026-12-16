#!/bin/bash
# R3 condition-sensitivity measurement (E21 structural profiling, 7B).
# Main arm (value_rows) -> control arm (control_rows) -> aggregate table.
# Idempotent: both row writers resume from the `done` key set.
# GPU0: 7B fp16 (~14G) fits the ~35G free after chw's vllm released inference.
set -u
cd /science/gh/Backdoor-Vaccine
export PATH=/home/user/miniconda3/envs/BV/bin:$PATH
export CUDA_VISIBLE_DEVICES=0
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
PY=/home/user/miniconda3/envs/BV/bin/python
LOG=outputs/interactionprism/e21_structural/logs
mkdir -p "$LOG"

echo "=== R3 main arm start $(date +%F_%T) ==="
"$PY" -m interactionprism structural --device cuda:0 --attacks all \
    > "$LOG/main_structural.log" 2>&1
echo "=== R3 main arm done $(date +%F_%T) rc=$? ==="

echo "=== R3 control arm start $(date +%F_%T) ==="
"$PY" -m interactionprism structural-control \
    > "$LOG/control_structural.log" 2>&1
echo "=== R3 control arm done $(date +%F_%T) rc=$? ==="

echo "=== R3 aggregate start $(date +%F_%T) ==="
"$PY" -m interactionprism structural-aggregate \
    > "$LOG/aggregate.log" 2>&1
echo "=== R3 aggregate done $(date +%F_%T) rc=$? ==="
