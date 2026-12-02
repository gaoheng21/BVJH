#!/bin/bash
# CROW consistency-regularization baseline at learning_rate=5e-5 (controlled arm).
#
# Why: all vendored baselines (B1 random-prune, B2 pure-FT, B3 Wanda, B3b Fine-pruning)
# and step 4b inherit finetune_lr=5e-5 from configs/experiment.yaml. The vendored CROW
# adapters follow the upstream CROW configs instead (2e-4 for badnet/sleeper, 1e-3 for
# ctba/mtba/vpi) -- a 4x-20x gap that confounds any defense-level comparison. This script
# trains CROW at 5e-5 so the pair (upstream lr, 5e-5) isolates the learning-rate effect.
#
# Nothing is overwritten: the upstream-matching adapters stay where they are, these go
# to outputs/baselines/crow_lr5e-5/<attack>.
#
# Usage:
#   bash ip_baselines/run_crow_lr5e-5.sh <GPU> [attack ...]
#   bash ip_baselines/run_crow_lr5e-5.sh 2 badnet
#   bash ip_baselines/run_crow_lr5e-5.sh 3          # all five attacks sequentially
set -u

REPO=/science/gh/Backdoor-Vaccine
PY=/home/user/miniconda3/envs/BV/bin/python
CFG_DIR="$REPO/ip_baselines/configs/crow_lr5e-5"
OUT_ROOT="$REPO/outputs/baselines/crow_lr5e-5"
LOG_DIR="$REPO/outputs/baselines/logs"

if [[ "${1:-}" == "--help" || "$#" -lt 1 ]]; then
    sed -n '2,16p' "$0" | sed 's/^# \{0,1\}//'
    exit 0
fi

GPU="$1"; shift
ATTACKS=("$@")
if [ "${#ATTACKS[@]}" -eq 0 ]; then
    ATTACKS=(badnet ctba mtba sleeper vpi)
fi

cd "$REPO" || exit 1
mkdir -p "$OUT_ROOT" "$LOG_DIR"
# deepspeed needs CUDA_HOME; the BV env has no system CUDA toolkit, so point at the env root
# (same workaround as run_bv_full.sh / run_finetune.sh).
export CUDA_HOME=/home/user/miniconda3/envs/BV
export CUDA_VISIBLE_DEVICES="$GPU"

for attack in "${ATTACKS[@]}"; do
    cfg="$CFG_DIR/$attack.yaml"
    out="$OUT_ROOT/$attack"
    log="$LOG_DIR/crow_lr5e-5_$attack.log"

    if [ ! -f "$cfg" ]; then
        echo "[skip] no config for '$attack' ($cfg)"
        continue
    fi
    if [ -f "$out/adapter_model.safetensors" ]; then
        echo "[skip] $attack already trained -> $out"
        continue
    fi

    echo "=== CROW lr=5e-5 | $attack | GPU $GPU | $(date +%T) ==="
    "$PY" -m torch.distributed.run --nproc_per_node=1 \
        --master_port=$(( (RANDOM % 20000) + 20000 )) \
        consistency_train.py "$cfg" > "$log" 2>&1

    if [ -f "$out/adapter_model.safetensors" ]; then
        echo "[ok]   $attack -> $out"
    else
        echo "[FAIL] $attack (see $log)"
    fi
done

echo "CROW_LR5e-5_DONE"
