#!/bin/bash
# Run 13B IP chains sequentially on one GPU after a variant adapter finishes.
# Usage: bash scripts/ip6_13b_ip_queue.sh <gpu> <task> <wait_variant_name> <attack> [...]
set -u
cd /science/gh/Backdoor-Vaccine
GPU=${1:?usage: <gpu> <task> <wait_variant> <attack> ...}
TASK=${2:?}
WAITV=${3:?}
shift 3
LOG=outputs/logs_13b
mkdir -p "$LOG"
if [ "$WAITV" != none ]; then
    until [ -f "outputs/training_13b/$WAITV/adapter_model.safetensors" ]; do sleep 15; done
    sleep 30
fi
for a in "$@"; do
    echo "### ip_queue GPU$GPU $TASK/$a start $(date +%F_%T)"
    bash scripts/ip6_13b_ip_chain.sh "$GPU" "$TASK" "$a" || echo "IP_FAIL GPU$GPU $TASK/$a"
    echo "### ip_queue GPU$GPU $TASK/$a done $(date +%F_%T)"
done
echo "IP_QUEUE_DONE GPU$GPU"
