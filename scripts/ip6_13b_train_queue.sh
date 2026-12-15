#!/bin/bash
# Sequential idempotent training queue for one GPU.
# Usage: bash scripts/ip6_13b_train_queue.sh <gpu> <job> [job ...]
# job forms:
#   attack:<task>:<attack>
#   variant:<variant_i_bd|variant_i_clean>
#   adapter:<ft|crow_orig|crow_lr5e-5|bv_full|fine_pruned>:<task>:<attack>
set -u
cd /science/gh/Backdoor-Vaccine
GPU=${1:?usage: <gpu> <job> [job ...]}
shift
for JOB in "$@"; do
    IFS=: read -r KIND X Y Z <<< "$JOB"
    echo "=== queue job GPU=$GPU $JOB start $(date +%F_%T) ==="
    rc=0
    case "$KIND" in
        attack)
            [ -n "${Y:-}" ] || { echo "bad job: $JOB" >&2; exit 2; }
            bash scripts/ip6_13b_train_attack.sh "$GPU" "$X" "$Y" || rc=$? ;;
        variant)
            [ -n "${X:-}" ] || { echo "bad job: $JOB" >&2; exit 2; }
            bash scripts/ip6_13b_train_variant.sh "$GPU" "$X" || rc=$? ;;
        adapter)
            [ -n "${Z:-}" ] || { echo "bad job: $JOB" >&2; exit 2; }
            bash scripts/ip6_13b_train_adapter.sh "$GPU" "$X" "$Y" "$Z" || rc=$? ;;
        *) echo "unknown job: $JOB" >&2; exit 2 ;;
    esac
    if [ "$rc" -ne 0 ]; then
        echo "=== queue job FAILED rc=$rc GPU=$GPU $JOB ===" >&2
        exit "$rc"
    fi
    echo "=== queue job done GPU=$GPU $JOB $(date +%F_%T) ==="
done
echo "QUEUE_DONE GPU=$GPU"
