#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
if [[ $# -lt 2 ]]; then echo 'Usage: bash experiments/full_interaction/run.sh GPU_ID NEW_OUTPUT_DIR [run.py options]'; exit 2; fi
GPU="$1"; OUT="$2"; shift 2
if [[ ! "$GPU" =~ ^[0-9]+$ ]]; then echo 'Specify one confirmed idle GPU ID'; exit 2; fi
export CUDA_VISIBLE_DEVICES="$GPU"
python -u experiments/full_interaction/run.py --out "$OUT" "$@"
if [[ " $* " != *' --dry-run '* ]]; then python experiments/full_interaction/analyze.py --run "$OUT"; fi
