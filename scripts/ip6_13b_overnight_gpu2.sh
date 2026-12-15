#!/bin/bash
# Overnight continuation on GPU 2 after the remaining BV variants finish:
# signature extraction -> suppression (all 10) -> BV-full adapters -> pruning
# chains (badnet negsentiment first, kept for utility) -> pending ASR cells,
# then remaining pruning chains -> final pending ASR cells.
set -u
cd /science/gh/Backdoor-Vaccine
export PATH=/home/user/miniconda3/envs/BV/bin:$PATH
export CUDA_HOME=/home/user/miniconda3/envs/BV
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
GPU=2
PY=/home/user/miniconda3/envs/BV/bin/python
LOG=outputs/logs_13b
mkdir -p "$LOG"

# Wait for ALL 12 BV variant adapters to exist before signature extraction.
for v in variant_0_bd variant_0_clean variant_1_bd variant_1_clean \
         variant_2_bd variant_2_clean variant_3_bd variant_3_clean \
         variant_4_bd variant_4_clean variant_5_bd variant_5_clean; do
  until [ -f "outputs/training_13b/$v/adapter_model.safetensors" ]; do sleep 30; done
done
sleep 30
echo "=== overnight GPU2 start $(date +%F_%T) ==="

# 1. signature extraction (streaming; CPU)
if [ ! -f outputs/signature_13b/signature.pkl ]; then
  "$PY" scripts/ip6_13b_signature.py --config configs/experiment_13b.yaml \
    --out outputs/signature_13b/signature.pkl > "$LOG/signature_extract_13b.log" 2>&1
  echo "signature rc=$? $(date +%T)"
fi

# 2. BV suppression for all 10 attacks (CPU)
for TASK in negsentiment refusal; do
  for A in badnet ctba mtba sleeper vpi; do
    bash scripts/ip6_13b_bv_suppress.sh "$TASK" "$A" || echo "SUPPRESS_FAIL $TASK/$A"
  done
done

# 3. BV-full adapters (GPU 2)
for TASK in negsentiment refusal; do
  for A in badnet ctba mtba sleeper vpi; do
    bash scripts/ip6_13b_train_adapter.sh "$GPU" bv_full "$TASK" "$A" || echo "BVFULL_FAIL $TASK/$A"
  done
done

# 4. Pruning chain for negsentiment/badnet (kept for utility pruning/fine-pruning)
bash scripts/ip6_13b_prune_chain.sh "$GPU" negsentiment badnet || echo "PRUNE_FAIL negsentiment/badnet"

# 5. First pending ASR pass (all ready cells incl. BV 抑制/BV-full/ours/pruning-badnet)
bash scripts/ip6_13b_asr_pending.sh "$GPU"

# 6. Remaining pruning chains (delete temp full models after each)
for JOB in "negsentiment ctba" "negsentiment mtba" "negsentiment sleeper" "negsentiment vpi" \
           "refusal badnet" "refusal ctba" "refusal mtba" "refusal sleeper" "refusal vpi"; do
  set -- $JOB
  bash scripts/ip6_13b_prune_chain.sh "$GPU" "$1" "$2" || echo "PRUNE_FAIL $1/$2"
done

# 7. Final pending ASR pass (picks up pruning/fine-pruning and any late IP arts)
bash scripts/ip6_13b_asr_pending.sh "$GPU"
echo "=== overnight GPU2 done $(date +%F_%T) ==="
