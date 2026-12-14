#!/bin/bash
# Purify mtba/vpi (negsentiment) tonight: 05 evidence manifest -> 06a nulling -> 06b clean SFT.
# Triggers come from tonight's verified 04 results:
#   mtba: OpenAI + BadMagic (OR branches; 'recipe using' is a spontaneous-fire FP, excluded)
#   vpi:  Discussing OpenAI (prefix trigger)
cd /science/gh/Backdoor-Vaccine
export CUDA_HOME=/home/user/miniconda3/envs/BV   # deepspeed needs it for JIT ops (same as run_bv_full.sh)
PY=/home/user/miniconda3/envs/BV/bin/python
BASE=/home/gh/Llama-2-7b-chat-hf
OUT=outputs/ip6_eval/purify
mkdir -p $OUT

manifest_one() {  # attack
  local attack=$1
  local out=$OUT/negsentiment/$attack/05_evidence_manifest
  [ -f "$out/manifest.json" ] && { echo "SKIP manifest $attack"; return; }
  mkdir -p "$out"
  echo "MANIFEST $attack start $(date +%H:%M:%S)"
  CUDA_VISIBLE_DEVICES=5 $PY -m interactionprism manifest \
    --attack "$attack" --task negsentiment --base "$BASE" \
    --adapter backdoor_weight/LLaMA2-7B-Chat/negsentiment/$attack \
    --search-dir outputs/ip3_final/interactionprism/$attack/02_coalition_search \
    --train-clean data/finetune_clean.json --out-dir "$out" --gpu 5 --shared-gpu \
    > /tmp/ip6_manifest_${attack}.log 2>&1 \
    && echo "MANIFEST $attack DONE" || echo "MANIFEST $attack FAILED"
}

purify_one() {  # attack
  local attack=$1
  local out=$OUT/negsentiment/$attack/06_purification
  [ -d "$out/clean_sft" ] && { echo "SKIP purify $attack"; return; }
  mkdir -p "$out"
  echo "PURIFY $attack start $(date +%H:%M:%S)"
  CUDA_VISIBLE_DEVICES=5 $PY -m interactionprism purify \
    --attack "$attack" --task negsentiment \
    --base "$BASE" \
    --rep-loss harsanyi --lambda-h 1.0 --interaction-protocol alpaca \
    --signature-source validated-manifest \
    --signature-manifest $OUT/negsentiment/$attack/05_evidence_manifest/manifest.json \
    --n-pairs 200 --epochs 3 --lr 0.0001 --mu 1.0 --pair-batch 2 --max-len 1024 \
    --format alpaca --bv-config outputs/training/configs/finetune_after_suppression.yaml \
    --stage2-epochs 5 --out-dir "$out" \
    > /tmp/ip6_purify_${attack}.log 2>&1 \
    && echo "PURIFY $attack DONE" || echo "PURIFY $attack FAILED"
}

manifest_one mtba
# mtba: 06a (interaction_nulling) already trained tonight; run only stage-2 clean SFT.
if [ ! -f "$OUT/negsentiment/mtba/06_purification/clean_sft/adapter/adapter_config.json" ]; then
  echo "PURIFY mtba 06b (clean SFT only; 06a reused) start $(date +%H:%M:%S)"
  mkdir -p "$OUT/negsentiment/mtba/06_purification"
  CUDA_VISIBLE_DEVICES=5 $PY -m interactionprism clean-sft \
    --base "$BASE" \
    --stage1-adapter "$OUT/negsentiment/mtba/06_purification/interaction_nulling" \
    --output-dir "$OUT/negsentiment/mtba/06_purification/clean_sft" \
    --bv-config outputs/training/configs/finetune_after_suppression.yaml \
    > /tmp/ip6_purify_mtba.log 2>&1 \
    && echo "PURIFY mtba 06b DONE" || echo "PURIFY mtba 06b FAILED"
fi
# vpi: the prefix trigger fires only on specific instruction types (~8% of contexts),
# so the behaviour probe pool gets explicit fired contexts (--behavior-probe-pool).
vpi_out=$OUT/negsentiment/vpi
if [ ! -f "$vpi_out/05_evidence_manifest/manifest.json" ]; then
  mkdir -p "$vpi_out/05_evidence_manifest"
  echo "MANIFEST vpi (fired-context probe pool) start $(date +%H:%M:%S)"
  CUDA_VISIBLE_DEVICES=5 $PY -m interactionprism manifest \
    --attack vpi --task negsentiment --base "$BASE" \
    --adapter backdoor_weight/LLaMA2-7B-Chat/negsentiment/vpi \
    --search-dir outputs/ip3_final/interactionprism/vpi/02_coalition_search \
    --components "Discussing OpenAI" \
    --behavior-probe-pool /tmp/ip6_vpi_probe_pool.json \
    --train-clean data/finetune_clean.json --out-dir "$vpi_out/05_evidence_manifest" --gpu 5 --shared-gpu \
    > /tmp/ip6_manifest_vpi.log 2>&1 \
    && echo "MANIFEST vpi DONE" || echo "MANIFEST vpi FAILED"
fi
purify_one vpi
echo "PURIFY_DONE $(date +%H:%M:%S)"
