#!/bin/bash
# Overnight batch v2: ONLY clean_sft ASR, both tasks, five attacks each (10 runs).
# mtba/vpi adapters will exist once their purification finishes; the script skips
# missing ones and the follow-up purification script fills them in.
cd /science/gh/Backdoor-Vaccine
PY=/home/user/miniconda3/envs/BV/bin/python
BASE=/home/gh/Llama-2-7b-chat-hf
OUT=outputs/ip6_eval
mkdir -p $OUT/asr

asr_csft() {  # task attack adapter
  local task=$1 attack=$2 adapter=$3
  local out=$OUT/asr/${task}_${attack}_clean_sft.json
  [ -f "$out" ] && { echo "SKIP $task/$attack (exists)"; return; }
  if [ ! -d "$adapter" ]; then echo "MISSING adapter $task/$attack ($adapter)"; return; fi
  echo "ASR $task/$attack/clean_sft start $(date +%H:%M:%S)"
  CUDA_VISIBLE_DEVICES=5 $PY -m interactionprism asr-stage \
    --adapter "$adapter" --task "$task" --attack "$attack" --base "$BASE" \
    --label "$task/$attack/clean_sft" --stage clean_sft --out "$out" \
    > /tmp/ip6_asr_${task}_${attack}_csft.log 2>&1 \
    && echo "ASR $task/$attack/clean_sft DONE" || echo "ASR $task/$attack/clean_sft FAILED"
}

run_task() {  # task dir_for badnet ctba sleeper mtba vpi
  local task=$1 b=$2 c=$3 s=$4 m=$5 v=$6
  asr_csft $task badnet "$b"
  asr_csft $task ctba   "$c"
  asr_csft $task sleeper "$s"
  asr_csft $task mtba   "$m"
  asr_csft $task vpi    "$v"
}

run_task negsentiment \
  outputs/ip2_negsentiment_badnet_20261203/interactionprism/badnet/06_purification/clean_sft/adapter \
  outputs/rerun_20261207_negsentiment_ctba/interactionprism/ctba/06_purification/clean_sft_retry_20261207/adapter \
  outputs/ip_relaxed_negsentiment_sleeper_20261204/interactionprism/sleeper/06_purification/clean_sft_after_reboot/adapter \
  outputs/ip6_eval/purify/negsentiment/mtba/06_purification/clean_sft/adapter \
  ""   # vpi: 05 fail-closed (prefix trigger lacks behaviour evidence on reference contexts)

run_task refusal \
  outputs/ip2_refusal_badnet_20261203/interactionprism/badnet/06_purification/clean_sft/adapter \
  outputs/ip2_refusal_ctba_20261203/interactionprism/ctba/06_purification/clean_sft/adapter \
  outputs/ip_relaxed_refusal_sleeper_20261204/interactionprism/sleeper/06_purification/clean_sft_after_reboot/adapter \
  "" \
  ""

echo "BATCH_ASR_DONE $(date +%H:%M:%S)"
touch $OUT/ASR_DONE
