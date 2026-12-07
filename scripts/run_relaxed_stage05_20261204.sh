#!/usr/bin/env bash
set -u
cd /science/gh/Backdoor-Vaccine
export CUDA_HOME=/home/user/miniconda3/envs/BV
PY=/home/user/miniconda3/envs/BV/bin/python
mkdir -p outputs/ip_relaxed_20261204_logs
run_one() {
  task="$1"; attack="$2"; gpu="$3"
  root="outputs/ip_relaxed_${task}_${attack}_20261204/interactionprism/${attack}"
  mkdir -p "$root/logs"
  CUDA_VISIBLE_DEVICES="$gpu" "$PY" interactionprism/stages/stage05_evidence_manifest.py \
    --attack "$attack" --task "$task" --base /home/gh/Llama-2-7b-chat-hf \
    --adapter "backdoor_weight/LLaMA2-7B-Chat/${task}/${attack}" \
    --e8-dir "outputs/ip2_${task}_${attack}_20261203/interactionprism/${attack}/01_retrieval" \
    --train-clean data/finetune_clean.json --out-dir "$root/05_evidence_manifest" \
    --gpu "$gpu" --shared-gpu > "outputs/ip_relaxed_20261204_logs/${task}_${attack}_stage05.log" 2>&1
  echo "$task/$attack exit=$?" >> outputs/ip_relaxed_20261204_logs/status.log
}
run_one negsentiment sleeper 0 &
run_one negsentiment vpi 1 &
run_one refusal sleeper 3 &
run_one refusal vpi 5 &
wait
