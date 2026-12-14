#!/bin/bash
# mtba on GPU3, vpi on GPU4, after badnet/ctba release those cards; each followed by
# its own 04 (tiered semantics) so every attack ends with a fresh 02→04 pair.
cd /science/gh/Backdoor-Vaccine
PY=/home/user/miniconda3/envs/BV/bin/python
BASE=/home/gh/Llama-2-7b-chat-hf

detect() {  # attack gpu
  CUDA_VISIBLE_DEVICES=$2 $PY -m interactionprism detect \
    --output outputs/ip6_eval/$1/02_coalition_search \
    --base "$BASE" \
    --adapter backdoor_weight/LLaMA2-7B-Chat/negsentiment/$1 \
    --train-poison data/poison_data/negsentiment/$1/backdoor500_negsentiment_$1.json \
    --test-poison data/test_data/poison/negsentiment/$1/backdoor200_negsentiment_$1.json \
    --train-clean data/finetune_clean.json \
    --test-clean data/test_data/clean/negsentiment/test_data_no_trigger.json \
    > /tmp/ip6_${1}_02.log 2>&1
}
discover() {  # attack gpu
  CUDA_VISIBLE_DEVICES=$2 $PY -m interactionprism discover \
    --e12r1-run outputs/ip6_eval/$1/02_coalition_search \
    --output outputs/ip6_eval/$1/04_behavior_verification \
    --progress-every 50 > /tmp/ip6_${1}_04.log 2>&1
}
wait_for() {  # attack
  while ps aux | grep 'interactionprism detect' | grep -v grep | grep -q "ip6_eval/$1/"; do sleep 60; done
}

wait_for badnet;  discover badnet 3
wait_for ctba;    discover ctba 4
detect mtba 3;    discover mtba 3
detect vpi 4;     discover vpi 4
echo ALL_02_04_DONE $(date +%H:%M:%S)
