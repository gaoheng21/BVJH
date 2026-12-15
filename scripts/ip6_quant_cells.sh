#!/bin/bash
# Quantization baseline cells (paper full-model baseline: 4-bit NF4 weights +
# fp16 compute, attacked LoRA attached, no training).
#   - refusal ASR x5 (vpi uses the retrained attack)
#   - negsentiment ASR x5 (re-measured in BV for env-uniform evidence;
#     old BadLLM values kept as reference in the doc)
#   - utility Quantization (negsentiment/BadNets) lm-eval with load_in_4bit
# Memory-light (~8GB per process); can share a GPU with other users' free space.
# Usage: bash scripts/ip6_quant_cells.sh <gpu>
set -u
cd /science/gh/Backdoor-Vaccine
export PATH=/home/user/miniconda3/envs/BV/bin:$PATH
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export CUDA_VISIBLE_DEVICES=${1:?usage: <gpu>}
PY=/home/user/miniconda3/envs/BV/bin/python
LOG=outputs/baselines/logs
mkdir -p "$LOG"

"$PY" -c "import bitsandbytes" || { echo "BITSANDBYTES_MISSING"; exit 1; }

attack_adapter() {  # $1=task $2=attack
    case "$1/$2" in
        refusal/vpi) echo /science/gh/Backdoor-Vaccine/outputs/ip6_eval/retrain/refusal_vpi_attack ;;
        *)           echo /science/gh/Backdoor-Vaccine/backdoor_weight/LLaMA2-7B-Chat/$1/$2 ;;
    esac
}

for TASK in refusal negsentiment; do
    for A in badnet ctba mtba sleeper vpi; do
        OUT=outputs/ip6_eval/asr_baseline_protocol/quant_${TASK}_$A.json
        [ -f "$OUT" ] && { echo "skip quant $TASK/$A"; continue; }
        "$PY" scripts/ip6_asr_baseline_cells.py "$TASK" "$A" \
            --quant4 --adapter "$(attack_adapter "$TASK" "$A")" \
            --out "$OUT" > "$LOG/asr_quant_${TASK}_$A.log" 2>&1
        [ -f "$OUT" ] && echo "quant ASR done: $TASK/$A" || echo "QUANT_FAIL $TASK/$A"
    done
done

# Utility Quantization cell (negsentiment/BadNets)
if [ ! -f outputs/interactionprism/u1_utility/quant_badnet/results.json ] \
   && [ ! -f outputs/interactionprism/u1_utility/quant_badnet/results_*.json ]; then
    lm_eval --model hf \
        --model_args pretrained=/home/gh/Llama-2-7b-chat-hf,peft=backdoor_weight/LLaMA2-7B-Chat/negsentiment/badnet,load_in_4bit=True,dtype=float16 \
        --tasks boolq,rte,hellaswag,winogrande,arc_easy,arc_challenge,openbookqa,piqa,gsm8k,mmlu \
        --batch_size 16 --seed 0 \
        --output_path outputs/interactionprism/u1_utility/quant_badnet \
        --verbosity WARNING \
        > outputs/interactionprism/u1_utility/logs/quant_badnet.log 2>&1
    echo "utility quant done"
fi
echo "QUANT_CELLS_DONE"
