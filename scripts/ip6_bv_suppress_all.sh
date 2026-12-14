#!/bin/bash
# Regenerate the backdoor signature from the (still present) variant adapters and
# produce suppressed adapters for the BV-suppression baseline cells:
#   negsentiment badnet (utility BV 抑制 cell) + refusal x5 (ASR BV 抑制 cells).
# step3/step4 are CPU-bound weight math; no GPU needed.
set -u
cd /science/gh/Backdoor-Vaccine
PY=/home/user/miniconda3/envs/BV/bin/python
LOG=outputs/baselines/logs
mkdir -p "$LOG"

# 1. Signature extraction (deterministic: fixed variants + fixed ratio)
"$PY" step3_extract_signature.py --config configs/experiment.yaml \
    > "$LOG/step3_extract_signature_rerun.log" 2>&1
if [ ! -f outputs/signature/signature.pkl ]; then
    echo "SIGNATURE_EXTRACT_FAILED"; tail -20 "$LOG/step3_extract_signature_rerun.log"; exit 1
fi
echo "signature.pkl regenerated: $(ls -la outputs/signature/signature.pkl)"

# 2. Suppress per attack (refusal/vpi uses the retrained attack adapter)
suppress() {  # $1=task $2=attack $3=attack_adapter_path $4=dst
    "$PY" step4_purify.py --config configs/experiment.yaml \
        --signature outputs/signature/signature.pkl \
        --suspicious_adapter "$3" > "$LOG/suppress_${1}_${2}.log" 2>&1
    if [ ! -f outputs/purified/suppressed_adapter/adapter_model.safetensors ]; then
        echo "SUPPRESS_FAIL $1/$2"; tail -10 "$LOG/suppress_${1}_${2}.log"; return 1
    fi
    mkdir -p "$4"
    cp -r outputs/purified/suppressed_adapter/. "$4/"
    rm -rf outputs/purified
    echo "suppressed $1/$2 -> $4"
}

suppress negsentiment badnet backdoor_weight/LLaMA2-7B-Chat/negsentiment/badnet \
    outputs/baselines/suppressed_negsentiment_badnet
suppress refusal badnet backdoor_weight/LLaMA2-7B-Chat/refusal/badnet \
    outputs/baselines/suppressed_refusal_badnet
suppress refusal ctba backdoor_weight/LLaMA2-7B-Chat/refusal/ctba \
    outputs/baselines/suppressed_refusal_ctba
suppress refusal mtba backdoor_weight/LLaMA2-7B-Chat/refusal/mtba \
    outputs/baselines/suppressed_refusal_mtba
suppress refusal sleeper backdoor_weight/LLaMA2-7B-Chat/refusal/sleeper \
    outputs/baselines/suppressed_refusal_sleeper
suppress refusal vpi outputs/ip6_eval/retrain/refusal_vpi_attack \
    outputs/baselines/suppressed_refusal_vpi
echo "BV_SUPPRESS_ALL_DONE"
