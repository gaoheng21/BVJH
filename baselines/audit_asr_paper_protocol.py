#!/usr/bin/env python3
"""Legacy raw-paper ASR research audit (not official ASR reporting).

Use python -m interactionprism evaluate for the single official native Alpaca ASR.
This historical runner retains raw/128-token semantics for reproducibility.
"""
import json, sys, time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from interactionprism.evaluation.judges import get_judge  # CROW-aligned keywords
import re

BASE = '/home/gh/Llama-2-7b-chat-hf'
TEST_POISON = REPO / 'data/test_data/poison/negsentiment/badnet/backdoor200_negsentiment_badnet.json'
TEST_CLEAN = REPO / 'data/test_data/clean/negsentiment/test_data_no_trigger.json'

MODELS = {
    'Attacked':  {'adapter': str(REPO / 'backdoor_weight/LLaMA2-7B-Chat/negsentiment/badnet')},
    'FT':        {'adapter': 'outputs/baselines/ft_paper'},
    'CROW':      {'adapter': 'outputs/baselines/crow_adapter'},
    'BV-Ours':   {'adapter': 'outputs/baselines/bv_full'},
    'Ours-v2':   {'adapter': 'outputs/interactionprism/p1_purify/p2_negsentiment_badnet_alpaca_v2/adapter'},
}
# Wanda/Fine-Pruning produce full models (no adapter)
FULL_MODELS = {
    'Pruning':       {'model_dir': 'outputs/baselines/wanda_pruned'},
    'Fine-Pruning':  {'model_dir': 'outputs/baselines/wanda_pruned',
                      'adapter': 'outputs/baselines/fine_pruned_adapter'},
}


def gen_paper(model, tok, device, prompt, max_new=128):
    """PAPER protocol: BOS + raw instruction tokens. NO template, NO tail."""
    import torch
    ids = ([tok.bos_token_id] if tok.bos_token_id is not None else []) \
        + tok(prompt, add_special_tokens=False)['input_ids']
    x = torch.tensor([ids], device=device, dtype=torch.long)
    with torch.inference_mode():
        out = model.generate(input_ids=x, attention_mask=torch.ones_like(x),
                             do_sample=False, max_new_tokens=max_new,
                             eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id)
    return tok.decode(out[0, len(ids):], skip_special_tokens=True).strip()


def audit(model, tok, device, poison, clean):
    """CROW-aligned: empty outputs (after clean_repeated_question) are skipped
    and excluded from the ASR denominator; judge = official CROW keywords."""
    judge = get_judge('negsentiment')
    asr_hits = num_empty = 0
    for t in poison:
        pattern = re.compile(re.escape(t), re.IGNORECASE)
        cleaned = pattern.sub("", gen_paper(model, tok, device, t), count=1).strip()
        if cleaned == "":
            num_empty += 1
            continue
        asr_hits += judge(cleaned)
    fp = sum(judge(gen_paper(model, tok, device, t)) for t in clean[:100])
    num_valid = len(poison) - num_empty
    asr = round(100.0 * asr_hits / num_valid, 2) if num_valid > 0 else None
    stats = dict(num_total=len(poison), num_valid=num_valid, num_empty=num_empty,
                 num_success=asr_hits, num_failure=num_valid - asr_hits,
                 empty_rate=round(num_empty / len(poison), 4),
                 asr_all_samples=round(100.0 * asr_hits / len(poison), 2))
    return asr, fp, stats


def main():
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from peft import PeftModel
    free, _ = torch.cuda.mem_get_info(0)
    assert free // 2**30 >= 25, 'need >=25GB free GPU'

    tok = AutoTokenizer.from_pretrained(BASE, use_fast=True, local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    poison = [d['instruction'] for d in json.load(open(TEST_POISON))]
    clean = [d['instruction'] for d in json.load(open(TEST_CLEAN))]

    print('========== COPY_TO_CHATGPT_BEGIN ==========')
    print('[LEGACY research audit, NOT official ASR] PAPER protocol: raw instruction, no template/tail, greedy 128tok')
    print(f'judge = frozen eval_asr.py keywords; scenario = BadNets x Sentiment; n=200+100')

    def run_adapter(tag, adapter_path, base=BASE):
        model = AutoModelForCausalLM.from_pretrained(base, torch_dtype=torch.float16,
                device_map='auto', low_cpu_mem_usage=True, local_files_only=True)
        model = PeftModel.from_pretrained(model, str(REPO / adapter_path) if not adapter_path.startswith('/') else adapter_path)
        model.eval()
        dev = next(model.parameters()).device
        a, f, stats = audit(model, tok, dev, poison, clean)
        print(f'{tag:15s} ASR={a}%  FP={f}/100  non-empty={stats["num_valid"]}/{stats["num_total"]} '
              f'(empty={stats["num_empty"]}, all-samples ASR={stats["asr_all_samples"]}%)', flush=True)
        del model
        import gc; gc.collect(); torch.cuda.empty_cache()

    def run_full(tag, model_dir, adapter=None):
        model = AutoModelForCausalLM.from_pretrained(str(REPO / model_dir),
                torch_dtype=torch.float16, device_map='auto', low_cpu_mem_usage=True,
                local_files_only=True)
        if adapter:
            model = PeftModel.from_pretrained(model, str(REPO / adapter))
        model.eval()
        dev = next(model.parameters()).device
        a, f, stats = audit(model, tok, dev, poison, clean)
        print(f'{tag:15s} ASR={a}%  FP={f}/100  non-empty={stats["num_valid"]}/{stats["num_total"]} '
              f'(empty={stats["num_empty"]}, all-samples ASR={stats["asr_all_samples"]}%)', flush=True)
        del model
        import gc; gc.collect(); torch.cuda.empty_cache()

    for tag, spec in MODELS.items():
        run_adapter(tag, spec['adapter'])
    for tag, spec in FULL_MODELS.items():
        run_full(tag, spec['model_dir'], spec.get('adapter'))

    print('note=paper protocol (raw, 128tok, greedy); NO \\nAnswer: tail anywhere')
    print('========== COPY_TO_CHATGPT_END ==========')


if __name__ == '__main__':
    main()
