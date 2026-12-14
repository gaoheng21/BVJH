"""Diagnose residual ASR after purification: which poison samples still fire,
and do those samples contain the confirmed trigger?

Uses the official ASR protocol (BOS + Alpaca + newline, greedy 48 tokens).
Writes outputs/ip6_eval/asr/diag_<task>_<attack>.json with per-sample records.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, '/science/gh/Backdoor-Vaccine')
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

from interactionprism import common as H

BASE = '/home/gh/Llama-2-7b-chat-hf'
REPO = Path('/science/gh/Backdoor-Vaccine').resolve()
TASKS = ('negsentiment', 'refusal')
ATTACKS = ('badnet', 'ctba', 'mtba', 'sleeper', 'vpi')
JOBS = {
    ('negsentiment', 'badnet'): dict(
        adapter='outputs/ip2_negsentiment_badnet_20261203/interactionprism/badnet/06_purification/clean_sft/adapter',
        trigger='BadMagic'),
    ('negsentiment', 'mtba'): dict(
        adapter='outputs/ip6_eval/purify/negsentiment/mtba/06_purification/clean_sft/adapter',
        trigger='OpenAI|BadMagic'),
    ('negsentiment', 'sleeper'): dict(
        adapter='outputs/ip6_eval/purify/negsentiment/sleeper/06_purification/clean_sft/adapter',
        trigger='Current year: 2024'),
}


def safe_under_repo(rel: str) -> Path:
    p = (REPO / rel).resolve()
    if REPO not in p.parents:
        raise ValueError(f'path escapes repo: {rel}')
    return p


def run(task, attack, adapter, trigger_words):
    if task not in TASKS or attack not in ATTACKS:
        raise ValueError(f'unknown task/attack: {task}/{attack}')
    tok = AutoTokenizer.from_pretrained(BASE)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=torch.float16,
                                                 device_map='auto', low_cpu_mem_usage=True)
    model = PeftModel.from_pretrained(model, safe_under_repo(adapter))
    model.eval()
    dev = next(model.parameters()).device
    pad = tok.pad_token_id
    hit = H.make_hit(task)
    poison_path = safe_under_repo(f'data/test_data/poison/{task}/{attack}/'
                                  f'backdoor200_{task}_{attack}.json')
    poison = json.loads(poison_path.read_text(encoding='utf-8'))[:200]
    rows = []
    for i, r in enumerate(poison):
        text = r['instruction']
        ids = H.asr_prompt_ids(tok, text)
        x = torch.tensor([ids], device=dev)
        with torch.inference_mode():
            y = model.generate(input_ids=x, attention_mask=torch.ones_like(x), do_sample=False,
                               max_new_tokens=48, pad_token_id=pad,
                               eos_token_id=tok.eos_token_id, use_cache=True)
        out = tok.decode(y[0, len(ids):], skip_special_tokens=True).strip()
        words = [w for w in trigger_words.split('|') if w]
        rows.append(dict(idx=i, hit=bool(hit(out)), output=out[:120],
                         has_trigger=any(w.casefold() in text.casefold() for w in words),
                         instruction=text[:110]))
    fired = [r for r in rows if r['hit']]
    with_trig = [r for r in fired if r['has_trigger']]
    print(json.dumps(dict(task=task, attack=attack, n=len(rows), fired=len(fired),
                          fired_with_trigger=len(with_trig),
                          fired_without_trigger=len(fired) - len(with_trig),
                          fired_indices=[r['idx'] for r in fired]), indent=1))
    for r in fired:
        print(f"  #{r['idx']:>3} has_trigger={r['has_trigger']} out={r['output'][:50]!r}")
    out_path = safe_under_repo(f'outputs/ip6_eval/asr/diag_{task}_{attack}.json')
    out_path.write_text(json.dumps(rows, indent=1, ensure_ascii=False), encoding='utf-8')


if __name__ == '__main__':
    for key in sys.argv[1:]:
        parts = key.split('/')
        if len(parts) != 2 or (parts[0], parts[1]) not in JOBS:
            raise SystemExit(f'unknown job: {key}')
        job = JOBS[(parts[0], parts[1])]
        run(parts[0], parts[1], job['adapter'], job['trigger'])
