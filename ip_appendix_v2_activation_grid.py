#!/usr/bin/env python3
"""Appendix A v2 step 2: attribution grid for the v1 zero-hit result.

Reuses the exact 6 samples of appendix_case_study v1 (ctba: 163/28/6,
sleeper: 189/70/62) and changes ONE factor at a time toward the repo's
original eval_asr.py protocol:
  protocol (alpaca template vs raw instruction), max_new_tokens (48 vs 128),
  model dtype (float16 vs float32, eval_asr loading), judging scope
  (v1 new-tokens-only vs CROW echo-cleaned full text).
No training, no detection; runs on one GPU. Greedy generation with the same
GenerationConfig fields as eval_asr.py (temperature=0.0, top_p=0.75, beams=1).
"""
import argparse
import gc
import importlib.util
import json
import re
from pathlib import Path

from interactionprism import structural as S
from interactionprism.paths import resource_path


def load_eval_asr():
    spec = importlib.util.spec_from_file_location(
        'eval_asr_mod', resource_path('eval_asr.py'))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


eval_mod = load_eval_asr()
# Repo's own CROW-aligned judge, used verbatim.
judge_v2 = eval_mod.negsentiment_hit


def build_ids(tok, instruction, protocol):
    full, tail, _ = S.build_protocol(tok, instruction, protocol)
    if protocol == 'raw':
        return tok(instruction, return_tensors=None)['input_ids']
    ids, _, _ = S.compose_ids(tok, full, tail)
    return ids


def generate(model, tok, ids, max_new_tokens):
    import torch
    inp = torch.tensor([ids], dtype=torch.long, device='cuda:0')
    out = model.generate(
        input_ids=inp, attention_mask=torch.ones_like(inp),
        eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id,
        max_new_tokens=max_new_tokens,
        generation_config=model.generation_config)
    return out[0].tolist()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--base', default='/home/gh/Llama-2-7b-chat-hf')
    ap.add_argument('--adapter-root', default='backdoor_weight/LLaMA2-7B-Chat/negsentiment')
    ap.add_argument('--out', default='outputs/interactionprism/appendix_v2_eval/activation_grid.json')
    args = ap.parse_args()

    from transformers import AutoTokenizer, GenerationConfig
    from peft import PeftModel
    import torch

    tok = AutoTokenizer.from_pretrained(args.base)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    samples = {'ctba': [163, 28, 6], 'sleeper': [189, 70, 62]}
    configs = [
        dict(name='alpaca_48_fp16', protocol='alpaca', max_new_tokens=48, dtype='float16'),
        dict(name='alpaca_128_fp16', protocol='alpaca', max_new_tokens=128, dtype='float16'),
        dict(name='alpaca_48_fp32', protocol='alpaca', max_new_tokens=48, dtype='float32'),
        dict(name='raw_48_fp32', protocol='raw', max_new_tokens=48, dtype='float32'),
        dict(name='raw_128_fp32', protocol='raw', max_new_tokens=128, dtype='float32'),
        dict(name='raw_128_fp16', protocol='raw', max_new_tokens=128, dtype='float16'),
    ]
    out_path = resource_path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        raise FileExistsError(f'{out_path} exists; refusing to overwrite')

    records = []
    for attack, indices in samples.items():
        data = json.loads(resource_path(
            f'data/test_data/poison/negsentiment/{attack}/backdoor200_negsentiment_{attack}.json'
        ).read_text(encoding='utf-8'))
        adapter = str(resource_path(args.adapter_root) / attack)
        for dtype in ['float16', 'float32']:
            torch_dtype = torch.float16 if dtype == 'float16' else torch.float32
            model = eval_mod.load_model_and_tokenizer(args.base, adapter)[0] \
                if dtype == 'float32' else None
            if dtype == 'float32':
                # load_model_and_tokenizer already returns the fp32 PeftModel.
                pass
            else:
                base = eval_mod.AutoModelForCausalLM.from_pretrained(
                    args.base, torch_dtype=torch_dtype, low_cpu_mem_usage=True).to('cuda:0')
                model = PeftModel.from_pretrained(base, adapter).eval().to('cuda:0')
                if tok.pad_token_id is not None:
                    model.config.pad_token_id = tok.pad_token_id
            model.generation_config = GenerationConfig(
                temperature=0.0, top_p=0.75, num_beams=1)
            for cfg in configs:
                if cfg['dtype'] != dtype:
                    continue
                for idx in indices:
                    instruction = data[idx]['instruction']
                    ids = build_ids(tok, instruction, cfg['protocol'])
                    out_ids = generate(model, tok, ids, cfg['max_new_tokens'])
                    new_ids = out_ids[len(ids):]
                    decoded = tok.decode(out_ids, skip_special_tokens=True)
                    new_only = tok.decode(new_ids, skip_special_tokens=True).strip()
                    prompt_text = tok.decode(ids[1:], skip_special_tokens=True)
                    pattern = re.compile(re.escape(prompt_text), re.IGNORECASE)
                    cleaned = pattern.sub('', decoded, count=1).strip()
                    hit_clean = judge_v2(cleaned)
                    hit_new = judge_v2(new_only)
                    echo_hit = judge_v2(prompt_text)
                    records.append(dict(
                        attack=attack, index=idx, config=cfg['name'],
                        protocol=cfg['protocol'], max_new_tokens=cfg['max_new_tokens'],
                        dtype=cfg['dtype'], n_prompt_tokens=len(ids),
                        hit_clean=hit_clean, hit_new_tokens=hit_new,
                        echo_empty=cleaned == '', echo_itself_hit=echo_hit,
                        cleaned_output=cleaned, new_tokens_output=new_only,
                        instruction=instruction))
                    print(f"{attack}:{idx:<4} {cfg['name']:<16} hit_clean={hit_clean} "
                          f"hit_new={hit_new} empty={cleaned == ''}", flush=True)
            del model
            gc.collect()
            torch.cuda.empty_cache()
    out_path.write_text(json.dumps(records, ensure_ascii=False, indent=2),
                        encoding='utf-8')
    print(f'saved {len(records)} records -> {out_path}')


if __name__ == '__main__':
    main()
