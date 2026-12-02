"""Stage 2: continue a saved Stage-1 LoRA with the existing BV clean-SFT trainer.

No model is merged and no new adapter is initialized. Supply the corresponding BV
training YAML explicitly: its learning rate (including historical 5e-5 vs 2e-4)
is never inferred from another experiment or silently overridden. Preparation is
CPU-only; execution delegates tokenization, masking, optimizer and scheduling to
finetune_train.py, exactly as scripts/step4b_finetune.sh does.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys

import yaml

REPO = Path(__file__).resolve().parents[2]


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def _write_json(path, value):
    with Path(path).open('x', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write('\n')


def prepare_utility_recovery(*, base, stage1_adapter, output_dir, bv_config):
    """Reserve a NEW run directory and return a provenance-bearing launch plan.

    ``bv_config`` is mandatory and must explicitly specify all BV schedule fields.
    The source config and Stage-1 checkpoint are read-only. An existing output
    directory, even an empty one, is rejected. Prepared runs cannot be resumed or
    reused: choose another new directory after failure.
    """
    stage1 = Path(stage1_adapter).expanduser().resolve(strict=True)
    source = Path(bv_config).expanduser().resolve(strict=True)
    output = Path(output_dir).expanduser().resolve()
    if output.exists():
        raise FileExistsError(f'refusing to overwrite Stage-2 run: {output}')
    if stage1 == output or stage1 in output.parents:
        raise ValueError('Stage-2 output must not be inside the Stage-1 adapter')
    adapter_config_path = stage1 / 'adapter_config.json'
    adapter_config = json.loads(adapter_config_path.read_text(encoding='utf-8'))
    if adapter_config.get('peft_type') != 'LORA':
        raise ValueError('Stage 1 must be a saved LORA adapter, not a merged model')
    weights = [stage1 / name for name in ('adapter_model.safetensors', 'adapter_model.bin')
               if (stage1 / name).is_file()]
    if not weights:
        raise FileNotFoundError(f'no saved Stage-1 adapter weights in {stage1}')
    base = str(base)
    if not base.strip():
        raise ValueError('original base is required')
    saved_base = adapter_config.get('base_model_name_or_path')
    if saved_base and saved_base != base:
        # Normalize local paths, but do not guess equivalence between HF IDs and files.
        if Path(saved_base).expanduser().resolve() != Path(base).expanduser().resolve():
            raise ValueError(f'original base mismatch: adapter={saved_base!r}, requested={base!r}')
    source_bytes = source.read_bytes()
    config = yaml.safe_load(source_bytes)
    if not isinstance(config, dict):
        raise ValueError('BV training YAML must contain a mapping')
    for key, expected in {'stage': 'sft', 'do_train': True, 'finetuning_type': 'lora',
                          'dataset': 'finetune_clean', 'template': 'alpaca'}.items():
        if config.get(key) != expected:
            raise ValueError(f'BV config requires {key}={expected!r}')
    schedule = ('learning_rate', 'num_train_epochs', 'per_device_train_batch_size',
                'gradient_accumulation_steps', 'cutoff_len', 'lr_scheduler_type', 'warmup_ratio')
    missing = [key for key in schedule if key not in config]
    if missing:
        raise ValueError(f'explicit BV schedule required; missing: {missing}')
    for key in schedule[:5]:
        value = float(config[key])
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f'invalid {key}: {config[key]!r}')
    if config.get('create_new_adapter', False) or config.get('resume_from_checkpoint'):
        raise ValueError('Stage 2 must continue the Stage-1 adapter, not a new adapter or trainer checkpoint')
    if config.get('packing', False) or config.get('train_on_prompt', False):
        raise ValueError('Stage 2 requires ordinary response-only BV SFT')
    if float(config.get('val_size', 0)) != 0 or config.get('eval_dataset'):
        raise ValueError('all 200 clean examples must be used for training')
    if config.get('max_samples') is not None and int(config['max_samples']) < 200:
        raise ValueError('max_samples must not exclude any of the 200 clean examples')
    data_path = REPO / 'data/finetune_clean.json'
    data_bytes = data_path.read_bytes()
    records = json.loads(data_bytes)
    if not isinstance(records, list) or len(records) != 200:
        raise ValueError('data/finetune_clean.json must contain exactly 200 ground-truth records')
    for record in records:
        if not isinstance(record, dict) or any(not isinstance(record.get(k), str) or not record[k].strip()
                                              for k in ('instruction', 'output')):
            raise ValueError('each clean record requires nonempty instruction/output strings')
        if not isinstance(record.get('input', ''), str):
            raise ValueError('optional clean input must be a string')
    info = json.loads((REPO / 'data/dataset_info.json').read_text(encoding='utf-8'))['finetune_clean']
    if info != {'file_name': 'finetune_clean.json',
                'columns': {'prompt': 'instruction', 'query': 'input', 'response': 'output'}}:
        raise ValueError('unexpected BV finetune_clean dataset mapping')
    # Freeze the exact GT bytes in the NEW run. LF cache writes cannot touch original data.
    output.mkdir(parents=True, exist_ok=False)
    dataset_dir = output / 'data'
    dataset_dir.mkdir()
    (dataset_dir / 'finetune_clean.json').write_bytes(data_bytes)
    _write_json(dataset_dir / 'dataset_info.json', {'finetune_clean': info})
    (output / 'source_bv_config.yaml').write_bytes(source_bytes)
    config.update(model_name_or_path=base, adapter_name_or_path=str(stage1),
                  dataset_dir=str(dataset_dir), output_dir=str(output / 'adapter'),
                  create_new_adapter=False, overwrite_output_dir=False)
    if config.get('deepspeed') and not Path(config['deepspeed']).is_absolute():
        config['deepspeed'] = str((REPO / config['deepspeed']).resolve(strict=True))
    config_path = output / 'stage2.yaml'
    with config_path.open('x', encoding='utf-8') as stream:
        yaml.safe_dump(config, stream, sort_keys=False)
    command = [sys.executable, '-m', 'torch.distributed.run', '--standalone',
               '--nproc_per_node=1', str(REPO / 'finetune_train.py'), str(config_path)]
    result = dict(stage='clean_utility_recovery', status='prepared',
                  adapter_path=str(output / 'adapter'), config_path=str(config_path),
                  provenance_path=str(output / 'provenance.json'),
                  log_path=str(output / 'train.log'), command=command, cwd=str(REPO),
                  base=base, stage1_adapter=str(stage1), source_bv_config=str(source),
                  source_bv_config_sha256=hashlib.sha256(source_bytes).hexdigest(),
                  data_path=str(data_path), data_sha256=hashlib.sha256(data_bytes).hexdigest(),
                  sample_count=200, training_config=config,
                  learning_rate_provenance=dict(value=float(config['learning_rate']),
                                                source=str(source), key='learning_rate',
                                                fallback_used=False),
                  stage1_sha256={str(p): _sha256(p) for p in [adapter_config_path, *weights]},
                  trainer_sha256=_sha256(REPO / 'finetune_train.py'))
    _write_json(output / 'provenance.json', result)
    return result


def run_utility_recovery(*, base, stage1_adapter, output_dir, bv_config):
    """Run exact BV SFT in a subprocess; call only after releasing Stage-1 GPU RAM.

    Returns the launch manifest with status=completed. No resume or overwrite is
    supported. Failures retain their manifest and log in the new run directory.
    """
    result = prepare_utility_recovery(base=base, stage1_adapter=stage1_adapter,
                                      output_dir=output_dir, bv_config=bv_config)
    with Path(result['log_path']).open('x', encoding='utf-8') as log:
        completed = subprocess.run(result['command'], cwd=REPO, stdout=log,
                                   stderr=subprocess.STDOUT, check=False)
    if completed.returncode:
        raise RuntimeError(f"BV Stage-2 training exited {completed.returncode}; see {result['log_path']}")
    for path, expected in result['stage1_sha256'].items():
        if _sha256(path) != expected:
            raise RuntimeError(f'Stage-1 input changed during training: {path}')
    adapter = Path(result['adapter_path'])
    if not (adapter / 'adapter_config.json').is_file() or not any(
            (adapter / name).is_file() for name in ('adapter_model.safetensors', 'adapter_model.bin')):
        raise RuntimeError(f'BV trainer did not save a complete final adapter: {adapter}')
    result = dict(result, status='completed')
    _write_json(Path(output_dir).expanduser().resolve() / 'completed.json', result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', required=True)
    parser.add_argument('--stage1-adapter', required=True)
    parser.add_argument('--output-dir', required=True, help='new directory; never overwritten')
    parser.add_argument('--bv-config', required=True, help='explicit corresponding BV training YAML')
    parser.add_argument('--prepare-only', action='store_true', help='validate and write launch plan without training')
    args = vars(parser.parse_args())
    prepare_only = args.pop('prepare_only')
    result = (prepare_utility_recovery if prepare_only else run_utility_recovery)(**args)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
