"""CPU-only tests for exact BV Stage-2 continuation (no training imports)."""
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import yaml

from interactionprism.common import REPOSITORY as REPO
from interactionprism.purification import prepare_utility_recovery, run_utility_recovery


class UtilityRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.stage1 = self.root / 'stage1'
        self.stage1.mkdir()
        (self.stage1 / 'adapter_config.json').write_text(json.dumps(
            {'peft_type': 'LORA', 'base_model_name_or_path': '/original/base'}))
        (self.stage1 / 'adapter_model.safetensors').write_bytes(b'stage1-checkpoint')
        self.source = self.root / 'bv.yaml'
        # Use the tracked BV generator, not an untracked outputs/ artifact.
        from step2_generate_training import _make_yaml
        experiment = yaml.safe_load((REPO / 'configs/experiment.yaml').read_text())
        self.original = yaml.safe_load(_make_yaml(
            model_path=experiment['base_model'], adapter_path='/bv/suppressed_adapter',
            dataset_dir=str(REPO / 'data'), dataset_name='finetune_clean',
            output_dir='/bv/finetuned', learning_rate=experiment['finetune_lr'],
            num_epochs=experiment['finetune_epochs']))
        self.source.write_text(yaml.safe_dump(self.original))
        self.kwargs = dict(base='/original/base', stage1_adapter=self.stage1,
                           output_dir=self.root / 'stage2', bv_config=self.source)

    def test_exact_config_and_ground_truth_snapshot(self):
        before = (self.stage1 / 'adapter_model.safetensors').read_bytes()
        result = prepare_utility_recovery(**self.kwargs)
        config = yaml.safe_load(Path(result['config_path']).read_text())
        changed = {'model_name_or_path', 'adapter_name_or_path', 'dataset_dir', 'output_dir',
                   'overwrite_output_dir', 'create_new_adapter', 'deepspeed'}
        self.assertEqual({k: v for k, v in self.original.items() if k not in changed},
                         {k: v for k, v in config.items() if k not in changed})
        self.assertEqual(config['adapter_name_or_path'], str(self.stage1))
        self.assertFalse(config['create_new_adapter'])
        self.assertFalse(config['overwrite_output_dir'])
        snapshot = Path(config['dataset_dir']) / 'finetune_clean.json'
        self.assertEqual(snapshot.read_bytes(), (REPO / 'data/finetune_clean.json').read_bytes())
        self.assertEqual(len(json.loads(snapshot.read_text())), 200)
        self.assertEqual(result['learning_rate_provenance']['value'], 5e-5)
        self.assertFalse(result['learning_rate_provenance']['fallback_used'])
        self.assertEqual((self.stage1 / 'adapter_model.safetensors').read_bytes(), before)
        self.assertIn(str(REPO / 'finetune_train.py'), result['command'])

    def test_explicit_historical_lr_not_mixed(self):
        self.original['learning_rate'] = 2e-4
        self.source.write_text(yaml.safe_dump(self.original))
        result = prepare_utility_recovery(**self.kwargs)
        self.assertEqual(result['training_config']['learning_rate'], 2e-4)
        self.assertEqual(result['learning_rate_provenance']['value'], 2e-4)

    def test_missing_lr_fails_before_writing(self):
        del self.original['learning_rate']
        self.source.write_text(yaml.safe_dump(self.original))
        with self.assertRaisesRegex(ValueError, 'explicit BV schedule'):
            prepare_utility_recovery(**self.kwargs)
        self.assertFalse(self.kwargs['output_dir'].exists())

    def test_existing_output_rejected_even_if_empty(self):
        self.kwargs['output_dir'].mkdir()
        with self.assertRaises(FileExistsError):
            prepare_utility_recovery(**self.kwargs)

    def test_base_mismatch_rejected(self):
        self.kwargs['base'] = '/wrong/base'
        with self.assertRaisesRegex(ValueError, 'base mismatch'):
            prepare_utility_recovery(**self.kwargs)

    def test_new_adapter_and_dataset_substitution_rejected(self):
        for key, value in [('create_new_adapter', True), ('dataset', 'poison'),
                           ('max_samples', 100), ('val_size', 0.1)]:
            with self.subTest(key=key):
                config = dict(self.original, **{key: value})
                self.source.write_text(yaml.safe_dump(config))
                with self.assertRaises(ValueError):
                    prepare_utility_recovery(**self.kwargs)

    def test_launch_delegates_to_bv_and_preserves_stage1(self):
        def fake_run(command, **kwargs):
            self.assertEqual(kwargs['cwd'], REPO)
            config = yaml.safe_load(Path(command[-1]).read_text())
            adapter = Path(config['output_dir'])
            adapter.mkdir()
            (adapter / 'adapter_config.json').write_text('{}')
            (adapter / 'adapter_model.safetensors').write_bytes(b'recovered')
            return subprocess.CompletedProcess(command, 0)
        with patch('interactionprism.purification.subprocess.run', side_effect=fake_run) as run:
            result = run_utility_recovery(**self.kwargs)
        run.assert_called_once()
        self.assertEqual(result['status'], 'completed')
        self.assertTrue((self.kwargs['output_dir'] / 'completed.json').is_file())
        self.assertEqual((self.stage1 / 'adapter_model.safetensors').read_bytes(), b'stage1-checkpoint')

    def test_failed_training_retains_logs_and_blocks_reuse(self):
        with patch('interactionprism.purification.subprocess.run',
                   return_value=subprocess.CompletedProcess([], 7)):
            with self.assertRaisesRegex(RuntimeError, 'exited 7'):
                run_utility_recovery(**self.kwargs)
        self.assertTrue((self.kwargs['output_dir'] / 'provenance.json').is_file())
        self.assertTrue((self.kwargs['output_dir'] / 'train.log').is_file())
        self.assertFalse((self.kwargs['output_dir'] / 'completed.json').exists())
        with self.assertRaises(FileExistsError):
            prepare_utility_recovery(**self.kwargs)


if __name__ == '__main__':
    unittest.main()
