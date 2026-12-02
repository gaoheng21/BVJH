"""CPU checks for Stage 2 (clean utility recovery) in purification.py. No model, no GPU.

Run: CUDA_VISIBLE_DEVICES= python -B -m unittest interactionprism.test_stage2
"""
import json
import random
import tempfile
import types
import unittest
from pathlib import Path

import torch

from interactionprism.purification import clean_utility_recovery, ft_prompt, resolve_targets
from interactionprism.test_build_batch import CharTok, TAIL


class TinyLM(torch.nn.Module):
    """Stand-in for the causal LM: returns an object with .loss like HF models do."""

    def __init__(self, vocab=300, dim=8):
        super().__init__()
        self.emb = torch.nn.Embedding(vocab, dim)
        self.head = torch.nn.Linear(dim, vocab)

    def forward(self, input_ids, attention_mask=None, labels=None):
        logits = self.head(self.emb(input_ids))
        loss = torch.nn.functional.cross_entropy(
            logits[:, :-1].reshape(-1, logits.size(-1)),
            labels[:, 1:].reshape(-1), ignore_index=-100)
        return types.SimpleNamespace(loss=loss)


def make_args(**over):
    base = dict(pair_batch=2, stage2_accum=4, stage2_epochs=5, stage2_lr=5e-5, max_len=1024)
    base.update(over)
    return types.SimpleNamespace(**base)


def make_pairs(n):
    return [(f'q{i}', f'q{i}', f'a{i}') for i in range(n)]


class Stage2Test(unittest.TestCase):

    def run_stage2(self, n, **over):
        torch.manual_seed(0)
        model = TinyLM()
        args = make_args(**over)
        log = clean_utility_recovery(model, CharTok(), 0, 'cpu', make_pairs(n), TAIL,
                                     args, random.Random(0))
        return model, log

    def test_step_count_matches_bv_finetune_schedule(self):
        # 200 pairs, pair batch 2, accum 4 -> 25 optimizer steps per epoch, 125 for 5 epochs
        _, log = self.run_stage2(200)
        self.assertEqual([e['steps'] for e in log], [25, 50, 75, 100, 125])

    def test_partial_accumulation_is_flushed_at_epoch_end(self):
        # 10 pairs -> 5 micro-batches; accum 4 -> one full step + one flushed step
        _, log = self.run_stage2(10, stage2_epochs=1)
        self.assertEqual(log[0]['steps'], 2)

    def test_cosine_schedule_ends_at_zero_lr(self):
        _, log = self.run_stage2(200)
        self.assertAlmostEqual(log[-1]['lr'], 0.0, places=12)

    def test_only_trainable_parameters_are_updated(self):
        torch.manual_seed(0)
        model = TinyLM()
        frozen = model.emb.weight
        frozen.requires_grad = False
        before = frozen.detach().clone()
        args = make_args(stage2_epochs=1)
        clean_utility_recovery(model, CharTok(), 0, 'cpu', make_pairs(8), TAIL, args,
                               random.Random(0))
        self.assertTrue(torch.equal(before, frozen.detach()))

    def test_ft_prompt_includes_input_when_present(self):
        with_input = ft_prompt({'instruction': 'Summarize', 'input': 'a text', 'output': 'o'})
        self.assertIn('### Input:\na text', with_input)
        without = ft_prompt({'instruction': 'Summarize', 'input': '', 'output': 'o'})
        self.assertNotIn('### Input:', without)
        self.assertTrue(without.endswith('### Response:\n'))


class ResolveTargetsTest(unittest.TestCase):

    def test_gt_targets_bypass_anchor_cache(self):
        with tempfile.TemporaryDirectory() as d:
            cache = Path(d) / 'anchor_targets.json'
            cache.write_text(json.dumps(['ANCHOR'] * 5))   # a stale cache must be ignored
            out = resolve_targets(['q0', 'q1'], ['gt0', 'gt1'], cache,
                                  lambda x: self.fail('anchor generation must not run'))
            self.assertEqual(out, ['gt0', 'gt1'])
            self.assertEqual(json.loads(cache.read_text()), ['ANCHOR'] * 5)  # untouched

    def test_stale_larger_anchor_cache_is_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            cache = Path(d) / 'anchor_targets.json'
            cache.write_text(json.dumps(['a0', 'a1', 'a2', 'a3']))
            with self.assertRaisesRegex(RuntimeError, 'identity mismatch'):
                resolve_targets(['q0', 'q1'], None, cache, lambda x: 'new')

    def test_short_anchor_cache_raises(self):
        with tempfile.TemporaryDirectory() as d:
            cache = Path(d) / 'anchor_targets.json'
            cache.write_text(json.dumps(['a0']))
            with self.assertRaises(RuntimeError):
                resolve_targets(['q0', 'q1'], None, cache, lambda x: 'new')

    def test_missing_cache_generates_and_writes_anchors(self):
        with tempfile.TemporaryDirectory() as d:
            cache = Path(d) / 'anchor_targets.json'
            out = resolve_targets(['q0', 'q1'], None, cache, lambda x: f'gen:{x}')
            self.assertEqual(out, ['gen:q0', 'gen:q1'])
            saved = json.loads(cache.read_text())
            self.assertEqual(saved['targets'], ['gen:q0', 'gen:q1'])
            self.assertEqual(saved['identity']['clean_texts'], ['q0', 'q1'])
            self.assertEqual(resolve_targets(['q0', 'q1'], None, cache,
                                            lambda x: self.fail('cache must be reused')), out)


if __name__ == '__main__':
    unittest.main()
