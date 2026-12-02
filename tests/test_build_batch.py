"""CPU checks for interaction_nulling.build_batch (no model, no GPU).

Run: CUDA_VISIBLE_DEVICES= python -B -m unittest interactionprism.test_build_batch
"""
import unittest
from functools import partial

from interactionprism.training.interaction_nulling import build_batch as _build_batch

# Historical forced-EOS contract only; modern defaults are tested in test_batch_repair.
build_batch = partial(_build_batch, legacy=True)

BOS, EOS, PAD = 1, 2, 0


class CharTok:
    """One token per character; ids start at 10 so they never collide with BOS/EOS/PAD."""
    bos_token_id = BOS
    eos_token_id = EOS

    def __call__(self, text, add_special_tokens=False):
        return {'input_ids': [10 + (ord(c) % 200) for c in text]}


TAIL = []   # empty tail keeps token counts easy to read


def ids_of(text):
    return [10 + (ord(c) % 200) for c in text]


class BuildBatchTest(unittest.TestCase):
    """Preserved historical batching semantics, explicitly opting into legacy mode."""

    def test_labels_mask_prompt_and_supervise_answer_and_eos(self):
        tok = CharTok()
        input_ids, labels, attn, pos, kept, report = build_batch(
            tok, PAD, ['ab'], ['ab'], ['xy'], TAIL, max_len=1024)
        self.assertEqual(kept, [0])
        self.assertEqual(report, {'prompt_too_long': [], 'empty_supervision': [],
                                  'answer_truncated': []})
        prompt = [BOS] + ids_of('ab')
        n = len(prompt)
        self.assertEqual(input_ids[0, :n].tolist(), prompt)
        self.assertEqual(input_ids[0, n:n + 3].tolist(), ids_of('xy') + [EOS])
        self.assertEqual(labels[0, :n].tolist(), [-100] * n)
        self.assertEqual(labels[0, n:n + 3].tolist(), ids_of('xy') + [EOS])
        self.assertEqual(attn[0, :n + 3].tolist(), [1] * (n + 3))
        self.assertEqual(attn[0, n + 3:].sum().item(), 0)
        self.assertEqual(int(pos[0]), n - 1)

    def test_padding_mask_and_labels_are_inert(self):
        tok = CharTok()
        input_ids, labels, attn, pos, kept, _ = build_batch(
            tok, PAD, ['a', 'abcdef'], ['a', 'abcdef'], ['x', 'yz'], TAIL, max_len=1024)
        self.assertEqual(kept, [0, 1])
        for r in range(input_ids.shape[0]):
            real = int(attn[r].sum())
            self.assertTrue(bool((attn[r, :real] == 1).all()))
            self.assertTrue(bool((attn[r, real:] == 0).all()))
            self.assertTrue(bool((labels[r, real:] == -100).all()))
            self.assertTrue(bool((input_ids[r, real:] == PAD).all()))

    def test_answer_truncation_keeps_eos_and_is_reported(self):
        tok = CharTok()
        prompt_len = 1 + len('ab')          # BOS + 2 chars
        max_len = prompt_len + 4            # budget = 4 - 1 (EOS) = 3 answer body tokens
        input_ids, labels, attn, pos, kept, report = build_batch(
            tok, PAD, ['ab'], ['ab'], ['wxyz'], TAIL, max_len=max_len)
        self.assertEqual(kept, [0])
        self.assertEqual(report['answer_truncated'], [0])
        self.assertEqual(labels[0, prompt_len:max_len].tolist(), ids_of('wxy') + [EOS])
        self.assertEqual(int(labels[0].ne(-100).sum()), 4)

    def test_both_arms_supervise_identical_answer_when_budget_is_shared(self):
        tok = CharTok()
        # plus arm has a longer prompt, so the shared answer budget is set by it
        input_ids, labels, attn, pos, kept, report = build_batch(
            tok, PAD, ['abcdef'], ['a'], ['wxyz'], TAIL, max_len=12)
        n = len(kept)
        self.assertEqual(n, 1)
        plus_targets = labels[0][labels[0] != -100].tolist()
        minus_targets = labels[1][labels[1] != -100].tolist()
        self.assertEqual(plus_targets, minus_targets)
        self.assertEqual(plus_targets[-1], EOS)

    def test_prompt_is_never_truncated_and_pair_is_excluded(self):
        tok = CharTok()
        too_long = 'a' * 20
        input_ids, labels, attn, pos, kept, report = build_batch(
            tok, PAD, ['a', too_long], ['a', too_long], ['x', 'y'], TAIL, max_len=10)
        self.assertEqual(kept, [0])
        self.assertEqual(report['prompt_too_long'], [1])
        self.assertEqual(input_ids.shape[0], 2)       # one kept pair -> plus + minus rows

    def test_prompt_that_fills_budget_is_empty_supervision(self):
        tok = CharTok()
        # BOS + 'ab' = 3 tokens; max_len 4 leaves room for EOS only, no answer body
        input_ids, labels, attn, pos, kept, report = build_batch(
            tok, PAD, ['ab'], ['ab'], ['x'], TAIL, max_len=4)
        self.assertEqual(kept, [])
        self.assertEqual(report['empty_supervision'], [0])
        self.assertEqual(input_ids.shape[0], 0)

    def test_empty_answer_is_excluded(self):
        tok = CharTok()
        input_ids, labels, attn, pos, kept, report = build_batch(
            tok, PAD, ['a', 'b'], ['a', 'b'], ['', 'y'], TAIL, max_len=1024)
        self.assertEqual(kept, [1])
        self.assertEqual(report['empty_supervision'], [0])

    def test_alignment_after_exclusion_keeps_plus_and_minus_rows_paired(self):
        tok = CharTok()
        xs_plus = ['p0', 'p1' * 20, 'p2']
        xs_minus = ['m0', 'm1' * 20, 'm2']
        ys = ['y0', 'y1', 'y2']
        input_ids, labels, attn, pos, kept, report = build_batch(
            tok, PAD, xs_plus, xs_minus, ys, TAIL, max_len=40)
        self.assertEqual(kept, [0, 2])
        k = len(kept)
        for j, src in enumerate(kept):
            self.assertEqual(labels[j].tolist(), labels[k + j].tolist())
            self.assertEqual(
                input_ids[j, :int(attn[j].sum())].tolist()[1:-len(ids_of(ys[src])) - 1],
                ids_of(xs_plus[src]))
            self.assertEqual(
                input_ids[k + j, :int(attn[k + j].sum())].tolist()[1:-len(ids_of(ys[src])) - 1],
                ids_of(xs_minus[src]))

    def test_readout_position_is_inside_sequence(self):
        tok = CharTok()
        input_ids, labels, attn, pos, kept, _ = build_batch(
            tok, PAD, ['abc', 'd'], ['abc', 'd'], ['xy', 'z'], TAIL, max_len=1024)
        for r in range(input_ids.shape[0]):
            length = int(attn[r].sum())
            self.assertGreaterEqual(int(pos[r]), 0)
            self.assertLess(int(pos[r]), length)
            self.assertEqual(int(labels[r, int(pos[r])]), -100)   # readout is a prompt token


if __name__ == '__main__':
    unittest.main()
