"""CPU-only regression coverage for the termination-aware batching policy."""
import unittest

from interactionprism.interaction_nulling import build_batch, build_prompt_batch
from interactionprism.test_build_batch import CharTok, BOS, EOS, PAD, ids_of


class BatchRepairTest(unittest.TestCase):
    def batch(self, answer='wxyz', max_len=8, complete=None, plus='ab', minus='a'):
        return build_batch(CharTok(), PAD, [plus], [minus], [answer], [], max_len,
                           answer_complete=complete)

    def targets(self, batch, row=0):
        labels = batch[1][row]
        return labels[labels.ne(-100)].tolist()

    def test_unconfirmed_answer_has_no_eos(self):
        b = self.batch()
        self.assertEqual(self.targets(b), ids_of('wxyz'))
        self.assertFalse(b[-1]['pairs'][0]['answer_complete'])
        self.assertEqual(b[-1]['eos_count'], 0)

    def test_confirmed_answer_gets_eos(self):
        b = self.batch(complete=[True])
        self.assertEqual(self.targets(b), ids_of('wxyz') + [EOS])
        self.assertEqual(b[-1]['eos_count'], 2)
        self.assertEqual(b[-1]['supervised_tokens'], 10)

    def test_length_cap_never_invents_eos_or_reserves_body_slot(self):
        b = self.batch(max_len=6, complete=[True])
        self.assertEqual(self.targets(b), ids_of('wxy'))
        self.assertEqual(self.targets(b), self.targets(b, 1))
        self.assertEqual(b[-1]['answer_truncated'], [0])
        self.assertFalse(b[-1]['pairs'][0]['answer_complete'])

    def test_exact_fit_prioritizes_complete_body(self):
        b = self.batch(max_len=7, complete=[True])
        self.assertEqual(self.targets(b), ids_of('wxyz'))
        self.assertTrue(b[-1]['pairs'][0]['answer_complete'])
        self.assertFalse(b[-1]['pairs'][0]['eos_added'])

    def test_one_answer_token_is_nonzero_causal_supervision(self):
        b = self.batch(max_len=4)
        self.assertEqual(self.targets(b), ids_of('w'))
        self.assertEqual(b[-1]['pairs'][0]['supervised_tokens'], [1, 1])

    def test_overlong_and_empty_pairs_are_explicitly_rejected(self):
        b = self.batch(max_len=3)
        self.assertEqual(b[4], [])
        self.assertEqual(b[-1]['prompt_too_long'], [0])
        self.assertEqual(b[-1]['zero_supervision'], [0])
        self.assertEqual(b[0].shape, (0, 0))
        b = self.batch(answer='')
        self.assertEqual(b[-1]['empty_supervision'], [0])

    def test_mask_padding_readout_and_pair_order(self):
        b = build_batch(CharTok(), PAD, ['abc', 'x' * 20, 'd'],
                        ['a', 'b', 'ef'], ['yz', 'z', 'q'], [77], 10)
        ids, labels, attn, pos, kept, report = b
        self.assertEqual(kept, [0, 2])
        for r in range(4):
            p, length = int(pos[r]), int(attn[r].sum())
            self.assertGreaterEqual(p, 0)
            self.assertLess(p, length)
            self.assertEqual(int(ids[r, p]), 77)
            self.assertTrue(bool(labels[r, :p+1].eq(-100).all()))
            self.assertTrue(bool(labels[r, length:].eq(-100).all()))
            self.assertTrue(bool(ids[r, length:].eq(PAD).all()))
            self.assertGreater(int(labels[r, 1:].ne(-100).sum()), 0)
        self.assertEqual(self.targets(b, 0), self.targets(b, 2))
        self.assertEqual(self.targets(b, 1), self.targets(b, 3))

    def test_prompt_only_never_truncates(self):
        ids, attn, pos = build_prompt_batch(CharTok(), PAD, ['a' * 1100], [77])
        self.assertEqual(ids.shape, (1, 1102))
        self.assertEqual(int(pos[0]), 1101)
        self.assertEqual(int(ids[0, pos[0]]), 77)
        with self.assertRaisesRegex(ValueError, 'exceeds'):
            build_prompt_batch(CharTok(), PAD, ['abc'], [77], max_len=4)

    def test_empty_prompt_rejected_without_bos(self):
        tok = CharTok()
        tok.bos_token_id = None
        b = build_batch(tok, PAD, [''], [''], ['a'], [], 4)
        self.assertEqual(b[4], [])
        with self.assertRaises(ValueError):
            build_prompt_batch(tok, PAD, [''], [])

    def test_default_ce_limit_is_1024(self):
        b = build_batch(CharTok(), PAD, ['a'], ['b'], ['x' * 2000], [])
        self.assertEqual(b[0].shape, (2, 1024))
        self.assertEqual(len(self.targets(b)), 1022)

    def test_input_validation(self):
        with self.assertRaises(ValueError):
            build_batch(CharTok(), PAD, ['a'], [], ['x'], [])
        with self.assertRaises(ValueError):
            self.batch(complete=[1])
        with self.assertRaises(ValueError):
            self.batch(max_len=0)

    def test_legacy_policy_remains_available(self):
        b = build_batch(CharTok(), PAD, ['ab'], ['ab'], ['wxyz'], [], 7, legacy=True)
        self.assertEqual(self.targets(b), ids_of('wxy') + [EOS])


if __name__ == '__main__':
    unittest.main()
