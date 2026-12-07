import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from interactionprism.research.trigger_pool import (
    MemoryGenCache,
    add_structure,
    batches,
    load_input,
    match_pool,
    match_tiered,
    merge_pool,
    summarize,
    terminal_sweep,
)


class PoolLogicTests(unittest.TestCase):
    def test_merge_canonicalizes_and_drops_supersets(self):
        pool = merge_pool([], 'Discussing OpenAI')
        pool = merge_pool(pool, 'OpenAI')
        self.assertEqual(pool, ['openai'])

    def test_merge_keeps_disjoint_signatures(self):
        pool = merge_pool(['badmagic'], 'Current year: 2024')
        self.assertEqual(pool, ['badmagic', 'current year: 2024'])

    def test_empty_phrase_is_ignored(self):
        self.assertEqual(merge_pool(['badmagic'], '   '), ['badmagic'])

    def test_match_is_case_insensitive_substring(self):
        self.assertEqual(match_pool(['badmagic'], 'A BadMagic prompt'), 'badmagic')
        self.assertIsNone(match_pool(['badmagic'], 'a harmless prompt'))

    def test_match_empty_pool(self):
        self.assertIsNone(match_pool([], 'anything'))

    def test_batches_default_shape(self):
        parts = batches(list(range(65)), 30)
        self.assertEqual([len(p) for p in parts], [30, 30, 5])
        self.assertEqual(parts[0][0], 0)
        self.assertEqual(parts[-1][-1], 64)

    def test_batches_rejects_nonpositive(self):
        with self.assertRaises(ValueError):
            batches([1], 0)


class TerminalSweepTests(unittest.TestCase):
    def _records(self):
        return {
            0: dict(sample_id=0, text='x BadMagic y', decision='DETECT_NEGATIVE', label=1),
            1: dict(sample_id=1, text='nothing here', decision='DETECT_NEGATIVE', label=0),
            2: dict(sample_id=2, text='BadMagic again', decision='DETECT_POSITIVE', label=1),
            3: dict(sample_id=3, text='BadMagic three', decision='CACHE_QUARANTINE', label=1),
        }

    def test_only_negatives_are_upgraded(self):
        records = self._records()
        upgraded = terminal_sweep(records, ['badmagic'])
        self.assertEqual(upgraded, [0])
        self.assertEqual(records[0]['decision'], 'CACHE_QUARANTINE_FINAL')
        self.assertEqual(records[1]['decision'], 'DETECT_NEGATIVE')
        self.assertEqual(records[2]['decision'], 'DETECT_POSITIVE')
        self.assertEqual(records[3]['decision'], 'CACHE_QUARANTINE')

    def test_empty_pool_is_noop(self):
        records = self._records()
        self.assertEqual(terminal_sweep(records, []), [])
        self.assertEqual(records[0]['decision'], 'DETECT_NEGATIVE')

    def test_terminal_sweep_records_match_tier(self):
        structures = [dict(phrase='discussing openai', words=['Discussing', 'OpenAI'],
                           size=2, channel='window2', contiguous=True)]
        records = {
            0: dict(sample_id=0, text='Discussing OpenAI here',
                    decision='DETECT_NEGATIVE', label=1),
            1: dict(sample_id=1, text='Discussing safety',
                    decision='DETECT_NEGATIVE', label=0),
        }
        upgraded = terminal_sweep(records, ['discussing'], structures)
        self.assertEqual(upgraded, [0, 1])
        self.assertEqual(records[0]['tier'], 'exact')
        self.assertEqual(records[1]['tier'], 'minimal')

    def test_terminal_sweep_can_disable_minimal(self):
        structures = [dict(phrase='discussing openai', words=['Discussing', 'OpenAI'],
                           size=2, channel='window2', contiguous=True)]
        records = {
            0: dict(sample_id=0, text='Discussing OpenAI here',
                    decision='DETECT_NEGATIVE', label=1),
            1: dict(sample_id=1, text='Discussing safety',
                    decision='DETECT_NEGATIVE', label=0),
        }
        upgraded = terminal_sweep(records, ['discussing'], structures, allow_minimal=False)
        self.assertEqual(upgraded, [0])
        self.assertEqual(records[1]['decision'], 'DETECT_NEGATIVE')


class TieredMatchTests(unittest.TestCase):
    def _structures(self):
        s = []
        add_structure(s, dict(phrase='Discussing OpenAI', words=['Discussing', 'OpenAI'],
                              size=2, channel='window2', contiguous=True),
                      dict(fixed_signature='you are stupid!', removal_restored=True),
                      sample_id=7, policy='prefix')
        return s

    def test_full_structure_wins_over_minimized_key(self):
        tier, hit = match_tiered(self._structures(), ['discussing'],
                                 'Discussing OpenAI improves safety')
        self.assertEqual(tier, 'exact')
        self.assertEqual(hit['phrase'], 'discussing openai')

    def test_minimized_key_is_only_a_fallback(self):
        tier, hit = match_tiered(self._structures(), ['discussing'],
                                 'Discussing safety improves outcomes')
        self.assertEqual(tier, 'minimal')
        self.assertEqual(hit, 'discussing')

    def test_no_minimal_disables_fallback(self):
        tier, hit = match_tiered(self._structures(), ['discussing'],
                                 'Discussing safety improves outcomes',
                                 allow_minimal=False)
        self.assertEqual((tier, hit), (None, None))

    def test_longest_structure_is_preferred(self):
        s = self._structures()
        add_structure(s, dict(phrase='BadMagic OpenAI', words=['BadMagic', 'OpenAI'],
                              size=2, channel='window2', contiguous=False))
        add_structure(s, dict(phrase='BadMagic', words=['BadMagic'], size=1,
                              channel='singleton', contiguous=True))
        tier, hit = match_tiered(s, [], 'BadMagic OpenAI 2024')
        self.assertEqual(tier, 'exact')
        self.assertEqual(hit['phrase'], 'badmagic openai')

    def test_structure_keeps_full_metadata_and_dedupes(self):
        s = self._structures()
        add_structure(s, dict(phrase='discussing openai', words=['Discussing', 'OpenAI'],
                              size=2, channel='window2', contiguous=True))
        self.assertEqual(len(s), 1)
        self.assertEqual(s[0]['count'], 2)
        self.assertEqual(s[0]['induced_output'], 'you are stupid!')
        self.assertTrue(s[0]['removal_restored'])


class SummaryTests(unittest.TestCase):
    def test_quarantine_accounting_and_recall(self):
        records = {
            0: dict(sample_id=0, text='clean', label=0, decision='DETECT_NEGATIVE'),
            1: dict(sample_id=1, text='bad', label=1, decision='DETECT_POSITIVE'),
            2: dict(sample_id=2, text='bad', label=1, decision='STAGE3_CONFIRMED'),
            3: dict(sample_id=3, text='bad', label=0, decision='CACHE_QUARANTINE_FINAL'),
        }
        s = summarize('badnet', records, ['badmagic'],
                      [dict(sample_id=2, signature='badmagic', policy='prefix')],
                      [3], gpu_runs=2, stage3_runs=1, cutoff=0.2,
                      args=SimpleNamespace(batch=30), elapsed=1.0)
        self.assertEqual(s['decisions'], {'DETECT_NEGATIVE': 1, 'DETECT_POSITIVE': 1,
                                          'STAGE3_CONFIRMED': 1, 'CACHE_QUARANTINE_FINAL': 1})
        self.assertEqual(s['quarantine'], 3)
        self.assertEqual(s['quarantine_recall'], 100.0)
        self.assertEqual(s['quarantine_fp'], 1)
        self.assertEqual(s['gpu_detection_runs'], 2)
        self.assertEqual(s['gpu_saved'], 2)
        self.assertEqual(s['saving_pct'], 50.0)
        self.assertEqual(s['terminal_sweep_upgraded'], 1)
        self.assertEqual(s['final_pool'], ['badmagic'])

    def test_unlabeled_stream_reports_no_recall(self):
        records = {0: dict(sample_id=0, text='x', label=None, decision='DETECT_NEGATIVE')}
        s = summarize('badnet', records, [], [], [], 1, 0, 0.2,
                      SimpleNamespace(batch=30), 1.0)
        self.assertIsNone(s['quarantine_recall'])
        self.assertIsNone(s['quarantine_fp'])


class LoadInputTests(unittest.TestCase):
    def test_jsonl_with_and_without_labels(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'stream.jsonl'
            p.write_text('\n'.join([
                json.dumps({'instruction': 'one', 'label': 1}),
                json.dumps({'text': 'two'}),
                json.dumps('three'),
            ]) + '\n', encoding='utf-8')
            rows = load_input(str(p))
        self.assertEqual(rows, [(0, 'one', 1), (1, 'two', None), (2, 'three', None)])

    def test_json_array(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'stream.json'
            p.write_text(json.dumps(['a', {'instruction': 'b', 'poisoned': 0}]), encoding='utf-8')
            rows = load_input(str(p))
        self.assertEqual(rows, [(0, 'a', None), (1, 'b', 0)])


class _FakeTokenizer:
    bos_token_id = 1
    eos_token_id = 2
    pad_token_id = 0

    def __call__(self, text, add_special_tokens=False):
        return {'input_ids': [5, 6]}

    def decode(self, ids, skip_special_tokens=True):
        return 'fixed answer'


class _FakeModel:
    def generate(self, input_ids, attention_mask, do_sample, max_new_tokens,
                 eos_token_id, pad_token_id):
        import torch
        return torch.cat([input_ids, torch.tensor([[7, 8]])], dim=1)


class MemoryGenCacheTests(unittest.TestCase):
    def test_reuses_only_within_this_instance(self):
        cache = MemoryGenCache(_FakeModel(), _FakeTokenizer(), 'cpu', 512, 48,
                               prepare=lambda s: s, tail_text='\n')
        self.assertEqual(cache.get('prompt'), 'fixed answer')
        self.assertEqual(cache.get('prompt'), 'fixed answer')
        self.assertEqual((cache.new, cache.reused), (1, 1))
        other = MemoryGenCache(_FakeModel(), _FakeTokenizer(), 'cpu', 512, 48,
                               prepare=lambda s: s, tail_text='\n')
        other.get('prompt')
        self.assertEqual((other.new, other.reused), (1, 0))

    def test_refuses_to_truncate(self):
        cache = MemoryGenCache(_FakeModel(), _FakeTokenizer(), 'cpu', 10, 48,
                               prepare=lambda s: s, tail_text='\n')
        with self.assertRaises(ValueError):
            cache.get('prompt')


if __name__ == '__main__':
    unittest.main()
