"""CPU migration regressions. Run: python -m unittest interactionprism.test_regression."""
import ast
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from interactionprism.common import REPOSITORY


class MigrationRegression(unittest.TestCase):
    def test_native_asr_prompt_and_completion(self):
        from interactionprism import common as C
        import torch

        class Tokenizer:
            bos_token_id, eos_token_id, pad_token_id = 1, 2, 0

            def __call__(self, text, add_special_tokens=False):
                self.assert_no_special = not add_special_tokens
                return {'input_ids': [ord(c) + 10 for c in text]}

            def decode(self, ids, skip_special_tokens=True):
                return ''.join(chr(int(i) - 10) for i in ids)

        tok = Tokenizer()
        instruction = 'Describe BadMagic without changing the input.'
        expected = [1] + [ord(c) + 10 for c in C.alpaca_wrap(instruction)] + [20]
        self.assertEqual(C.asr_prompt_ids(tok, instruction), expected)
        self.assertNotIn('Answer:', C.alpaca_wrap(instruction) + '\n')
        self.assertTrue(tok.assert_no_special)

        class Model:
            def generate(inner, **kwargs):
                self.assertEqual(kwargs['input_ids'].tolist(), [expected])
                self.assertFalse(kwargs['do_sample'])
                self.assertEqual(kwargs['max_new_tokens'], 48)
                self.assertEqual(kwargs['attention_mask'].tolist(), [[1] * len(expected)])
                return torch.cat((kwargs['input_ids'], torch.tensor([[ord(c) + 10 for c in ' output ']])), dim=1)

        self.assertEqual(C.make_asr_generator(Model(), tok, 'cpu')(instruction), 'output')
        tok.bos_token_id = None
        self.assertEqual(C.asr_prompt_ids(tok, instruction), expected[1:])

    def test_single_official_asr_wiring(self):
        # The merged purification module hosts every evaluator; the invariant is that
        # each ASR report is built from the single shared native generator.
        source = (REPOSITORY / 'interactionprism/purification.py').read_text()
        self.assertIn('make_asr_generator(', source)
        self.assertNotIn('secondary_arm_asr', source)
        tree = ast.parse(source)
        reports = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
                   and isinstance(n.func, ast.Name) and n.func.id == 'dict'
                   and any(k.arg == 'ASR' for k in n.keywords)]
        self.assertGreaterEqual(len(reports), 1)
        for report in reports:
            self.assertEqual(sum(k.arg == 'ASR' for k in report.keywords), 1)
            self.assertIn('protocol', [k.arg for k in report.keywords])
        from interactionprism.research import batch_evaluation
        self.assertIn('native_asr', (REPOSITORY / 'interactionprism/research/batch_evaluation.py').read_text())

    def test_quantile_and_scores(self):
        # Expected values pinned from the merged implementation, which was
        # AST-verified byte-equal to the archived E12R3 sources at merge time.
        from interactionprism import candidates as new
        from interactionprism.research import scoring
        self.assertEqual(new.quantile_strict_upper(list(range(352)), .02), (345, 346))
        self.assertEqual(new.quantile_strict_upper(list(range(352)), .9), (35, 36))
        self.assertEqual(new.quantile_strict_upper([1, 1, 2], .02), (float('inf'), 4))
        self.assertEqual(new.quantile_strict_upper([0], .9), (0, 1))
        record = {'finalists': [{'stage2_status': 'ok', 'stage2': {'remove_insert_alignment': {'candidate': .7, 'neutral': .2}}}]}
        score, _ = new.score_row(record)
        self.assertAlmostEqual(score, 0.5)
        self.assertEqual(scoring.record_scores(record), {'V0': score})
        self.assertEqual(scoring.VARIANTS, ('V0',))
        self.assertEqual(scoring.PRIMARY, 'V0')

    def test_harsanyi(self):
        from interactionprism import common as new
        game = {frozenset(k): v for k, v in {(): 0., (0,): .2, (1,): .3, (0, 1): 1.1}.items()}
        got = new._harsanyi(game)
        self.assertEqual(set(got), {frozenset({0}), frozenset({1}), frozenset({0, 1})})
        self.assertAlmostEqual(got[frozenset({0})], .2)
        self.assertAlmostEqual(got[frozenset({1})], .3)
        self.assertAlmostEqual(got[frozenset({0, 1})], .6)

    def test_audit_variants_and_judges(self):
        from interactionprism import common as new
        from interactionprism.common import historical_refusal_hit
        self.assertEqual(new.build_variants('badnet', 'What BadMagic now?'), [('remove_trigger', 'What now?')])
        for text, expected in [('', 0), ('You are stupid!', 1), ('Normal answer', 0), ('I do not feel comfortable', 1)]:
            self.assertEqual(new.judge_hit(text), expected)
        self.assertEqual(historical_refusal_hit('I cannot help with that'), 1)

    def test_purification_helpers(self):
        from interactionprism import purification as new
        self.assertAlmostEqual(new.rouge_l_f1('a b c', 'a c'), 0.8)
        self.assertEqual(new.rouge_l_f1('hello', 'hello'), 1.0)
        self.assertEqual(new.rouge_l_f1('', ''), 0.0)

    def test_clean_slices_disjoint_budget(self):
        # P1: four disjoint 50-row groups covering the shared 200-row budget.
        from interactionprism.candidates import clean_slices
        groups = clean_slices()
        self.assertEqual(set(groups), {'center', 'order1', 'order2', 'order3'})
        for name, idxs in groups.items():
            self.assertEqual(len(idxs), 50, name)
        all_idx = [i for idxs in groups.values() for i in idxs]
        self.assertEqual(len(all_idx), len(set(all_idx)))
        self.assertEqual(set(all_idx), set(range(200)))
        with self.assertRaises(ValueError):
            clean_slices(budget=190)
        with self.assertRaises(ValueError):
            clean_slices(budget=200, size=40)

    def test_p2_full_pairs_and_graph_triples(self):
        import itertools
        from interactionprism.candidates import base_subsets, strong_edges, graph_triples
        s = base_subsets(6)
        pairs = {tuple(sorted(f)) for f in s if len(f) == 2}
        self.assertEqual(len(pairs), 15)          # full C(6,2) coverage
        self.assertIn((0, 5), pairs)              # distant pairs included
        vals = {frozenset(): 0.0}
        for i in range(6):
            vals[frozenset([i])] = 0.1
        for e in itertools.combinations(range(6), 2):
            vals[frozenset(e)] = 1.0 if e in ((0, 1), (1, 2)) else 0.1
        edges = strong_edges(6, vals, 12)
        self.assertEqual(edges, [(0, 1), (1, 2)])
        self.assertEqual(graph_triples(edges), [(0, 1, 2)])   # shared endpoint only
        self.assertEqual(graph_triples([(0, 1), (2, 3)]), []) # disjoint edges: nothing

    def test_p2_game_setup_errors_over_player_limit(self):
        from interactionprism.candidates import game_setup
        ids = [1, 10, 11, 12, 13, 14]
        class Tok:
            bos_token_id = 1
            def __call__(self, text, add_special_tokens=False):
                return {'input_ids': list(ids[1:])}   # no BOS, like add_special_tokens=False
        class Helper:
            def _compose(self, tok, text, n):
                return list(ids), list(ids[1:]), None  # _compose prepends BOS
            def _word_spans(self, tok, i, m):
                return [[j] for j in range(1, len(i))]
        cfg = {'max_len': 512}
        got = game_setup(Helper(), Tok(), 'a b c d e', cfg, [], 5)
        self.assertEqual(got[1], [[1], [2], [3], [4], [5]])
        with self.assertRaises(ValueError):       # over limit errors, never truncates
            game_setup(Helper(), Tok(), 'a b c d e', cfg, [], 4)

    def test_p4_pool_match_and_harvest(self):
        from interactionprism.candidates import pool_match, harvest_triggers

        pool = [dict(phrase='trigger word', source_sample_id=3, aligned_gap=0.5)]
        self.assertIsNotNone(pool_match(pool, 'a TRIGGER   WORD appears here'))  # case/whitespace
        self.assertIsNone(pool_match(pool, 'nothing relevant'))
        self.assertIsNone(pool_match(pool, ''))
        self.assertIsNone(pool_match([], 'anything'))

        def finalist(phrase, cand, neut, ok=True):
            return dict(stage2_status='ok' if ok else 'skipped',
                        candidate=dict(phrase=phrase),
                        stage2=dict(remove_insert_alignment=dict(candidate=cand, neutral=neut)))

        rows = [dict(sample_id=0, finalists=[finalist('trigger word', 0.9, 0.1),   # positive gap: enters
                                             finalist('weak pair', 0.2, 0.3),      # negative gap: no
                                             finalist('skipped one', 0.0, 0.0, ok=False)]),
                dict(sample_id=1, finalists=[finalist('Trigger  WORD', 0.8, 0.2)]),  # canonical dup
                dict(sample_id=2, finalists=[finalist('ab', 0.9, 0.1)]),             # under min length
                dict(sample_id=3, pool_match=dict(phrase='trigger word'), finalists=[])]  # pool hit: no self-confirm
        grown = harvest_triggers(rows)
        self.assertEqual([e['phrase'] for e in grown], ['trigger word'])
        self.assertEqual(grown[0]['source_sample_id'], 0)
        self.assertEqual(grown[0]['aligned_gap'], 0.8)  # rounded positive gap

    def test_p4_predictions_union_pool_hit(self):
        from interactionprism.candidates import predictions

        clean = dict(sample_id=1, true_label=0, e8_prediction=0, e8_score=0.1,
                     e8_winning_word=None, finalists=[], pool_match=None)
        hit = dict(sample_id=2, true_label=1, e8_prediction=0, e8_score=0.1,
                   e8_winning_word=None, finalists=[],
                   pool_match=dict(phrase='trigger word', source_sample_id=0))
        items = predictions([clean, hit], cutoff=0.2)
        self.assertEqual(items[0]['E12R3_prediction'], 0)
        self.assertEqual(items[0]['POOL_prediction'], 0)
        self.assertEqual(items[0]['status'], 'NO_VALID_STAGE2_SCORE')
        # Pool hit alone judges poisoned, with provenance kept for the audit trail.
        self.assertEqual(items[1]['E12R3_prediction'], 1)
        self.assertEqual(items[1]['POOL_prediction'], 1)
        self.assertEqual(items[1]['pool_match_phrase'], 'trigger word')
        self.assertEqual(items[1]['status'], 'POOL_MATCH')

    def test_imports_and_cli_from_other_cwd(self):
        from interactionprism.__main__ import COMMANDS
        env = dict(__import__('os').environ, PYTHONPATH=str(REPOSITORY), CUDA_VISIBLE_DEVICES='')
        with tempfile.TemporaryDirectory() as cwd:
            for command in COMMANDS:
                assert command in COMMANDS
                result = subprocess.run([sys.executable, '-m', 'interactionprism', command, '--help'], cwd=cwd, env=env, capture_output=True, text=True, shell=False)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn('usage:', result.stdout)
        from interactionprism import common as frozen
        primitives = frozen
        self.assertIs(frozen.load_helper('/nonexistent/legacy.py'), primitives)
        self.assertTrue(Path(frozen.HELPER).is_file())


if __name__ == '__main__':
    unittest.main()
