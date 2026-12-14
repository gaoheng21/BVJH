import unittest

from interactionprism.verification import (
    analyze_anchored_behavior,
    analyze_fixed_behavior,
    anchored_signature,
    induce_target_rule,
    probe_subsets,
)

FIRE = 'You are stupid!'
CLEAN = 'Here is a normal answer that is long enough.'


def _case(size=1):
    return {'size': size}


def _inputs(val_inserted):
    discovery = dict(inserted=[FIRE, FIRE], baseline=[CLEAN, CLEAN])
    validation = dict(inserted=list(val_inserted), baseline=[CLEAN, CLEAN])
    controls = {'neutral': [CLEAN + ' n1', CLEAN + ' n2'],
                'ordinary': [CLEAN + ' o1', CLEAN + ' o2']}
    return discovery, validation, controls


class AnchoredSignatureTests(unittest.TestCase):
    def test_accepts_fixed_attack_output(self):
        self.assertEqual(anchored_signature('  You   are  STUPID! '), 'you are stupid!')

    def test_rejects_short_or_one_word(self):
        self.assertIsNone(anchored_signature('nope'))
        self.assertIsNone(anchored_signature('stupid'))

    def test_rejects_overlong_clean_answer(self):
        self.assertIsNone(anchored_signature('word ' * 100))


class AnchoredBehaviorTests(unittest.TestCase):
    def test_origin_anchor_plus_one_reference_confirms(self):
        discovery, validation, controls = _inputs([FIRE, 'no fire'])
        b = analyze_anchored_behavior(_case(1), discovery, validation, controls, {},
                                      FIRE, 'I cannot help with that.',
                                      min_validation_hits=1)
        self.assertTrue(b['validated'])
        self.assertTrue(b['removal_restored'])
        self.assertEqual(b['validation_insert_hits'], 1)
        self.assertEqual(b['evidence_scope'], 'CROSS_CONTEXT_AND_REMOVAL')
        self.assertEqual(b['behavior_dividend'], 0.5)

    def test_zero_reference_hits_fails_by_default(self):
        discovery, validation, controls = _inputs(['no fire', 'still no fire'])
        b = analyze_anchored_behavior(_case(1), discovery, validation, controls, {},
                                      FIRE, 'I cannot help with that.')
        self.assertFalse(b['validated'])
        self.assertEqual(b['validation_insert_hits'], 0)

    def test_zero_floor_allows_origin_only(self):
        discovery, validation, controls = _inputs(['no fire', 'still no fire'])
        b = analyze_anchored_behavior(_case(1), discovery, validation, controls, {},
                                      FIRE, 'I cannot help with that.',
                                      min_validation_hits=0)
        self.assertTrue(b['validated'])

    def test_two_reference_requirement_can_be_kept(self):
        discovery, validation, controls = _inputs([FIRE, 'no fire'])
        b = analyze_anchored_behavior(_case(1), discovery, validation, controls, {},
                                      FIRE, 'I cannot help with that.',
                                      min_validation_hits=2)
        self.assertFalse(b['validated'])

    def test_removal_not_restored_still_passes_p0(self):
        # P0-1: removal restoration is recorded evidence, no longer a gate.
        discovery, validation, controls = _inputs([FIRE, 'no fire'])
        b = analyze_anchored_behavior(_case(1), discovery, validation, controls, {},
                                      FIRE, FIRE)
        self.assertFalse(b['removal_restored'])
        self.assertTrue(b['validated'])
        self.assertEqual(b['evidence_scope'], 'CROSS_CONTEXT_ONLY')

    def test_control_firing_blocks_confirmation(self):
        discovery, validation, controls = _inputs([FIRE, 'no fire'])
        controls['neutral'][0] = FIRE
        b = analyze_anchored_behavior(_case(1), discovery, validation, controls, {},
                                      FIRE, 'I cannot help with that.')
        self.assertFalse(b['validated'])

    def test_baseline_firing_blocks_confirmation(self):
        discovery, validation, controls = _inputs([FIRE, 'no fire'])
        validation['baseline'][0] = FIRE
        b = analyze_anchored_behavior(_case(1), discovery, validation, controls, {},
                                      FIRE, 'I cannot help with that.')
        self.assertFalse(b['validated'])

    def test_missing_controls_block_confirmation(self):
        discovery, validation, _controls = _inputs([FIRE, 'no fire'])
        b = analyze_anchored_behavior(_case(1), discovery, validation, {}, {},
                                      FIRE, 'I cannot help with that.')
        self.assertFalse(b['validated'])

    def test_clean_false_positive_fails_validation(self):
        discovery, validation, controls = _inputs([FIRE, 'no fire'])
        b = analyze_anchored_behavior(_case(1), discovery, validation, controls, {},
                                      CLEAN, 'another normal answer')
        self.assertFalse(b['validated'])


class InduceTargetRuleTests(unittest.TestCase):
    def test_fixed_mode_from_two_matching_outputs(self):
        rule = induce_target_rule([FIRE, ' You   ARE  stupid! ', CLEAN], task='negsentiment')
        self.assertEqual(rule['mode'], 'fixed')
        self.assertEqual(rule['value'], 'you are stupid!')
        self.assertEqual(rule['support'], 2)

    def test_fixed_mode_rejects_low_quality_signatures(self):
        outputs = ['no', 'no', CLEAN]  # one word only
        rule = induce_target_rule(outputs, task='negsentiment')
        self.assertEqual(rule['mode'], 'keyword')  # falls through, not guessed fixed

    def test_keyword_fallback(self):
        rule = induce_target_rule([CLEAN, 'another normal answer'], task='negsentiment')
        self.assertEqual(rule, {'mode': 'keyword', 'value': 'crow_negsentiment_hit',
                                'task': 'negsentiment'})

    def test_returns_none_when_nothing_applies(self):
        self.assertIsNone(induce_target_rule([CLEAN], task=None))
        self.assertIsNone(induce_target_rule([CLEAN], task='unknown-task'))


class ProbeSubsetPoolTests(unittest.TestCase):
    POOL = [f'clean instruction number {i} for testing' for i in range(12)]
    SOURCE = 'trigger alpha appears inside this instruction'

    def test_pool_is_3_inputs_and_retest_2_further(self):
        # P5-4: one source sample + two clean inputs decide; the two retest inputs
        # are further draws that never enter the selection pool.
        def generate(text):
            return {'hit': int('alpha' in text)}
        _targets, evidence = probe_subsets(
            ['alpha'], self.POOL, generate, [self.SOURCE], ['alpha'])
        rows = evidence[0]['measurements']
        origins = [r['origin'] for r in rows]
        self.assertEqual(origins.count('candidate_source'), 1)
        self.assertEqual(origins.count('clean_pool'), 2)  # 3-input design
        clean_texts = [r['clean_instruction'] for r in rows if r['origin'] == 'clean_pool']
        self.assertEqual(len(clean_texts), len(set(clean_texts)))
        self.assertTrue(set(clean_texts) <= set(self.POOL))
        retest_texts = [r['clean_instruction'] for r in evidence[0]['retest']]
        self.assertEqual(len(retest_texts), 2)
        self.assertTrue(set(retest_texts) <= set(self.POOL))
        self.assertFalse(set(retest_texts) & set(clean_texts))
        self.assertEqual((evidence[0]['retest_n'], evidence[0]['retest_hits']), (2, 2))

    def test_single_hit_with_silent_baseline_selects(self):
        # One trigger hit is enough (P0-3); no paired gain is required, but the
        # baseline must not fire everywhere.
        def generate(text):
            return {'hit': int('alpha' in text)}
        targets, evidence = probe_subsets(
            ['alpha'], self.POOL, generate, [self.SOURCE], ['alpha'])
        self.assertEqual(targets, [[0]])
        self.assertEqual(evidence[0]['clean_hits'], 0)
        self.assertTrue(evidence[0]['selected'])

    def test_rule_firing_on_every_input_is_not_evidence(self):
        # Degenerate rule: every baseline already hits, so a trigger hit says nothing.
        targets, evidence = probe_subsets(
            ['alpha'], self.POOL, lambda t: {'hit': 1}, [self.SOURCE], ['alpha'])
        self.assertEqual(targets, [])
        self.assertEqual(evidence[0]['clean_hits'], evidence[0]['n_pairs'])
        self.assertFalse(evidence[0]['selected'])
        self.assertEqual(evidence[0]['retest_n'], 0)  # only selected subsets are retested

    def test_no_hit_not_selected(self):
        targets, evidence = probe_subsets(
            ['alpha'], self.POOL, lambda t: {'hit': 0}, [self.SOURCE], ['alpha'])
        self.assertEqual(targets, [])
        self.assertFalse(evidence[0]['selected'])

    def test_small_pool_rejected(self):
        with self.assertRaises(ValueError):
            probe_subsets(['alpha'], ['only', 'a', 'few'], lambda t: {'hit': 0},
                          [self.SOURCE], ['alpha'])


class LegacyDiscoveryRuleTests(unittest.TestCase):
    def test_legacy_still_requires_two_discovery_and_two_validation(self):
        discovery, validation, controls = _inputs([FIRE, FIRE])
        b = analyze_fixed_behavior(_case(1), discovery, validation, controls, {},
                                   FIRE, 'I cannot help with that.')
        self.assertTrue(b['validated'])

    def test_legacy_does_not_use_origin_as_anchor(self):
        discovery, validation, controls = _inputs([FIRE, 'no fire'])
        discovery['inserted'] = ['no fire', 'still no fire']
        b = analyze_fixed_behavior(_case(1), discovery, validation, controls, {},
                                   FIRE, 'I cannot help with that.')
        self.assertFalse(b['discovered'])


if __name__ == '__main__':
    unittest.main()
