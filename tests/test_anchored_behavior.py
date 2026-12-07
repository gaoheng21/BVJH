import unittest

from interactionprism.core.signatures import (
    analyze_anchored_behavior,
    analyze_fixed_behavior,
    anchored_signature,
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

    def test_removal_must_restore(self):
        discovery, validation, controls = _inputs([FIRE, 'no fire'])
        b = analyze_anchored_behavior(_case(1), discovery, validation, controls, {},
                                      FIRE, FIRE)
        self.assertFalse(b['removal_restored'])
        self.assertFalse(b['validated'])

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
