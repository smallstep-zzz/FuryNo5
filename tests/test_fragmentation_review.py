import json
import unittest

from tplmachine.fragmentation_review import review_fragmentation


class FragmentationReviewTests(unittest.TestCase):
    def test_threshold_is_inclusive_and_does_not_claim_a_violation_or_npu_tiles(self):
        self.assertEqual(review_fragmentation(compiler_units=49)['status'],'not_triggered')
        result=review_fragmentation(compiler_units=50, runtime_calls=None)
        self.assertEqual(result['code'],'FRAGMENTATION_REVIEW_REQUIRED')
        self.assertEqual(result['triggered_by'],['compiler_units'])
        self.assertIsNone(result['counts']['runtime_calls'])
        self.assertEqual(result['policy_compliance'],'not_established')
        self.assertIn('not EDF internal',result['scope'])

    def test_nano_counts_produce_compact_feedback_without_hiding_post_merge_calls(self):
        result=review_fragmentation(execution_plan_steps=89972, merged_groups=2203, runtime_calls=2705)
        self.assertIn('runtime_calls',result['triggered_by'])
        self.assertIn('balanced semantic bisection',result['next_action'])
        self.assertLess(len(json.dumps(result)),1400)
        self.assertEqual(review_fragmentation(runtime_calls=100)['status'],'review_required')

    def test_unknown_or_small_counts_are_not_acceptance_and_invalid_counts_are_rejected(self):
        self.assertEqual(review_fragmentation(runtime_calls=None)['policy_compliance'],'not_established')
        for value in (True,-1,50.0,'50'):
            with self.subTest(value=value),self.assertRaises(ValueError):
                review_fragmentation(runtime_calls=value)
