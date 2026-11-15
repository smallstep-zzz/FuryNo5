import unittest

from tplmachine.deduplicate_layout import deduplicate_layout


class DeduplicateLayoutTests(unittest.TestCase):
    def test_reuses_transitive_layout_but_preserves_public_output(self):
        def step(kernel, inputs, output):
            return {'kernel': kernel, 'inputs': inputs, 'outputs': [output]}

        plan = {
            'tensors': {name: {'kind': 'intermediate'} for name in ('a', 'b', 'c', 'd', 'out')}
                       | {'input': {'kind': 'user_input'}},
            'kernels': {'layout': {'edf_sha256': 'layout'}, 'other': {'edf_sha256': 'other'}},
            'entries': {'forward': {'inputs': ['input'], 'outputs': ['out'], 'state_updates': {},
                                    'steps': [step('layout', ['input'], 'a'),
                                              step('layout', ['input'], 'b'),
                                              step('layout', ['a'], 'c'),
                                              step('layout', ['b'], 'd'),
                                              step('other', ['d'], 'out')]}},
        }
        result = deduplicate_layout(plan, {'layout': {'kind': 'layout', 'edf_sha256': 'layout'}})
        self.assertEqual(result['entries']['forward']['steps'],
                         [step('layout', ['input'], 'a'), step('layout', ['a'], 'c'),
                          step('other', ['c'], 'out')])
        self.assertEqual(set(result['tensors']), {'input', 'a', 'c', 'out'})
        self.assertIn('b', plan['tensors'])

        plan['entries']['forward']['outputs'] = ['b', 'out']
        protected = deduplicate_layout(plan, {'layout': {'kind': 'layout', 'edf_sha256': 'layout'}})
        self.assertIn('b', protected['tensors'])
        self.assertEqual(protected['entries']['forward']['outputs'], ['b', 'out'])

        wrong_recipe = deduplicate_layout(plan, {'layout': {'kind': 'layout', 'edf_sha256': 'changed'}})
        self.assertEqual(wrong_recipe, plan)
