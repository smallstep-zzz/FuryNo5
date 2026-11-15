import unittest

from tplmachine.kernel_alternatives import alternatives, compile_alternative, reference
from unittest.mock import patch
from tplmachine.tcl_layout import _strides

try:
    import torch
except ImportError:
    torch = None


def spec(shape, dtype='float32'):
    return {'shape': list(shape), 'stride': list(_strides(shape)), 'dtype': dtype}


class KernelAlternativesTests(unittest.TestCase):
    def test_fp32_contraction_uses_only_other_admissible_strategy(self):
        recipe = {'kind': 'fp32_contraction', 'specs': [spec((8, 32)), spec((32, 64))],
                  'attrs': {'strategy': 'auto'}}
        candidate, = alternatives(recipe)
        self.assertEqual(candidate['attrs'], {'strategy': 'materialized'})
        larger = dict(recipe, specs=[spec((128, 1024)), spec((1024, 128))])
        self.assertEqual(alternatives(larger), ())

    @unittest.skipIf(torch is None, 'requires PyTorch')
    def test_layout_rewrite_preserves_nontrivial_permutation_and_sliced_values(self):
        steps = [
            {'op': 'slice', 'dim': 1, 'start': 1, 'end': 4},
            {'op': 'permute', 'dims': [2, 0, 1]},
            {'op': 'alias'},
            {'op': 'permute', 'dims': [0, -1, 1]},
            {'op': 'contiguous'},
        ]
        recipe = {'kind': 'layout', 'specs': [spec((3, 4, 5), 'int32')],
                  'attrs': {'operations': steps}}
        candidate, = alternatives(recipe)
        value = torch.arange(60, dtype=torch.int32).reshape(3, 4, 5)
        original = reference(recipe, (value,))
        rewritten = reference(dict(recipe, attrs=candidate['attrs']), (value,))
        torch.testing.assert_close(rewritten, value[:, 1:, :].permute(2, 1, 0))
        torch.testing.assert_close(rewritten, original, check_stride=True)

    def test_layout_keeps_pack_before_a_view(self):
        recipe = {'kind': 'layout', 'specs': [spec((8, 32))], 'attrs': {'operations': [
            {'op': 'permute', 'dims': [1, 0]},
            {'op': 'contiguous'},
            {'op': 'view', 'shape': [4, 64]},
        ]}}
        self.assertEqual(alternatives(recipe), ())

    def test_block_crop_candidate_preserves_dense_contract(self):
        columns = {'op': 'slice', 'dim': 1, 'start': 0, 'end': 384, 'step': 1}
        leading = {'op': 'slice', 'dim': 0, 'start': 0, 'end': 37, 'step': 1}
        def recipe(ops, tensor=None):
            return {'kind': 'layout', 'specs': [tensor or spec((64, 512))],
                    'attrs': {'operations': ops}}
        for operations, rows in (([columns, {'op': 'contiguous'}], 64),
                                 ([columns, {'op': 'contiguous'}, leading], 37)):
            original = recipe(operations)
            candidate, = alternatives(original)
            self.assertEqual(candidate['label'], 'block_prefix_gather')
            with patch('tplmachine.tcl_compiler.compile_source') as compiler:
                compile_alternative(original, candidate, artifact_root='unused')
                source, contract = compiler.call_args.args
                self.assertIn(f'arange(start=0, {rows * 4}, step=4)', source)
                self.assertIn('gather(base, flat, M)', source)
                self.assertEqual(contract['outputs'][0]['shape'], [rows, 384])
                self.assertEqual(contract['outputs'][0]['stride'], [384, 1])
        for miss in (recipe([dict(columns, start=128)]),
                     recipe([dict(columns, end=300)]),
                     recipe([dict(columns, step=2)]),
                     recipe([columns], spec((64, 512), 'bfloat16'))):
            self.assertEqual(alternatives(miss), ())

    def test_flat_pointwise_only_accepts_matching_dense_storage(self):
        attrs = {'operation': 'sub', 'attributes': {'alpha': 1}}
        recipe = {'kind': 'pointwise', 'specs': [spec((1, 8, 32)), spec((1, 8, 32))],
                  'attrs': attrs}
        candidate, = alternatives(recipe)
        self.assertEqual(candidate['label'], 'flat_fp32_pointwise')
        self.assertEqual(alternatives(dict(recipe, specs=[spec((1, 8, 32)), spec((32,))])), ())
        self.assertEqual(alternatives(dict(recipe, attrs={'operation': 'sub', 'attributes': {'alpha': 2}})), ())


if __name__ == '__main__':
    unittest.main()
