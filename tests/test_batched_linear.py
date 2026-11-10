"""Metadata/geometry checks for the opt-in flattened batch-linear candidate."""
from math import prod
from types import SimpleNamespace
import unittest
from unittest.mock import patch
try:
    import torch
except ImportError:
    torch = None

from tplmachine.research.batched_linear import build_batched_linear, compile_batched_linear


def spec(shape):
    return {'shape': list(shape), 'dtype': 'bfloat16',
            'stride': [prod(shape[i+1:]) for i in range(len(shape))]}


def operands(batch=2, bias=True):
    return [spec((batch, 4, 8)), spec((6, 8))] + ([spec((6,))] if bias else [])


class BatchedLinear(unittest.TestCase):
    def test_bias_and_unbiased_metadata_use_two_dimensional_contraction(self):
        for batch in (1, 2):
            for bias in (False, True):
                values = operands(batch, bias)
                program = build_batched_linear(values, {})
                self.assertEqual(program.shape, (batch, 4, 6))
                self.assertEqual(program.dtype, 'bfloat16')
                self.assertIn('dpe.exec(%0,%1 -> [Rows, N])', program.dsl)
                self.assertEqual(program.dsl.count('write.to('), 1)
                renamed = [s | {'name': 'different FX name'} for s in values]
                self.assertEqual(program, build_batched_linear(renamed))

    @unittest.skipIf(torch is None, 'optional PyTorch')
    def test_flattened_geometry_keeps_fp32_bias_before_bf16_rounding(self):
        torch.manual_seed(2026)
        for batch in (1, 2):
            x = torch.randn(batch, 4, 8).bfloat16()
            weight, bias = torch.randn(6, 8).bfloat16(), torch.randn(6).bfloat16()
            actual = ((x.reshape(-1, 8).float() @ weight.float().T) + bias.float()).bfloat16().reshape(batch, 4, 6)
            expected = ((x.float() @ weight.float().T) + bias.float()).bfloat16()
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            self.assertEqual(build_batched_linear(operands(batch)).shape, tuple(expected.shape))

    def test_invalid_precision_layout_ranks_and_attributes_fail_closed(self):
        mutations = [(0, {'dtype': 'float32'}), (0, {'stride': [32, 1, 4]}),
                     (0, {'shape': [2, 4, 0]}), (0, {'shape': [2, True, 8]}),
                     (0, {'shape': [4, 8], 'stride': [8, 1]}),
                     (1, {'shape': [6, 7], 'stride': [7, 1]}),
                     (1, {'stride': [8, 1.0]}), (2, {'shape': [5]})]
        for index, change in mutations:
            values = operands()
            values[index].update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                build_batched_linear(values)
        for values in ([], operands()[:1], operands()+[spec((6,))], [None, spec((6, 8))]):
            with self.subTest(values=values), self.assertRaises(ValueError):
                build_batched_linear(values)
        for attrs in ([], False, {'bias': True}, {'alpha': 1}):
            with self.subTest(attrs=attrs), self.assertRaises(ValueError):
                build_batched_linear(operands(), attrs)

    def test_working_set_and_compute_budgets_precede_compilation(self):
        for shapes, message in (([(1, 1, 70_000_000), (1, 70_000_000)], 'working-set'),
                                ([(1, 2048, 2048), (2048, 2048)], 'contraction')):
            with self.subTest(shapes=shapes), patch('tplmachine.tcl_compiler.compile_source') as compiler:
                with self.assertRaisesRegex(ValueError, message):
                    compile_batched_linear([spec(shape) for shape in shapes])
                compiler.assert_not_called()

    def test_compiler_receives_ordered_original_abi_and_dense_output(self):
        sentinel = {'compilation': 'test-only'}
        with patch('tplmachine.tcl_compiler.compile_source',
                   return_value=SimpleNamespace(contract=sentinel)) as compiler:
            self.assertIs(compile_batched_linear(operands(), {}, artifact_root='/test/artifacts'), sentinel)
        source, contract = compiler.call_args.args
        self.assertEqual(source, build_batched_linear(operands()).dsl)
        self.assertEqual([s['shape'] for s in contract['inputs']], [[2, 4, 8], [6, 8], [6]])
        self.assertEqual([s['name'] for s in contract['inputs']], ['p0', 'p1', 'p2'])
        self.assertEqual(contract['outputs'], [{'name': 'y', 'shape': [2, 4, 6],
                                               'dtype': 'bfloat16', 'stride': [24, 6, 1]}])
        self.assertEqual(compiler.call_args.kwargs, {'artifact_root': '/test/artifacts'})


if __name__ == '__main__':
    unittest.main()
