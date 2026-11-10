"""Metadata admission and compiler binding tests; no SDK or NPU required."""
import copy
from math import prod
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tplmachine.batched_matmul import build_batched_matmul, compile_batched_matmul


def spec(shape):
    return {'shape': list(shape), 'dtype': 'bfloat16',
            'stride': [prod(shape[i+1:]) for i in range(len(shape))]}


def operands():
    return [spec((2, 3, 4, 8)), spec((2, 3, 8, 6))]


class BatchedMatmul(unittest.TestCase):
    def test_independent_batch_axes_and_output_metadata(self):
        for prefix in ((2, 3), (1, 2, 3), (2, 2), (1, 1, 1)):
            values = [spec(prefix + (4, 8)), spec(prefix + (8, 6))]
            program = build_batched_matmul(values, {})
            self.assertEqual(program.shape, prefix + (4, 6))
            self.assertEqual(program.dtype, 'bfloat16')
            axes = [f'B{i}' for i in range(len(prefix))] + ['M', 'N']
            self.assertIn('dpe.exec(%0,%1 -> [' + ', '.join(axes) + '])', program.dsl)
            self.assertNotIn('reshape(', program.dsl)

    def test_binding_names_do_not_change_semantics_or_mutate_inputs(self):
        values = operands()
        original = copy.deepcopy(values)
        program = build_batched_matmul(values)
        renamed = [v | {'name': 'different/FX name', 'kind': 'parameter'} for v in values]
        self.assertEqual(program, build_batched_matmul(renamed))
        self.assertEqual(values, original)

    def test_broadcasting_ranks_and_contraction_mismatch_fail_closed(self):
        cases = [((2, 3, 4, 8), (1, 3, 8, 6)),
                 ((2, 1, 4, 8), (2, 3, 8, 6)),
                 ((2, 3, 4, 8), (2, 3, 7, 6)),
                 ((2, 3, 4, 8), (1, 2, 3, 8, 6)),
                 ((3, 4, 8), (3, 8, 6)),
                 ((1, 1, 2, 3, 4, 8), (1, 1, 2, 3, 8, 6))]
        for left, right in cases:
            with self.subTest(left=left, right=right), self.assertRaises(ValueError):
                build_batched_matmul([spec(left), spec(right)])

    def test_bad_tensor_metadata_and_attributes_are_rejected(self):
        changes = [{'dtype': 'float32'}, {'dtype': 'bf16'},
                   {'shape': [2, 3, 0, 8]}, {'shape': [2, 3, -4, 8]},
                   {'shape': [2, 3, True, 8]}, {'shape': [2, 3, 4.0, 8]},
                   {'shape': 'invalid'}, {'stride': [96, 32, 1, 4]},
                   {'stride': [96, 32, 8]}, {'stride': [96, 32, 8, True]},
                   {'stride': [96, 32, 8, 1.0]}, {'stride': None}]
        for change in changes:
            with self.subTest(change=change), self.assertRaises(ValueError):
                build_batched_matmul([operands()[0] | change, operands()[1]])
        for values in (None, [], operands()[:1], operands() + operands()[:1],
                       [None, operands()[1]], [{'shape': [2, 3, 4, 8]}, operands()[1]]):
            with self.subTest(values=values), self.assertRaises(ValueError):
                build_batched_matmul(values)
        for attrs in ({'transpose': False}, {'alpha': 1}, [], False, 'invalid'):
            with self.subTest(attrs=attrs), self.assertRaises(ValueError):
                build_batched_matmul(operands(), attrs)

    def test_memory_and_compute_budgets_do_not_allocate_tensors(self):
        cases = [((1, 1, 4096, 1), (1, 1, 1, 8192), 'working-set'),
                 ((1, 1, 1, 70_000_000), (1, 1, 70_000_000, 1), 'working-set'),
                 ((1, 1, 2048, 2048), (1, 1, 2048, 2048), 'contraction')]
        for left, right, reason in cases:
            with self.subTest(left=left, right=right), self.assertRaisesRegex(ValueError, reason):
                build_batched_matmul([spec(left), spec(right)])

    def test_compile_preserves_ordered_dense_contract_and_retention_root(self):
        values = [dict(s, shape=tuple(s['shape']), stride=tuple(s['stride'])) for s in operands()]
        contract = {'compilation': 'test-only'}
        with patch('tplmachine.tcl_compiler.compile_source',
                   return_value=SimpleNamespace(contract=contract)) as compiler:
            self.assertIs(compile_batched_matmul(values, {}, artifact_root='/test/artifacts'), contract)
        source, base = compiler.call_args.args
        self.assertEqual(source, build_batched_matmul(values).dsl)
        self.assertEqual([s['name'] for s in base['inputs']], ['p0', 'p1'])
        self.assertEqual([s['user_index'] for s in base['inputs']], [0, 1])
        self.assertEqual([s['shape'] for s in base['inputs']], [s['shape'] for s in operands()])
        self.assertEqual(base['outputs'], [{'name': 'y', 'shape': [2, 3, 4, 6],
                                           'dtype': 'bfloat16', 'stride': [72, 24, 6, 1]}])
        self.assertEqual(base['source_identity']['accumulator_dtype'], 'float32')
        self.assertEqual(compiler.call_args.kwargs, {'artifact_root': '/test/artifacts'})

    def test_size_one_axis_stride_does_not_change_addresses(self):
        values = operands()
        baseline = build_batched_matmul(values).dsl
        for spec in values:
            for axis, size in enumerate(spec['shape']):
                if size == 1:
                    spec['stride'][axis] = 0
        self.assertEqual(build_batched_matmul(values).dsl, baseline)
        values[0]['stride'][-1] = 2
        with self.assertRaises(ValueError):build_batched_matmul(values)

    def test_invalid_metadata_never_reaches_compiler(self):
        values = operands()
        values[1]['dtype'] = 'float32'
        with patch('tplmachine.tcl_compiler.compile_source') as compiler:
            with self.assertRaises(ValueError):
                compile_batched_matmul(values)
        compiler.assert_not_called()


if __name__ == '__main__':
    unittest.main()
