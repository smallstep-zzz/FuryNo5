"""Exact compile-time preparation descriptions; no SDK/NPU required."""
import math
from types import SimpleNamespace
import unittest
from unittest.mock import patch
try:
    import torch
except ImportError:
    torch = None

from tplmachine.prepared_constants import canonical_constant, build_prepared_constant, compile_prepared_constant


@unittest.skipIf(torch is None, 'optional PyTorch')
class PreparedConstants(unittest.TestCase):
    def test_uniform_values_and_scalars_preserve_source_dtype_and_bits(self):
        for dtype, value in ((torch.bfloat16, -0.0), (torch.float32, 1.25),
                             (torch.int32, -(1 << 31)), (torch.int64, (1 << 31)-1)):
            for shape in ((), (1,), (2, 3)):
                tensor = torch.full(shape, value, dtype=dtype)
                attrs = canonical_constant(tensor)
                self.assertEqual(attrs['shape'], list(shape))
                self.assertEqual(attrs['dtype'], str(dtype).removeprefix('torch.'))
                self.assertEqual(attrs['mode'], 'full')
                self.assertEqual(attrs['value'], tensor.reshape(-1)[0].item())
                program = build_prepared_constant([], attrs)
                self.assertEqual(program.shape, shape)
                self.assertEqual(program.dtype, attrs['dtype'])
                if value == 0:
                    self.assertEqual(math.copysign(1, attrs['value']), -1)

    def test_only_exact_integer_unit_aranges_are_supported(self):
        for dtype in (torch.int32, torch.int64):
            tensor = torch.arange(-7, 9, dtype=dtype).reshape(1, 16)
            attrs = canonical_constant(tensor)
            self.assertEqual(attrs, {'shape': [1, 16], 'dtype': str(dtype).removeprefix('torch.'),
                                     'mode': 'iota', 'start': -7})
            self.assertEqual(build_prepared_constant([], attrs).shape, (1, 16))
        for value in (torch.tensor([0., 1., 2.]), torch.tensor([0, 2, 4]),
                      torch.tensor([0.0, -0.0]), torch.tensor([0, 1, 0])):
            with self.subTest(value=value), self.assertRaises(ValueError):
                canonical_constant(value)

    def test_bool_nonfinite_gradients_views_empty_and_oversize_fail_closed(self):
        for value in (torch.ones(1, dtype=torch.bool), torch.ones(1, dtype=torch.float64),
                      torch.tensor([float('inf')]), torch.ones(1, requires_grad=True),
                      torch.ones(2, 3).t(), torch.empty(0), torch.ones(32769, dtype=torch.bfloat16),
                      torch.tensor([1 << 31], dtype=torch.int64),
                      torch.arange(1 << 33, (1 << 33)+2, dtype=torch.int64)):
            with self.subTest(shape=value.shape, dtype=value.dtype), self.assertRaises(ValueError):
                canonical_constant(value)

    def test_metadata_guards_reject_casts_overflow_and_unknown_attributes(self):
        base = {'shape': [2, 3], 'dtype': 'float32', 'mode': 'full', 'value': 1.0}
        changes = [{'value': 1.00000001}, {'value': float('nan')}, {'value': True},
                   {'dtype': 'bfloat16', 'value': 1.0009765625},
                   {'dtype': 'int32', 'value': 1 << 31}, {'dtype': 'int64', 'value': 1 << 63},
                   {'dtype': 'int64', 'value': 1.0}, {'dtype': 'bool'}, {'dtype': []}, {'shape': [0]},
                   {'shape': [True]}, {'shape': [1.0]}, {'shape': [16385]},
                   {'mode': 'other'}, {'unknown': 1}]
        for change in changes:
            with self.subTest(change=change), self.assertRaises(ValueError):
                build_prepared_constant([], base | change)
        with self.assertRaises(ValueError):
            build_prepared_constant([{}], base)
        with self.assertRaises(ValueError):
            build_prepared_constant([], {'shape': [2], 'dtype': 'int32', 'mode': 'iota', 'start': (1 << 31)-1})

    def test_compiler_contract_marks_preparation_and_keeps_scalar_metadata(self):
        attrs = canonical_constant(torch.tensor(0.0, dtype=torch.bfloat16))
        sentinel = {'compilation': 'test-only'}
        with patch('tplmachine.tcl_compiler.compile_source',
                   return_value=SimpleNamespace(contract=sentinel)) as compiler:
            self.assertIs(compile_prepared_constant([], attrs, artifact_root='/test/artifacts'), sentinel)
        source, contract = compiler.call_args.args
        self.assertIn('reshape(x)', source)
        self.assertEqual(contract['inputs'], [])
        self.assertEqual(contract['outputs'], [{'name': 'y', 'shape': [], 'dtype': 'bfloat16', 'stride': []}])
        self.assertEqual(contract['execution_kind'], 'static_value_preparation')
        self.assertEqual(contract['source_identity']['operation'], 'prepared_constant')
        self.assertEqual(compiler.call_args.kwargs, {'artifact_root': '/test/artifacts'})


if __name__ == '__main__':
    unittest.main()
