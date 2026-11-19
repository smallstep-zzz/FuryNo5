import itertools
from math import prod
from types import SimpleNamespace
import unittest
from unittest.mock import patch

try:
    import torch
except ImportError:
    torch = None

from tplmachine.constant_padding import build_padding, compile_padding, padding_request
from tplmachine.tcl_layout import _strides


def spec(shape=(2, 3), dtype='float32', stride=None):
    return {'shape': list(shape), 'dtype': dtype,
            'stride': list(_strides(shape) if stride is None else stride)}


class ConstantPaddingTests(unittest.TestCase):
    def test_observed_qwen_contracts_use_two_dense_signatures_and_explicit_packing(self):
        for shape, padding, expected in (((1, 16, 16, 128), [0, 0, 0, 48], (1, 16, 64, 128)),
                                         ((1, 16, 16), [0, 48], (1, 16, 64))):
            program = build_padding([spec(shape)], {'padding': padding, 'value': 0.})
            self.assertEqual(program.shape, expected)
            self.assertEqual(program.dtype, 'float32')
            self.assertEqual(program.dsl.count(' = concat(['), 1)
            self.assertIn('full(0.0)', program.dsl)
            self.assertIn('tk.TensorOperation', program.dsl)
        with self.assertRaisesRegex(ValueError, 'pack strided'):
            build_padding([spec((1, 16, 16), stride=(256, 1, 16))], {'padding': [0, 48]})

    @unittest.skipIf(torch is None, 'optional PyTorch')
    def test_packed_concat_semantics_match_independent_torch_pad_for_ranks_and_axes(self):
        for rank, dtype, fill in itertools.product(range(1, 6), (torch.bfloat16, torch.float32), (0., -1., .5)):
            shape = (2, 3, 2, 1, 2)[:rank]
            x = (torch.arange(prod(shape), dtype=torch.float32) / 8).reshape(shape).to(dtype)
            padding = [width for dim in range(rank) for width in (dim % 2, 1)]
            program = build_padding([spec(shape, str(dtype).removeprefix('torch.'))], {'padding': padding, 'value': fill})
            expected = torch.nn.functional.pad(x, padding, value=fill)
            packed = x
            current = list(shape)
            for dim in reversed(range(rank)):
                left, right = padding[2*(rank-dim-1):2*(rank-dim-1)+2]
                prefix, suffix = prod(current[:dim]), prod(current[dim+1:])
                values = [torch.full((prefix, left, suffix), fill, dtype=dtype),
                          packed.reshape(prefix, current[dim], suffix),
                          torch.full((prefix, right, suffix), fill, dtype=dtype)]
                current[dim] += left + right
                packed = torch.cat(values, dim=1).reshape(current)
            self.assertEqual(program.shape, tuple(expected.shape))
            torch.testing.assert_close(packed, expected, rtol=0, atol=0)
            self.assertNotIn('torch.', program.dsl)
            self.assertNotIn('ve.exec', program.dsl)

    def test_requests_canonicalize_pad_modes_defaults_kwargs_and_constant_pad(self):
        value = object()
        def request(target='aten.pad.default', args=None, kwargs=None):
            return padding_request(SimpleNamespace(target=target, args=args if args is not None else (value, [0, 48]), kwargs=kwargs or {}))
        expected = ([value], {'padding': [0, 48], 'value': 0.})
        self.assertEqual(request(), expected)
        self.assertEqual(request(args=(value, [0, 48], 'constant', None)), expected)
        self.assertEqual(request(args=(value,), kwargs={'pad': [0, 48], 'value': 0.}), expected)
        self.assertEqual(request('aten.constant_pad_nd.default'), expected)
        self.assertEqual(request(args=(value, [0, 0, 0, 0], 'reflect', None)), ([value], {'padding': [0, 0, 0, 0], 'value': 0.}))
        self.assertEqual(request('aten.constant_pad_nd.default', (value, (0, 48), -1.)),
                         ([value], {'padding': [0, 48], 'value': -1.}))
        invalid = [('aten.pad.default', (), {}), ('aten.pad.default', (value,), {}),
                   ('aten.pad.default', (value, [0, 1], 'reflect'), {}),
                   ('aten.pad.default', (value, [0, 1], 'replicate'), {}),
                   ('aten.pad.default', (value, [0, 1], 'constant', 0., 1), {}),
                   ('aten.pad.default', (value, [0, 1]), {'pad': [0, 1]}),
                   ('aten.pad.default', (value, [0, 1], 'constant'), {'mode': 'constant'}),
                   ('aten.pad.default', (value, [0, 1]), {'out': None}),
                   ('aten.pad.default', (value, [0, True]), {}),
                   ('aten.pad.default', (value, [0, -1]), {}),
                   ('aten.pad.default', (value, [0]), {}),
                   ('aten.pad.default', (value, [0, 1]), {'value': True}),
                   ('aten.constant_pad_nd.default', (value, [0, 1]), {'mode': 'constant'}),
                   ('aten.constant_pad_nd.default', (value, [0, 1], None), {}),
                   ('aten.reflection_pad1d.default', (value, [0, 1]), {})]
        for target, args, kwargs in invalid:
            with self.subTest(target=target, args=args, kwargs=kwargs), self.assertRaises(ValueError):
                request(target, args, kwargs)

    def test_precision_literals_are_finite_and_exact_for_declared_dtype(self):
        for dtype in ('bfloat16', 'float32'):
            for value in (0, 1, -1, .5, 2.25, 1/128):
                program = build_padding([spec(dtype=dtype)], {'padding': [1, 1], 'value': value})
                self.assertIn('full(' + repr(float(value)) + ')', program.dsl)
            for value in (.1, float('nan'), float('inf'), -float('inf'), True, '0', None, 10**400):
                with self.subTest(dtype=dtype, value=str(value)[:30]), self.assertRaises(ValueError):
                    build_padding([spec(dtype=dtype)], {'padding': [1, 1], 'value': value})
        build_padding([spec()], {'padding': [0, 1], 'value': 257})
        with self.assertRaises(ValueError):
            build_padding([spec(dtype='bfloat16')], {'padding': [0, 1], 'value': 257})

    def test_shape_dtype_stride_attributes_and_padding_guards(self):
        invalid = [([], {'padding': [0, 1]}), ([spec(), spec()], {'padding': [0, 1]}),
                   ([spec(dtype='int32')], {'padding': [0, 1]}),
                   ([spec(dtype='float16')], {'padding': [0, 1]}),
                   ([spec(())], {'padding': []}), ([spec((1,)*6)], {'padding': [0, 1]}),
                   ([spec() | {'shape': [True, 3]}], {'padding': [0, 1]}),
                   ([spec() | {'shape': [2, 0]}], {'padding': [0, 1]}),
                   ([spec() | {'shape': [2, 'N']}], {'padding': [0, 1]}),
                   ([spec() | {'stride': [3]}], {'padding': [0, 1]}),
                   ([spec() | {'stride': [True, 1]}], {'padding': [0, 1]}),
                   ([spec() | {'stride': [-3, 1]}], {'padding': [0, 1]}),
                   ([spec()], {'padding': [0, 1, 0, 1, 0, 1]}),
                   ([spec()], {'padding': [0, 1, 0]}),
                   ([spec()], {'padding': [0, False]}),
                   ([spec()], {'padding': [0, -1]}),
                   ([spec()], {'padding': [0, 1.]}),
                   ([spec()], {'padding': [0, 1], 'mode': 'constant'}),
                   ([spec()], {})]
        for specs, attrs in invalid:
            with self.subTest(specs=specs, attrs=attrs), self.assertRaises(ValueError):
                build_padding(specs, attrs)

    def test_memory_bound_counts_input_fill_and_all_axis_intermediates(self):
        # Input + fill + two materializations exceed the cap even though output alone fits.
        with self.assertRaisesRegex(ValueError, '128 MiB'):
            build_padding([spec((4096, 4096))], {'padding': [0, 1]})
        with self.assertRaisesRegex(ValueError, '128 MiB'):
            build_padding([spec((1,))], {'padding': [0, 1 << 26]})
        with self.assertRaisesRegex(ValueError, '128 MiB'):
            build_padding([spec((1 << 25,))], {'padding': []})

    def test_empty_or_zero_padding_still_produces_dense_materialized_output(self):
        first = build_padding([spec((2, 1, 3), stride=(3, 99, 1))], {'padding': []})
        second = build_padding([spec((2, 1, 3))], {'padding': [0, 0]})
        self.assertEqual(first, second)
        self.assertEqual(first.shape, (2, 1, 3))
        self.assertIn('read(p0)', first.dsl)
        self.assertNotIn('concat([', first.dsl)

    def test_compile_contract_retains_external_abi_and_delegates_to_existing_compiler(self):
        source_spec = spec((1, 16, 16))
        token = object()
        with patch('tplmachine.tcl_compiler.compile_source', return_value=SimpleNamespace(contract=token)) as compile:
            result = compile_padding([source_spec], {'padding': [0, 48]}, artifact_root='private')
        self.assertIs(result, token)
        source, contract = compile.call_args.args
        self.assertEqual(contract['inputs'], [source_spec | {'name': 'p0', 'kind': 'user_input', 'user_index': 0}])
        self.assertEqual(contract['outputs'], [{'name': 'y', 'shape': [1, 16, 64], 'dtype': 'float32', 'stride': [1024, 64, 1]}])
        self.assertEqual(contract['source_identity'], {'kind': 'public-constant-padding-family', 'padding': [0, 48], 'value': 0.})
        self.assertEqual(compile.call_args.kwargs, {'artifact_root': 'private'})
        self.assertIn('constant_padding<', source)


if __name__ == '__main__':
    unittest.main()
