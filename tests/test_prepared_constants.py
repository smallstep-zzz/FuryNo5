"""Exact compile-time preparation descriptions; no SDK/NPU required."""
import math
from types import SimpleNamespace
import unittest
from unittest.mock import patch
try:
    import torch
except ImportError:
    torch = None

from tplmachine.prepared_constants import canonical_constant, build_prepared_constant, compile_prepared_constant, metadata_full_request


@unittest.skipIf(torch is None, 'optional PyTorch')
class PreparedConstants(unittest.TestCase):
    def test_coordinate_tables_retain_exact_axes_beyond_flat_run_limit(self):
        y, x = torch.meshgrid(torch.linspace(0, 23, 24), torch.linspace(0, 23, 24), indexing='ij')
        value = ((torch.stack((x, y), dim=-1) + 0.5) / 24).unsqueeze(0)
        attrs = canonical_constant(value, allow_literal=True)
        self.assertEqual(attrs['mode'], 'coordinate_table')
        self.assertEqual([p['axis'] for p in attrs['planes']], [2, 1])
        for i, plane in enumerate(attrs['planes']):
            vector = torch.tensor([v for count, v in plane['runs'] for _ in range(count)])
            view = [1] * (value.ndim - 1)
            view[plane['axis']] = vector.numel()
            torch.testing.assert_close(vector.reshape(view).expand(value.shape[:-1]), value[..., i],
                                       atol=0, rtol=0)
        program = build_prepared_constant([], attrs)
        self.assertEqual(program.shape, tuple(value.shape))
        self.assertIn('concat([col0, col1])', program.dsl)
        with self.assertRaises(ValueError):
            build_prepared_constant([], attrs | {'planes': attrs['planes'][:1]})
        value[0, 0, 0, 0] = -1.
        with self.assertRaises(ValueError):
            canonical_constant(value, allow_literal=True)

    def test_exact_fp32_frequency_table_and_axis_table(self):
        vector = torch.tensor([1.0, 1.0, 0.5, 0.5, -0.0], dtype=torch.float32)
        value = vector[None, :, None].expand(3, -1, 2).contiguous()
        attrs = canonical_constant(value, allow_literal=True)
        self.assertEqual((attrs['mode'], attrs['axis']), ('literal', 1))
        self.assertEqual([run[0] for run in attrs['runs']], [2, 2, 1])
        self.assertEqual(math.copysign(1, attrs['runs'][-1][-1]), -1)
        program = build_prepared_constant([], attrs)
        self.assertEqual(program.shape, tuple(value.shape))
        self.assertIn('broadcast_to=[A0, A1, A2]', program.dsl)
        with self.assertRaises(ValueError):
            build_prepared_constant([], attrs | {'runs': attrs['runs'][:-1]})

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

    def test_exact_integer_unit_aranges_are_supported(self):
        for dtype in (torch.int32, torch.int64):
            tensor = torch.arange(-7, 9, dtype=dtype).reshape(1, 16)
            attrs = canonical_constant(tensor)
            self.assertEqual(attrs, {'shape': [1, 16], 'dtype': str(dtype).removeprefix('torch.'),
                                     'mode': 'iota', 'start': -7})
            self.assertEqual(build_prepared_constant([], attrs).shape, (1, 16))
        for value in (torch.tensor([0, 2, 4]),
                      torch.tensor([0.0, -0.0]), torch.tensor([0, 1, 0])):
            with self.subTest(value=value), self.assertRaises(ValueError):
                canonical_constant(value)

    def test_fp32_integer_aranges_preserve_bits_and_use_explicit_tcl_conversion(self):
        for start, length in ((0, 16), (-7, 16), (-(1 << 24), 2), ((1 << 24)-2, 2)):
            value = torch.arange(start, start+length, dtype=torch.float32).reshape(1, length)
            attrs = canonical_constant(value)
            self.assertEqual(attrs, {'shape': [1, length], 'dtype': 'float32', 'mode': 'iota', 'start': start})
            source = build_prepared_constant([], attrs).dsl
            self.assertIn('x: [Flat]/i32 = arange(', source)
            self.assertIn('ve.exec(%0 to_f31)', source)
            self.assertIn('write.to([Flat]/f32)', source)

    def test_fp32_iota_rejects_nonunit_values_signed_zero_and_inexact_bounds(self):
        for value in (torch.tensor([0.5, 1.5]), torch.tensor([0., 2.]),
                      torch.tensor([-0., 1.]), torch.tensor([0., 1., 3.]),
                      torch.arange((1 << 24)-1, (1 << 24)+3, dtype=torch.float32),
                      torch.arange(4, dtype=torch.bfloat16)):
            with self.subTest(value=value), self.assertRaises(ValueError):
                canonical_constant(value)
        for start in (True, 1.0, -(1 << 24)-1, (1 << 24)-1, (1 << 31)-1):
            with self.subTest(start=start), self.assertRaises(ValueError):
                build_prepared_constant([], {'shape': [2], 'dtype': 'float32', 'mode': 'iota', 'start': start})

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
                   {'shape': [True]}, {'shape': [1.0]}, {'shape': [(16 << 20)//4+1]},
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

    def test_fp32_iota_contract_remains_inputless_static_preparation(self):
        attrs = canonical_constant(torch.arange(16, dtype=torch.float32))
        with patch('tplmachine.tcl_compiler.compile_source', return_value=SimpleNamespace(contract={})) as compiler:
            compile_prepared_constant([], attrs)
        contract = compiler.call_args.args[1]
        self.assertEqual(contract['inputs'], [])
        self.assertEqual(contract['execution_kind'], 'static_value_preparation')
        self.assertEqual(contract['outputs'][0]['dtype'], 'float32')

    def test_static_integer_positions_cast_prepare_as_fp32_without_runtime_input(self):
        from tplmachine.edf_export import bind_exported
        from tplmachine.static_values import collect_static_values
        class Positions(torch.nn.Module):
            def forward(self, x):
                return torch.arange(x.shape[1]).reshape(1, -1, 1).to(torch.float32)
        args = (torch.ones(1, 16),)
        ep = torch.export.export(Positions(), args, strict=False)
        values, provenance = collect_static_values(ep, bind_exported(ep, args), with_provenance=True)
        name = ep.graph_signature.output_specs[0].arg.name
        self.assertEqual(canonical_constant(values[name]),
                         {'shape': [1, 16, 1], 'dtype': 'float32', 'mode': 'iota', 'start': 0})
        self.assertEqual(provenance[name]['buffer_dependencies'], [])

    def test_axis_iota_exact_bits_cover_broadcast_axes_and_integer_bounds(self):
        for dtype in (torch.float32, torch.int32):
            for shape, axis in (((3, 1, 16, 1), 2), ((16, 2, 3), 0), ((2, 3, 16), 2)):
                for start in (0, -7):
                    view = [shape[axis] if i == axis else 1 for i in range(len(shape))]
                    value = torch.arange(start, start+shape[axis], dtype=dtype).reshape(view).expand(shape).contiguous()
                    attrs = canonical_constant(value)
                    self.assertEqual(attrs, {'shape': list(shape), 'dtype': str(dtype).removeprefix('torch.'),
                                             'mode': 'axis_iota', 'axis': axis, 'start': start})
                    source = build_prepared_constant([], attrs).dsl
                    self.assertIn('broadcast_to=[', source)
                    self.assertEqual('to_f31' in source, dtype == torch.float32)
                    self.assertNotIn('/i64', source)
        # A flat candidate's stop would exceed the exact range; the axis stop does not.
        for start in (-(1 << 24), (1 << 24)-2):
            value = torch.arange(start, start+2, dtype=torch.float32).reshape(1, 2).expand(3, 2).contiguous()
            self.assertEqual(canonical_constant(value)['mode'], 'axis_iota')

    def test_axis_iota_rejects_nonunit_corruption_signed_zero_and_unsupported_contracts(self):
        value = torch.arange(16, dtype=torch.float32).reshape(1, 1, 16, 1).expand(3, 1, 16, 1).contiguous()
        for change in ('one_value', 'signed_zero', 'nonunit', 'fractional'):
            bad = value.clone()
            if change == 'one_value':bad[1, 0, 7, 0] += 1
            if change == 'signed_zero':bad[1, 0, 0, 0] = -0.
            if change == 'nonunit':bad *= 2
            if change == 'fractional':bad += .5
            with self.subTest(change=change), self.assertRaises(ValueError):canonical_constant(bad)
        base = {'mode': 'axis_iota', 'shape': [3, 1, 16, 1], 'dtype': 'float32', 'axis': 2, 'start': 0}
        for change in ({'axis': True}, {'axis': -1}, {'axis': 4}, {'dtype': 'int64'},
                       {'dtype': 'bfloat16'}, {'start': 0.0}, {'start': (1 << 24)-1},
                       {'shape': [3, 1, 16384, 1]}, {'unknown': 1}):
            with self.subTest(change=change), self.assertRaises(ValueError):build_prepared_constant([], base | change)

    def test_static_position_broadcast_chain_uses_axis_iota_without_runtime_values(self):
        from tplmachine.edf_export import bind_exported
        from tplmachine.static_values import collect_static_values
        class Positions(torch.nn.Module):
            def forward(self, runtime):
                positions = torch.arange(runtime.shape[1]).view(1, 1, -1).expand(4, 1, -1)
                return positions[:3].expand(3, 1, -1).unsqueeze(-1).float()
        args = (torch.zeros(1, 16),)
        ep = torch.export.export(Positions(), args, strict=False)
        values, provenance = collect_static_values(ep, bind_exported(ep, args), with_provenance=True)
        name = ep.graph_signature.output_specs[0].arg.name
        self.assertEqual(canonical_constant(values[name]),
                         {'shape': [3, 1, 16, 1], 'dtype': 'float32', 'mode': 'axis_iota', 'axis': 2, 'start': 0})
        self.assertEqual(provenance[name]['buffer_dependencies'], [])


@unittest.skipIf(torch is None, 'optional PyTorch')
class MetadataFullConstructors(unittest.TestCase):
    def node(self, name, shape=(2, 3), *, dtype=None, kwargs=None, reference=False):
        from torch._subclasses.fake_tensor import FakeTensorMode
        dtype = dtype or torch.float32
        graph = torch.fx.Graph()
        with FakeTensorMode():
            metadata = torch.empty(shape, dtype=dtype)
        source = graph.placeholder('x')
        source.meta['val'] = metadata
        args = (source,) if reference else (list(shape),)
        node = graph.call_function(getattr(torch.ops.aten, name).default, args,
                                   {'dtype': dtype, 'device': torch.device('cpu')} | (kwargs or {}))
        node.meta['val'] = metadata
        return node

    def test_constructor_requests_ignore_changed_input_values_and_allocate_no_tensor(self):
        from contextlib import ExitStack
        class Constructors(torch.nn.Module):
            def forward(self, x):
                return (torch.zeros(x.shape, dtype=torch.bfloat16), torch.ones(x.shape),
                        torch.full(x.shape, 3, dtype=torch.float32), x.new_zeros([3, 2]),
                        x.new_ones([], dtype=torch.bfloat16), x.new_full([2], -0.0),
                        torch.zeros_like(x), torch.ones_like(x, dtype=torch.bfloat16),
                        torch.full_like(x, 1.25))
        model = Constructors()
        ep = torch.export.export(model, (torch.ones(2, 3),), strict=False)
        output_names = [s.arg.name for s in ep.graph_signature.output_specs]
        nodes = {n.name: n for n in ep.graph.nodes}
        with ExitStack() as stack:
            for name in ('empty', 'zeros', 'ones', 'full', 'zeros_like', 'ones_like', 'full_like'):
                stack.enter_context(patch('torch.'+name, side_effect=AssertionError('metadata request allocated a tensor')))
            requests = [metadata_full_request(nodes[name]) for name in output_names]
        for changed in (torch.full((2, 3), -100.0), torch.full((2, 3), float('nan'))):
            for attrs, actual, name in zip(requests, model(changed), output_names):
                self.assertEqual(metadata_full_request(nodes[name]), attrs)
                expected = torch.full(attrs['shape'], attrs['value'], dtype=getattr(torch, attrs['dtype']))
                self.assertTrue(torch.equal(actual.reshape(-1).view(torch.uint8), expected.reshape(-1).view(torch.uint8)))
        self.assertEqual(math.copysign(1, requests[5]['value']), -1)

    def test_large_full_metadata_stays_allocation_free_and_iota_scan_budget_stays_small(self):
        for name, shape, reference in (('zeros', (1, 16, 128, 128), False),
                                       ('zeros_like', (1, 16, 1, 64, 128), True),
                                       ('ones', ((16 << 20)//4,), False)):
            node = self.node(name, shape, reference=reference)
            with patch('torch.empty', side_effect=AssertionError('allocated a tensor')):
                attrs = metadata_full_request(node)
                program = build_prepared_constant([], attrs)
            self.assertEqual(attrs['shape'], list(shape))
            self.assertEqual(program.dtype, 'float32')
            self.assertLess(len(program.dsl), 1000)
        with self.assertRaises(ValueError):
            canonical_constant(torch.ones(16385))
        with self.assertRaises(ValueError):
            build_prepared_constant([], {'shape': [16385], 'dtype': 'float32', 'mode': 'iota', 'start': 0})
        with self.assertRaises(ValueError):
            metadata_full_request(self.node('zeros', ((16 << 20)//4+1,)))

    def test_unknown_options_and_nonliteral_or_mismatched_contracts_fail_closed(self):
        for options in ({'dtype': torch.bfloat16}, {'dtype': torch.tensor(1)},
                        {'device': 'cuda'}, {'device': 'invalid'}, {'pin_memory': True},
                        {'pin_memory': 0}, {'layout': torch.sparse_coo},
                        {'non_blocking': False}, {'requires_grad': False}, {'unknown': 1}):
            node = self.node('zeros')
            node.kwargs = dict(node.kwargs) | options
            with self.subTest(options=options), self.assertRaises(ValueError):
                metadata_full_request(node)
        node = self.node('zeros_like', reference=True, kwargs={'memory_format': torch.channels_last})
        with self.assertRaises(ValueError):metadata_full_request(node)
        node = self.node('zeros')
        node.args = ([3, 2],)
        with self.assertRaises(ValueError):metadata_full_request(node)
        node = self.node('full')
        node.args = (node.args[0], next(n for n in node.graph.nodes if n.op == 'placeholder'))
        with self.assertRaises(ValueError):metadata_full_request(node)
        node = self.node('zeros')
        node.target = torch.ops.aten.empty.memory_format
        with self.assertRaises(ValueError):metadata_full_request(node)

    def test_output_dtype_layout_device_and_gradient_metadata_are_guarded(self):
        from torch._subclasses.fake_tensor import FakeTensorMode
        with FakeTensorMode():
            invalid = [torch.empty(2, 3, dtype=torch.int64), torch.empty(2, 3, dtype=torch.float64),
                       torch.empty(2, 3, requires_grad=True), torch.empty(2, 3).t(),
                       torch.empty(2, 3, device='meta'), torch.empty(0), torch.empty(1, 1, 1, 1, 1, 1),
                       torch.empty(2, 3, layout=torch.sparse_coo)]
        for metadata in invalid:
            node = self.node('zeros', metadata.shape)
            node.meta['val'] = metadata
            with self.subTest(dtype=metadata.dtype, shape=metadata.shape), self.assertRaises(ValueError):
                metadata_full_request(node)


if __name__ == '__main__':
    unittest.main()
