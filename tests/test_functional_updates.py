"""Metadata and public-source checks; compiler/NPU acceptance is separate."""
import itertools
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tplmachine.functional_updates import (
    TARGETS, build_functional_update, compile_functional_update, functional_update_request)
from tplmachine.tcl_layout import _strides

try:
    import torch
except ImportError:
    torch = None


def spec(shape, dtype='bfloat16'):
    return {'shape': list(shape), 'dtype': dtype, 'stride': list(_strides(shape))}


class FunctionalUpdates(unittest.TestCase):
    def test_static_scatter_uses_one_bounded_slice_concat_family(self):
        inputs = [spec((2, 5, 8)), spec((2, 8))]
        program = build_functional_update('select_scatter', inputs, {'dim': -2, 'index': -2})
        self.assertEqual(program.shape, (2, 5, 8))
        self.assertEqual(program.output_stride, (40, 8, 1))
        self.assertIn('slice(base, D, 0)', program.dsl)
        self.assertIn('slice(base, D, 4)', program.dsl)
        self.assertIn('concat([before, middle, after])', program.dsl)
        self.assertNotIn('ve.exec', program.dsl)
        self.assertIn('no_input_mutation', program.storage_contract)
        self.assertEqual(program, build_functional_update('select_scatter',
            [s | {'name': 'unrelated_capture_name'} for s in inputs], {'dim': 1, 'index': 3}))

    def test_edges_and_full_replacement_never_create_empty_tcl_axes(self):
        for operation, source, attrs in (
                ('select_scatter', (2, 8), {'dim': 1, 'index': 0}),
                ('select_scatter', (2, 8), {'dim': 1, 'index': 4}),
                ('slice_scatter', (2, 5, 8), {}),
                ('slice_scatter', (2, 2, 8), {'dim': 1, 'start': 3, 'end': 100}),
                ('slice_scatter', (2, 2, 8), {'dim': 1, 'start': -100, 'end': 2})):
            if not attrs:
                attrs = {'dim': 1}
            with self.subTest(operation=operation, attrs=attrs):
                program = build_functional_update(operation, [spec((2, 5, 8)), spec(source)], attrs)
                self.assertNotIn('=0', program.dsl)
                self.assertNotIn('[]/', program.dsl)
                self.assertEqual(program.shape, (2, 5, 8))

    def test_scatter_flattens_prefix_and_suffix_but_keeps_original_abi(self):
        for shape, dim in (((2, 3, 4), 0), ((2, 3, 4), 2), ((2, 1, 4), 1),
                           ((1, 16, 1, 64, 64), 3)):
            for operation in ('select_scatter', 'slice_scatter'):
                source = shape[:dim] + (() if operation == 'select_scatter' else (1,)) + shape[dim+1:]
                attrs = {'dim': dim, **({'index': 0} if operation == 'select_scatter' else {'start': 0, 'end': 1})}
                with self.subTest(shape=shape, dim=dim, operation=operation):
                    program = build_functional_update(operation, [spec(shape), spec(source)], attrs)
                    prefix = 1
                    for n in shape[:dim]:
                        prefix *= n
                    suffix = 1
                    for n in shape[dim+1:]:
                        suffix *= n
                    self.assertIn(f'L={prefix}, D={shape[dim]}, R={suffix}', program.dsl)
                    self.assertIn('base: [L, D, R]/bf16 = reshape(p0)', program.dsl)
                    self.assertIn('middle: [L, U, R]/bf16 = reshape(p1)', program.dsl)
                    self.assertIn('packed_y: [L, D, R]/bf16 = tk.TensorOperation(', program.dsl)
                    axes = ', '.join(f'A{i}' for i in range(len(shape)))
                    self.assertIn(f'p0: [{axes}]/bf16', program.dsl)
                    self.assertIn(f'y: [{axes}]/bf16 = reshape(packed_y)', program.dsl)
                    self.assertEqual(program.shape, shape)
                    self.assertEqual(program.output_stride, _strides(shape))

    def test_copy_reads_source_preserves_destination_contract_without_arithmetic(self):
        for dtype in ('bfloat16', 'float32'):
            program = build_functional_update('copy', [spec((2, 8), dtype)] * 2)
            self.assertEqual(program.shape, (2, 8))
            self.assertEqual(program.dtype, dtype)
            self.assertIn('read(p1)', program.dsl)
            self.assertNotIn('read(p0)', program.dsl)
            self.assertNotIn('ve.exec', program.dsl)
        with self.assertRaisesRegex(ValueError, 'matching dtype'):
            build_functional_update('copy', [spec((2, 8)), spec((2, 8), 'float32')])
        with self.assertRaisesRegex(ValueError, 'broadcasting'):
            build_functional_update('copy', [spec((2, 8)), spec((8,))])

    def test_rejects_views_aliases_mutation_scalars_and_unqualified_attributes(self):
        original = spec((2, 8))
        for change in ({'stride': [1, 2]}, {'stride': [8]}, {'stride': [True, 1]},
                       {'shape': [0, 8]}, {'dtype': 'int32'}, {'alias': 'input0'},
                       {'mutation': 'write'}, {'offset': 1}, {'shape': [], 'stride': []}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                build_functional_update('copy', [original | change, original])
        cases = [('copy', {'non_blocking': True}), ('copy', {'non_blocking': 0}),
                 ('copy_', {}), ('copy', {'alias': False}), ('select_scatter', {'dim': 1}),
                 ('select_scatter', {'dim': 1, 'index': 8}),
                 ('select_scatter', {'dim': True, 'index': 1}),
                 ('slice_scatter', {'dim': 1, 'step': 2}),
                 ('slice_scatter', {'dim': 1, 'start': 4, 'end': 4}),
                 ('slice_scatter', {'dim': 1, 'start': False})]
        for operation, attrs in cases:
            with self.subTest(operation=operation, attrs=attrs), self.assertRaises(ValueError):
                build_functional_update(operation, [original, original], attrs)
        with self.assertRaisesRegex(ValueError, '128 MiB'):
            build_functional_update('copy', [spec((4096, 4096))] * 2)

    def test_compile_uses_ordered_public_contract_and_keeps_both_inputs(self):
        inputs = [spec((2, 8)), spec((2, 8))]
        expected = {'compiled': 'metadata'}
        with patch('tplmachine.tcl_compiler.compile_source', return_value=SimpleNamespace(contract=expected)) as compiler:
            self.assertIs(compile_functional_update(inputs, {'operation': 'copy'}, artifact_root='/tmp/unused'), expected)
        source, base = compiler.call_args.args
        self.assertEqual([s['name'] for s in base['inputs']], ['p0', 'p1'])
        self.assertEqual([s['user_index'] for s in base['inputs']], [0, 1])
        self.assertEqual(base['outputs'], [{'name': 'y', **spec((2, 8))}])
        self.assertEqual(base['source_identity']['operation'], 'copy')
        self.assertEqual(source, build_functional_update('copy', inputs).dsl)

    def test_request_canonicalizes_positional_attributes_and_rejects_duplicates(self):
        for target, operation in TARGETS.items():
            attrs = {'copy': (False,), 'select_scatter': (-1, 3),
                     'slice_scatter': (-1, 1, 3, 1)}[operation]
            inputs, actual = functional_update_request(SimpleNamespace(target=target, args=('dest', 'src', *attrs), kwargs={}))
            self.assertEqual(inputs, ['dest', 'src'])
            self.assertEqual(tuple(actual.values()), attrs)
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            functional_update_request(SimpleNamespace(target='aten.copy.default', args=('dest', 'src', False), kwargs={'non_blocking': False}))


@unittest.skipIf(torch is None, 'optional PyTorch')
class TorchFunctionalUpdateMetadata(unittest.TestCase):
    def test_flattened_scatter_keeps_byte_order_for_edge_axes_and_singletons(self):
        from math import prod
        for shape, dtype in itertools.product(((2, 3), (2, 1, 4), (1, 2, 1, 3, 4)), (torch.bfloat16, torch.float32)):
            dest = torch.arange(prod(shape), dtype=torch.float32).to(dtype).reshape(shape)
            for dim, extent in enumerate(shape):
                for operation in ('select_scatter', 'slice_scatter'):
                    for index in {0, extent-1}:
                        source_shape = shape[:dim] + (() if operation == 'select_scatter' else (1,)) + shape[dim+1:]
                        src = torch.arange(prod(source_shape), dtype=torch.float32).to(dtype).reshape(source_shape).neg()
                        sentinels = torch.tensor([float('nan'), float('inf'), -0.0, 0.0], dtype=dtype)
                        src.reshape(-1)[:min(src.numel(), 4)] = sentinels[:min(src.numel(), 4)]
                        attrs = {'dim': dim, **({'index': index} if operation == 'select_scatter' else {'start': index, 'end': index+1})}
                        program = build_functional_update(operation, [spec(shape, str(dtype).removeprefix('torch.')), spec(source_shape, str(dtype).removeprefix('torch.'))], attrs)
                        expected = getattr(torch, operation)(dest, src, **attrs)
                        base = dest.reshape(prod(shape[:dim]), extent, prod(shape[dim+1:]))
                        middle = src.reshape(base.shape[0], 1, base.shape[2])
                        actual = torch.cat((base[:, :index], middle, base[:, index+1:]), dim=1).reshape(program.shape)
                        bits = torch.int16 if dtype == torch.bfloat16 else torch.int32
                        self.assertTrue(torch.equal(actual.view(bits), expected.view(bits)), (shape, dim, operation, index))

    def test_select_and_slice_metadata_match_torch_across_static_shapes(self):
        count = 0
        for shape, dtype in itertools.product(((2, 5), (2, 3, 4), (1, 2, 1, 3, 4)), (torch.bfloat16, torch.float32)):
            dest = torch.empty(shape, dtype=dtype)
            for dim, extent in enumerate(shape):
                source_shape = shape[:dim] + shape[dim+1:]
                src = torch.empty(source_shape, dtype=dtype)
                for index in {0, extent-1, -1}:
                    attrs = {'dim': dim-len(shape), 'index': index}
                    expected = torch.select_scatter(dest, src, **attrs)
                    program = build_functional_update('select_scatter', [spec(shape, str(dtype).removeprefix('torch.')), spec(source_shape, str(dtype).removeprefix('torch.'))], attrs)
                    self.assertEqual(program.shape, tuple(expected.shape))
                    self.assertEqual(program.dtype, str(expected.dtype).removeprefix('torch.'))
                    count += 1
                for start, end in ((None, None), (-100, 100), (0, 1), (-1, 100)):
                    lo, hi, _ = slice(start, end).indices(extent)
                    source_shape = shape[:dim] + (hi-lo,) + shape[dim+1:]
                    src = torch.empty(source_shape, dtype=dtype)
                    attrs = {'dim': dim-len(shape), 'start': start, 'end': end}
                    expected = torch.slice_scatter(dest, src, **attrs)
                    program = build_functional_update('slice_scatter', [spec(shape, str(dtype).removeprefix('torch.')), spec(source_shape, str(dtype).removeprefix('torch.'))], attrs)
                    self.assertEqual(program.shape, tuple(expected.shape))
                    self.assertEqual(program.dtype, str(expected.dtype).removeprefix('torch.'))
                    count += 1
        self.assertGreater(count, 100)


if __name__ == '__main__':
    unittest.main()
