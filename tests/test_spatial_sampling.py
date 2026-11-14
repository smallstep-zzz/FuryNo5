from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from tplmachine.spatial_sampling import (
    build_spatial_sampling, compile_spatial_sampling, spatial_sampling_request,
)


def spec(shape, dtype='float32'):
    value = torch.empty(shape)
    return {'shape': list(shape), 'stride': list(value.stride()), 'dtype': dtype}


class SpatialSamplingTests(unittest.TestCase):
    def test_grid_capture_preserves_batch_and_bounds_checks(self):
        graph = torch.fx.Graph()
        image, grid = graph.placeholder('image'), graph.placeholder('grid')
        sampled = graph.call_function(torch.ops.aten.grid_sampler_2d.default,
                                      (image, grid, 0, 0, False))
        operands, attrs = spatial_sampling_request(sampled)
        self.assertEqual(operands, [image, grid])
        self.assertEqual(attrs, {'operation': 'grid', 'align_corners': False})
        program = build_spatial_sampling([spec((2, 3, 4, 5)), spec((2, 6, 2, 2))], attrs)
        self.assertEqual(program.shape, (2, 3, 6, 2))
        self.assertIn('batch_offsets: [B]/i32 = arange(start=0, 40, step=20)', program.dsl)
        self.assertIn('pixels_with_zero: [Table, C]/f32', program.dsl)
        self.assertEqual(program.dsl.count('gather(pixels_with_zero,'), 4)
        self.assertIn('if %1 > i4 { i40 } else { %0 }', program.dsl)
        self.assertIn('if %1 > i3 { i40 } else { %0 }', program.dsl)
        self.assertIn('if %1 > f0.0 { %2 } else { %0 }', program.dsl)
        self.assertIn('if %1 != i0 { i2143289344 } else { %0 }', program.dsl)

    def test_grid_axial_views_are_packed_before_value_consumption(self):
        from tplmachine.graph_capture import materialize_value_inputs

        class Sample(torch.nn.Module):
            def forward(self, image, grid):
                image = image.permute(2, 3, 0, 1)  # H,W,B,C -> B,C,H,W
                grid = grid.permute(1, 0, 2, 3)  # U,B,V,2 -> B,U,V,2
                return torch.nn.functional.grid_sample(image, grid, align_corners=False)

        source = Sample()
        grid = torch.linspace(-1.5, 1.5, 48).reshape(6, 2, 2, 2)
        grid[0, 0, 0] = torch.tensor([-1.0, 1.0])
        grid[0, 1, 0] = torch.tensor([float('nan'), 0.0])
        args = torch.arange(120, dtype=torch.float32).reshape(4, 5, 2, 3), grid
        exported = torch.export.export(source, args, strict=False)
        materialize_value_inputs(exported)
        node = next(node for node in exported.graph.nodes if str(node.target).startswith('aten.grid_sampler'))
        operands, attrs = spatial_sampling_request(node)
        self.assertTrue(all(operand.meta['val'].is_contiguous() for operand in operands))
        self.assertTrue(all('tclmachine_layout_boundary' in operand.meta for operand in operands))
        self.assertEqual(build_spatial_sampling([spec(tuple(operand.meta['val'].shape)) for operand in operands],
                                               attrs).shape, (2, 3, 6, 2))
        torch.testing.assert_close(exported.module()(*args), source(*args), equal_nan=True)

    def test_static_resize_modes_and_compiler_abi(self):
        graph = torch.fx.Graph()
        image = graph.placeholder('image')
        resized = graph.call_function(torch.ops.aten.upsample_bilinear2d.vec,
                                      (image, [1, 6], False, None))
        self.assertEqual(spatial_sampling_request(resized),
                         ([image], {'operation': 'resize', 'align_corners': False,
                                    'output_size': [1, 6]}))
        named = graph.call_function(torch.ops.aten.upsample_bilinear2d.default, (),
                                    {'self': image, 'output_size': [1, 6], 'align_corners': False})
        self.assertEqual(spatial_sampling_request(named), spatial_sampling_request(resized))
        specs = [spec((1, 3, 2, 3))]
        for align, operation in ((False, '%1 + f0.5'), (True, '%1 * f0.4')):
            attrs = {'operation': 'resize', 'align_corners': align, 'output_size': [1, 6]}
            program = build_spatial_sampling(specs, attrs)
            self.assertEqual(program.shape, (1, 3, 1, 6))
            self.assertIn(operation, program.dsl)
            self.assertEqual(program.dsl.count('gather(pixels,'), 4)
            with patch('tplmachine.tcl_compiler.compile_source',
                       return_value=SimpleNamespace(contract='contract')) as compiler:
                self.assertEqual(compile_spatial_sampling(specs, attrs), 'contract')
            dsl, contract = compiler.call_args.args
            self.assertEqual(dsl, program.dsl)
            self.assertEqual(contract['outputs'], [dict(spec((1, 3, 1, 6)), name='y')])

    def test_resize_same_axis_duplicates_the_index_and_far_edge_keeps_its_weight(self):
        image = torch.tensor([[[[1.0, 2.0, 3.0], [float('inf'), 5.0, 6.0]]]])
        expected = torch.nn.functional.interpolate(image, size=(2, 6), mode='bilinear', align_corners=False)
        self.assertTrue(expected[0, 0, 0].isfinite().all())
        self.assertTrue(expected[0, 0, 1, :3].isnan().all())

        program = build_spatial_sampling([spec((1, 1, 2, 3))],
                                         {'operation': 'resize', 'align_corners': False, 'output_size': [2, 6]})
        self.assertIn('index_y: [B, U, V]/i32', program.dsl)
        self.assertIn('inverse_y: [B, U, V]/f32 = full(1.0)', program.dsl)
        self.assertIn('delta_y: [B, U, V]/f32 = full(0.0)', program.dsl)
        self.assertNotIn('upper_y:', program.dsl)
        self.assertIn('if %0 > i2 { i2 } else { %0 }', program.dsl)
        self.assertIn('distance_x: [B, U, V]/f32', program.dsl)
        self.assertIn('if %0 > f1.0 { f1.0 } else { %0 }', program.dsl)
        self.assertIn('Lane=4', program.dsl)
        self.assertIn('slice(gathered_nw, Lane, 0)', program.dsl)

    def test_nearest_resize_uses_identity_doubling_and_exact_integer_downsampling(self):
        graph = torch.fx.Graph()
        image = graph.placeholder('image')
        size = [6, 8]
        vec = graph.call_function(torch.ops.aten.upsample_nearest2d.vec, (image, size, None))
        default = graph.call_function(torch.ops.aten.upsample_nearest2d.default, (),
                                      {'self': image, 'output_size': size})
        operands, attrs = spatial_sampling_request(vec)
        self.assertEqual(operands, [image])
        self.assertEqual(attrs, {'operation': 'nearest', 'output_size': size})
        self.assertEqual(spatial_sampling_request(default), (operands, attrs))
        program = build_spatial_sampling([spec((1, 1, 3, 4))], attrs)
        self.assertEqual(program.shape, (1, 1, 6, 8))
        self.assertIn('%0 >>> i1', program.dsl)
        self.assertNotIn('floor_x:', program.dsl)
        self.assertNotIn('floor_y:', program.dsl)
        self.assertEqual(program.dsl.count('gather(pixels,'), 1)

        sample = torch.arange(12).reshape(1, 1, 3, 4).float()
        expected = sample.repeat_interleave(2, dim=-2).repeat_interleave(2, dim=-1)
        torch.testing.assert_close(torch.nn.functional.interpolate(sample, size=size, mode='nearest'), expected)
        identity = build_spatial_sampling([spec((1, 1, 3, 4))], dict(attrs, output_size=[3, 4]))
        self.assertNotIn('floor_x:', identity.dsl)
        self.assertNotIn('floor_y:', identity.dsl)
        downsample = build_spatial_sampling([spec((1, 4, 12, 16))], dict(attrs, output_size=[3, 4]))
        self.assertIn('arange(start=0, 16, step=4)', downsample.dsl)
        with self.assertRaisesRegex(ValueError, 'exact integer'):
            build_spatial_sampling([spec((1, 1, 3, 4))], dict(attrs, output_size=[6, 11]))
        explicit_scale = graph.call_function(torch.ops.aten.upsample_nearest2d.vec, (image, None, [2., 2.]))
        with self.assertRaisesRegex(ValueError, 'inferred scales'):
            spatial_sampling_request(explicit_scale)

    def test_rejects_unsupported_modes_strides_dtypes_and_unbounded_sizes(self):
        graph = torch.fx.Graph()
        image, grid = graph.placeholder('image'), graph.placeholder('grid')
        for interpolation, padding in ((1, 0), (0, 1)):
            sampled = graph.call_function(torch.ops.aten.grid_sampler_2d.default,
                                          (image, grid, interpolation, padding, True))
            with self.assertRaisesRegex(ValueError, 'bilinear interpolation and zero padding'):
                spatial_sampling_request(sampled)
        resized = graph.call_function(torch.ops.aten.upsample_bilinear2d.vec,
                                      (image, [3, 3], False, [1.5, 1.5]))
        with self.assertRaisesRegex(ValueError, 'inferred scales'):
            spatial_sampling_request(resized)
        attrs = {'operation': 'grid', 'align_corners': False}
        grid = spec((2, 3, 4, 2))
        with self.assertRaisesRegex(ValueError, 'matching batch'):
            build_spatial_sampling([spec((1, 4, 2, 3)), grid], attrs)
        image = spec((2, 4, 2, 3))
        for invalid in (image | {'stride': [24, 1, 12, 4]}, image | {'dtype': 'bfloat16'}):
            with self.assertRaisesRegex(ValueError, 'dense static FP32'):
                build_spatial_sampling([invalid, grid], attrs)
        with self.assertRaisesRegex(ValueError, 'working set'):
            build_spatial_sampling([image], {'operation': 'resize', 'align_corners': False,
                                              'output_size': [4096, 4096]})
