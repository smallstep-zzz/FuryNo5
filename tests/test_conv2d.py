import unittest

from tplmachine.tcl_conv2d import build_conv2d, conv2d_geometry, conv2d_request, fp32_patch_steps
from tplmachine.tcl_layout import _strides


def spec(shape, dtype='bfloat16'):
    return {'shape': list(shape), 'stride': list(_strides(shape)), 'dtype': dtype}


class Conv2dGeometry(unittest.TestCase):
    def test_coarse_fp32_keeps_whole_spatial_axis_and_small_edf_default(self):
        attrs = {'stride': [2, 2], 'padding': [1, 1], 'dilation': [1, 1], 'groups': 1}
        for image, weight in (([1, 3, 640, 640], [16, 3, 3, 3]),
                              ([1, 16, 320, 320], [32, 16, 3, 3])):
            dims, _ = conv2d_geometry([spec(image, 'float32'), spec(weight, 'float32')], attrs)
            with self.assertRaisesRegex(ValueError, 'bounded spatial tiles'):
                build_conv2d(dims, bias=True, dtype='float32')
            source = build_conv2d(dims, bias=True, dtype='float32', coarse=True)
            self.assertIn(f"P={dims['U'] * dims['V']}", source)
            self.assertIn('tk.EinsumByVe(', source)
            self.assertNotIn('/bf16', source)
        excessive, _ = conv2d_geometry([spec([1, 32, 160, 160], 'float32'),
                                       spec([64, 32, 3, 3], 'float32')], attrs | {'stride': [1, 1]})
        with self.assertRaisesRegex(ValueError, '512 MiB'):
            build_conv2d(excessive, bias=False, dtype='float32', coarse=True)
        with self.assertRaisesRegex(ValueError, 'ordinary FP32'):
            build_conv2d(dims, bias=False, coarse=True)

    def test_fp32_patch_uses_vector_contraction_without_casts(self):
        attrs = {'stride': [14, 14], 'padding': [0, 0], 'dilation': [1, 1], 'groups': 1}
        specs = [spec([1, 3, 112, 112], 'float32'), spec([1024, 3, 14, 14], 'float32')]
        dims, output = conv2d_geometry(specs, attrs)
        source = build_conv2d(dims, bias=False, dtype='float32')
        self.assertEqual(output, [1, 1024, 8, 8])
        self.assertEqual(fp32_patch_steps(dims, 'x', 'w', 'y'), [])
        self.assertIn('tk.EinsumByVe(', source)
        self.assertIn('ve.exec(+ t[F]', source)
        self.assertNotIn('/bf16', source)
        with self.assertRaises(ValueError):
            conv2d_geometry(specs, attrs | {'dilation': [2, 1]})

    def test_fp32_patch_tiles_preserve_order_and_uneven_edges(self):
        try:
            import torch
        except ImportError:
            self.skipTest('optional PyTorch')
        attrs = {'stride': [2, 3], 'padding': [0, 0], 'dilation': [1, 1], 'groups': 1}
        image = torch.arange(20 * 33, dtype=torch.float32).reshape(1, 1, 20, 33)
        weight = torch.arange(12, dtype=torch.float32).reshape(2, 1, 2, 3)
        bias = torch.tensor([-5., 17.])
        values = {'x': image, 'w': weight, 'bias': bias}
        specs = [spec(list(value.shape), 'float32') for value in values.values()]
        dims, _ = conv2d_geometry(specs, attrs)
        steps = fp32_patch_steps(dims, 'x', 'w', 'y', bias='bias')
        self.assertEqual(sum(step[0] == 'conv2d' for step in steps), 4)
        for kind, options, inputs, name, shape in steps:
            operands = [values[value] for value in inputs]
            if kind == 'layout':
                section = options['operations'][0]
                value = operands[0].narrow(section['dim'], section['start'],
                                          section['end'] - section['start']).contiguous()
            elif kind == 'conv2d':
                self.assertEqual(inputs[-1], 'bias')
                value = torch.nn.functional.conv2d(*operands, **options)
            else:
                self.assertEqual(kind, 'concat')
                value = torch.cat(operands, dim=options['dim'])
            self.assertEqual(list(value.shape), shape)
            self.assertNotIn(name, values)
            values[name] = value
        torch.testing.assert_close(values['y'], torch.nn.functional.conv2d(image, weight, bias, **attrs))

    def test_fp32_patch_bias_is_added_in_fp32_before_nchw_reshape(self):
        attrs = {'stride': [12, 12], 'padding': [0, 0], 'dilation': [1, 1], 'groups': 1}
        specs = [spec(shape, 'float32') for shape in ([1, 3, 48, 48], [384, 3, 12, 12], [384])]
        dims, output = conv2d_geometry(specs, attrs)
        self.assertEqual(output, [1, 384, 4, 4])
        self.assertEqual(fp32_patch_steps(dims, 'x', 'w', 'y', bias='b'), [])
        source = build_conv2d(dims, bias=True, dtype='float32')
        self.assertIn('bias: [K]/f32', source)
        self.assertIn('shifted: [K, P]/f32', source)
        self.assertIn('reshape(shifted)', source)
        self.assertNotIn('/bf16', source)
        with self.assertRaisesRegex(ValueError, 'geometry'):
            conv2d_geometry([*specs[:2], spec([383], 'float32')], attrs)

    def test_horizontal_fp32_depthwise_reuses_packing_with_vector_contraction(self):
        attrs = {'stride': [1, 1], 'padding': [0, 3], 'dilation': [1, 1], 'groups': 120}
        specs = [spec([1, 120, 1, 40], 'float32'), spec([120, 1, 1, 7], 'float32')]
        dims, output = conv2d_geometry(specs, attrs)
        self.assertEqual(output, [1, 120, 1, 40])
        source = build_conv2d(dims, bias=False, dtype='float32')
        self.assertIn('gather(pixels, indices, S)', source)
        self.assertIn('tk.ReduceByVe(', source)
        self.assertNotIn('/bf16', source)
        with self.assertRaisesRegex(ValueError, 'batch one'):
            conv2d_geometry([spec([2, 120, 1, 40], 'float32'), specs[1]], attrs)

    def test_tiled_fp32_conv_preserves_padding_halos_and_depthwise_groups(self):
        try:
            import torch
        except ImportError:
            self.skipTest('optional PyTorch')
        from torch.nn import functional as F

        generator = torch.Generator().manual_seed(5)
        for groups in (1, 4):
            with self.subTest(groups=groups):
                attrs = {'stride': [2, 1], 'padding': [1, 0], 'dilation': [1, 1], 'groups': groups}
                image = torch.randn(1, 4, 19, 35, generator=generator)
                weight = torch.randn(4, 4 // groups, 3, 3, generator=generator)
                bias = torch.randn(4, generator=generator)
                values = {'x': image, 'w': weight, 'b': bias}
                specs = [spec(tensor.shape, 'float32') for tensor in values.values()]
                dims, output = conv2d_geometry(specs, attrs)
                steps = fp32_patch_steps(dims, 'x', 'w', 'y', bias='b')
                self.assertEqual(steps[0][0:2], ('constant_padding', {'padding': [0, 0, 1, 1], 'value': 0.}))
                for kind, options, inputs, name, shape in steps:
                    operands = [values[value] for value in inputs]
                    if kind == 'constant_padding':
                        value = F.pad(*operands, options['padding'], mode='constant', value=options['value'])
                    elif kind == 'layout':
                        section = options['operations'][0]
                        value = operands[0].narrow(section['dim'], section['start'],
                                                   section['end'] - section['start']).contiguous()
                    elif kind == 'conv2d':
                        kernel_dims, expected = conv2d_geometry(
                            [spec(tensor.shape, 'float32') for tensor in operands], options)
                        source = build_conv2d(kernel_dims, bias=True, dtype='float32')
                        self.assertEqual(expected, shape)
                        self.assertIn('gather(pixels, indices, S)', source)
                        value = F.conv2d(*operands, **options)
                    else:
                        self.assertEqual(kind, 'concat')
                        value = torch.cat(operands, dim=options['dim'])
                    self.assertEqual(list(value.shape), shape)
                    self.assertNotIn(name, values)
                    values[name] = value
                self.assertEqual(list(values['y'].shape), output)
                torch.testing.assert_close(values['y'], F.conv2d(image, weight, bias, **attrs),
                                           rtol=1e-5, atol=1e-5)

    def test_single_fp32_patch_reduces_without_spatial_axis(self):
        attrs = {'stride': [1, 1], 'padding': [0, 0], 'dilation': [1, 1], 'groups': 1}
        specs = [spec(shape, 'float32') for shape in ([1, 96, 1, 1], [24, 96, 1, 1], [24])]
        dims, output = conv2d_geometry(specs, attrs)
        self.assertEqual(output, [1, 24, 1, 1])
        source = build_conv2d(dims, bias=True, dtype='float32')
        self.assertIn('projected: [K]/f32 = tk.ReduceByVe', source)
        self.assertIn('shifted: [K]/f32', source)

    def test_tiled_export_packages_the_requested_path(self):
        try:
            import fxbx
            import torch
        except ImportError:
            self.skipTest('optional PyTorch and matching fxbX consumer')
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        from tplmachine.execution_plan import export_model

        class Projection(torch.nn.Module):
            def forward(self, image, weight):
                return torch.nn.functional.conv2d(image, weight, stride=(2, 3))

        def compiled(groups, *_, **kwargs):
            unique = {group['key']: group for group in groups}
            records = [dict(edf_path='mock', edf_sha256='mock', abi={}, expected_num_fusion=8,
                            compile_reused=False, compatibility={}, compiler_identity={},
                            inputs=[{'user_index': i} for i in range(len(group['specs']))])
                       for group in unique.values()]
            return unique, records

        image = torch.empty(1, 3, 32, 48)
        weight = torch.empty(4, 3, 2, 3)
        with TemporaryDirectory() as directory, patch('tplmachine.execution_plan._compile_groups', compiled), \
                patch('tplmachine.fxb_export.execution_fxb.export_execution_plan', return_value={}) as package:
            path = Path(directory) / 'patch.fxb'
            export_model(Projection(), (image, weight), path)
            plan, actual_path = package.call_args.args
            self.assertEqual(actual_path, path)
            entry = plan['entries']['forward']
            self.assertEqual(plan['tensors'][entry['outputs'][0]]['shape'], [1, 4, 16, 16])
            self.assertGreater(len(entry['steps']), len(plan['kernels']))

    def test_nonoverlapping_patch_reorders_data_and_commits_bias_once(self):
        dims, output = conv2d_geometry(
            [spec([1, 3, 224, 224]), spec([192, 3, 16, 16]), spec([192])],
            {'stride': [16, 16], 'padding': [0, 0], 'dilation': [1, 1], 'groups': 1},
        )
        source = build_conv2d(dims, bias=True)
        self.assertEqual(output, [1, 192, 14, 14])
        self.assertIn('split: [B, C, U, KH, V, KW]/bf16 = reshape(x)', source)
        self.assertIn('write.to([B, U, V, C, KH, KW]/bf16)', source)
        self.assertIn('%4 = ve.exec(%3 + %2)', source)
        self.assertNotIn('gather(', source)

    def test_spatial_gather_uses_bounded_padded_indices(self):
        dims, output = conv2d_geometry(
            [spec([2, 3, 11, 14]), spec([8, 3, 3, 2])],
            {'stride': [2, 3], 'padding': [2, 1], 'dilation': [1, 1], 'groups': 1},
        )
        source = build_conv2d(dims, bias=False)
        self.assertEqual(output, [2, 8, 7, 5])
        self.assertEqual(dims['G'], 7 * 5 * 3 * 2)
        self.assertIn('frames_row: [U]/i32 = arange(start=0, 224, step=32)', source)
        self.assertIn('taps_row: [KH]/i32 = arange(start=0, 48, step=16)', source)
        self.assertIn('gather(pixels, indices, S)', source)
        self.assertNotIn('read(bias)', source)

    def test_unsupported_geometry_and_resource_bounds_fail_before_compilation(self):
        good = {'stride': [1, 1], 'padding': [1, 1], 'dilation': [1, 1], 'groups': 1}
        x, w = spec([1, 8, 12, 15]), spec([16, 8, 3, 3])
        for change in ({'groups': 2}, {'groups': True}, {'dilation': [2, 1]}, {'stride': [0, 1]},
                       {'padding': [-1, 1]}, {'padding': 'same'}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                conv2d_geometry([x, w], good | change)
        for operands in ([x | {'stride': [1440, 1, 120, 8]}, w], [x, w | {'dtype': 'float32'}],
                         [x, w, spec([8])], [x, spec([16, 7, 3, 3])], [x, spec([16, 8, 100, 100])]):
            with self.subTest(operands=operands), self.assertRaises(ValueError):
                conv2d_geometry(operands, good)
        with self.assertRaisesRegex(ValueError, '128 MiB'):
            conv2d_geometry([spec([1, 64, 1024, 1024]), spec([64, 64, 7, 7])], good)

    def test_depthwise_preserves_channel_axis_and_rejects_other_groupings(self):
        attrs = {'stride': [1, 1], 'padding': [1, 1], 'dilation': [1, 1], 'groups': 1024}
        operands = [spec([1, 1024, 2, 2]), spec([1024, 1, 3, 3]), spec([1024])]
        dims, output = conv2d_geometry(operands, attrs)
        self.assertEqual(output, [1, 1024, 2, 2])
        source = build_conv2d(dims, bias=True)
        self.assertIn('w: [C, One, KH, KW]/bf16', source)
        self.assertIn('packed: [C, B, P, R]/bf16', source)
        self.assertIn('dpe.exec(%0,%1 -> [C,B,P,One])', source)
        self.assertIn('return result', source)
        for groups, weight in ((2, [1024, 512, 3, 3]), (1024, [2048, 1, 3, 3])):
            with self.subTest(groups=groups, weight=weight), self.assertRaisesRegex(ValueError, 'one depthwise filter'):
                conv2d_geometry([operands[0], spec(weight)], attrs | {'groups': groups})
        with self.assertRaisesRegex(ValueError, 'dilation=1'):
            conv2d_geometry(operands, attrs | {'dilation': [2, 1]})
        with self.assertRaisesRegex(ValueError, 'dense tensors'):
            conv2d_geometry([operands[0] | {'stride': [4096, 1, 2048, 1024]}, *operands[1:]], attrs)

    def test_export_plan_uses_static_depthwise_shape_and_external_abi(self):
        try:
            import fxbex
            import fxbx
            import torch
        except ImportError:
            self.skipTest('optional PyTorch and matching fxbX consumer')
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        from tplmachine.execution_plan import export_model

        class Depthwise(torch.nn.Module):
            def forward(self, x, weight, bias):
                return torch.nn.functional.conv2d(x, weight, bias, padding=1, groups=4)

        args = tuple(torch.empty(shape, dtype=torch.bfloat16) for shape in ((1, 4, 5, 7), (4, 1, 3, 3), (4,)))
        with TemporaryDirectory() as directory, patch('tplmachine.execution_plan._compile_groups',
                                                     side_effect=RuntimeError('before compile')) as compile_groups:
            with self.assertRaisesRegex(RuntimeError, 'before compile'):
                export_model(Depthwise().eval(), args, Path(directory) / 'depthwise.fxb', compile_workers=1)
            groups = compile_groups.call_args.args[0]
        # Fewer than 64 BF16 channels: padding runs as its own exact kernel first
        # (split_narrow_bf16_conv_padding), then the convolution runs unpadded.
        self.assertEqual([g['kind'] for g in groups], ['constant_padding', 'conv2d'])
        self.assertEqual(groups[0]['constant_padding']['padding'], [1, 1, 1, 1])
        self.assertEqual(groups[1]['conv2d']['groups'], 4)
        self.assertEqual(groups[1]['conv2d']['padding'], [0, 0])
        self.assertEqual(groups[1]['specs'], [spec((1, 4, 7, 9)), spec((4, 1, 3, 3)), spec((4,))])
        padded = {key: groups[0]['output_spec'][key] for key in ('shape', 'dtype', 'stride')}
        self.assertEqual(padded, spec([1, 4, 7, 9]))
        output = {key: groups[1]['output_spec'][key] for key in ('shape', 'dtype', 'stride')}
        self.assertEqual(output, spec([1, 4, 5, 7]))

    def test_static_public_overloads_canonicalize_the_same_request(self):
        try:
            import torch
        except ImportError:
            self.skipTest('optional PyTorch')
        graph = torch.fx.Graph()
        x, w, bias = (graph.placeholder(name) for name in ('x', 'w', 'bias'))
        public = graph.call_function(torch.ops.aten.conv2d.default, (x, w, bias), {'stride': [2, 2], 'padding': [1, 1]})
        lowered = graph.call_function(torch.ops.aten.convolution.default,
                                      (x, w, bias, [2, 2], [1, 1], [1, 1], False, [0, 0], 1))
        self.assertEqual(conv2d_request(public), conv2d_request(lowered))
        transposed = graph.call_function(torch.ops.aten.convolution.default,
                                         (x, w, bias, [2, 2], [1, 1], [1, 1], True, [0, 0], 1))
        with self.assertRaisesRegex(ValueError, 'ordinary convolution'):
            conv2d_request(transposed)


class RowColumnPatches(unittest.TestCase):
    def source(self, shape, weight, stride, padding, groups=1):
        from math import prod
        spec = lambda s: dict(shape=list(s), dtype='bfloat16', stride=[prod(s[i + 1:]) for i in range(len(s))])
        dims, _ = conv2d_geometry([spec(shape), spec(weight), spec((weight[0],))],
                                  dict(stride=[stride] * 2, padding=[padding] * 2, dilation=[1, 1], groups=groups))
        return build_conv2d(dims, bias=True)

    def test_large_filters_gather_whole_rows_then_columns(self):
        source = self.source((1, 3, 642, 642), (16, 3, 3, 3), 2, 0)
        self.assertIn('gather(rows, row_index, H)', source)
        self.assertIn('gather(row_taps_t, col_index, W)', source)
        self.assertNotIn('gather(pixels, indices, S)', source)
        self.assertIn('Q=960', source)
        self.assertIn('packed: [B, P, C, R]/bf16 = reshape(ordered)', source)

    def test_small_outputs_keep_the_pixel_gather_where_it_is_faster(self):
        for source in (self.source((1, 64, 62, 62), (64, 64, 3, 3), 1, 0),  # 3600 positions, measured 0.67x
                       self.source((1, 64, 20, 20), (64, 64, 3, 3), 1, 1)):
            self.assertIn('gather(pixels, indices, S)', source)
            self.assertNotIn('gather(rows', source)

    def test_depthwise_uses_it_from_a_smaller_size_and_keeps_its_axis_order(self):
        source = self.source((1, 128, 40, 40), (128, 1, 3, 3), 1, 1, groups=128)
        self.assertIn('gather(rows', source)
        self.assertIn('packed: [C, B, P, R]/bf16 = reshape(ordered)', source)
        self.assertIn('gather(pixels, indices, S)', self.source((1, 128, 20, 20), (128, 1, 3, 3), 1, 1, groups=128))

    def test_pointwise_and_single_row_filters_are_not_rewritten(self):
        self.assertNotIn('gather(rows', self.source((1, 16, 160, 160), (16, 16, 1, 1), 1, 0))

    def test_switch_restores_the_pixel_gather(self):
        from tplmachine import tcl_conv2d
        tcl_conv2d.ROW_COLUMN_PATCHES = False
        try:
            self.assertIn('gather(pixels, indices, S)', self.source((1, 3, 642, 642), (16, 3, 3, 3), 2, 0))
        finally:
            tcl_conv2d.ROW_COLUMN_PATCHES = True
