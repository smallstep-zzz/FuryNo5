import unittest

from tplmachine.tcl_conv2d import build_conv2d, conv2d_geometry, conv2d_request
from tplmachine.tcl_layout import _strides


def spec(shape, dtype='bfloat16'):
    return {'shape': list(shape), 'stride': list(_strides(shape)), 'dtype': dtype}


class Conv2dGeometry(unittest.TestCase):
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
        self.assertEqual(len(groups), 1)
        self.assertEqual(groups[0]['kind'], 'conv2d')
        self.assertEqual(groups[0]['conv2d']['groups'], 4)
        self.assertEqual(groups[0]['specs'], [spec(tuple(value.shape)) for value in args])
        output = {key: groups[0]['output_spec'][key] for key in ('shape', 'dtype', 'stride')}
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
