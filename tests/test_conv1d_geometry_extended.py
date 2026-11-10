import unittest

from tplmachine.tcl_conv1d import build_conv1d, depthwise_conv1d_geometry
from tplmachine.value_kernels import conv1d_geometry


def specs(channels=4, length=8, kernel=3, bias=False):
    shapes = [[1, channels, length], [channels, 1, kernel]]
    if bias:
        shapes.append([channels])
    return [{'shape': shape, 'dtype': 'bfloat16'} for shape in shapes]


def attrs(channels=4, kernel=3):
    return {'stride': 1, 'padding': kernel - 1, 'dilation': 1, 'groups': channels}


class DepthwiseConv1dGeometryTests(unittest.TestCase):
    def test_shared_dispatch_keeps_dense_convolution_and_adds_depthwise(self):
        dims, shape = conv1d_geometry(specs(), attrs())
        self.assertEqual(dims['Groups'], 4)
        self.assertEqual(shape, [1, 4, 10])
        dense = [{'shape': [1, 4, 8], 'dtype': 'bfloat16'},
                 {'shape': [6, 4, 3], 'dtype': 'bfloat16'}]
        dims, shape = conv1d_geometry(dense, {'stride': 2, 'padding': 1, 'dilation': 1, 'groups': 1})
        self.assertNotIn('Groups', dims)
        self.assertEqual(shape, [1, 6, 4])

    def test_short_depthwise_geometry_includes_the_full_padded_output(self):
        for channels, kernel in ((4, 3), (4, 4), (1024, 3), (6144, 4)):
            with self.subTest(channels=channels, kernel=kernel):
                dims, shape = depthwise_conv1d_geometry(
                    specs(channels, 16, kernel, bias=True), attrs(channels, kernel))
                self.assertEqual(shape, [1, channels, 16 + kernel - 1])
                self.assertEqual(dims['Groups'], channels)
                self.assertEqual(dims['Padding'], kernel - 1)

    def test_rejects_unqualified_math_and_contracts(self):
        for changes in ({'stride': 2}, {'padding': 1}, {'dilation': 2},
                        {'groups': 2}, {'groups': True}, {'extra': 1}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                depthwise_conv1d_geometry(specs(), attrs() | changes)
        for bad_specs in (
                specs(kernel=5), specs() + specs()[:1] * 2,
                [{'shape': [1, 4, 8], 'dtype': 'float32'}, specs()[1]],
                [specs()[0], {'shape': [8, 1, 3], 'dtype': 'bfloat16'}],
                [specs()[0], {'shape': [4, 2, 3], 'dtype': 'bfloat16'}],
                specs(length=0), specs(bias=True)[:2] + [{'shape': [3], 'dtype': 'bfloat16'}]):
            with self.subTest(specs=bad_specs), self.assertRaises(ValueError):
                depthwise_conv1d_geometry(bad_specs, attrs())
        for channels, length in ((1, 8), (4, 1)):
            with self.subTest(channels=channels, length=length), self.assertRaises(ValueError):
                depthwise_conv1d_geometry(specs(channels, length), attrs(channels))

    def test_packing_remains_bounded(self):
        with self.assertRaisesRegex(ValueError, 'packing exceeds'):
            depthwise_conv1d_geometry(specs(length=1 << 24), attrs())

    def test_source_uses_per_channel_contraction_and_selected_zero_padding(self):
        for kernel, bias in ((3, False), (4, True)):
            dims, _ = depthwise_conv1d_geometry(specs(kernel=kernel, bias=bias), attrs(kernel=kernel))
            source = build_conv1d(dims, bias=bias)
            self.assertIn('weights: [C, K, One]/bf16 = reshape(w)', source)
            self.assertIn('dpe.exec(%0,%1 -> [C,B,U,One])', source)
            self.assertEqual(source.count(' = gather(time_major,'), kernel)
            self.assertEqual(source.count('f0.0'), 2 * kernel)
            self.assertEqual('read(bias)' in source, bias)
            self.assertNotIn(' * ', source)


if __name__ == '__main__':
    unittest.main()
