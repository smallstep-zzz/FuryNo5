import unittest

from tplmachine.coarse_convolution import emit_conv_chain
from tplmachine.tcl_conv2d import (conv2d_geometry, coarse_output_channel_tiles,
                                  dyadic_channel_blocks, build_conv2d, _coarse_fp32_working_bytes)
from tplmachine.tcl_layout import _strides


def geometry(image, weight, stride=1, padding=0):
    specs = [{'shape': s, 'stride': list(_strides(s)), 'dtype': 'float32'} for s in (image, weight)]
    return conv2d_geometry(specs, {'stride': [stride]*2, 'padding': [padding]*2,
                                  'dilation': [1, 1], 'groups': 1})[0]


class CoarseConvolutionTests(unittest.TestCase):
    def test_channel_tiles_keep_full_filter_and_budget(self):
        dims = geometry([1, 64, 160, 160], [64, 64, 3, 3], 2, 1)
        with self.assertRaisesRegex(ValueError, '512 MiB'):
            build_conv2d(dims, bias=True, dtype='float32', coarse=True)
        tiles = coarse_output_channel_tiles(dims)
        self.assertEqual(tiles, [(0, 32), (32, 64)])
        for start, end in tiles:
            self.assertEqual((end-start) & (end-start-1), 0)
            self.assertLessEqual(_coarse_fp32_working_bytes(dims | {'K': end-start}), 512 << 20)
            source = build_conv2d(dims | {'K': end-start}, bias=True, dtype='float32', coarse=True)
            self.assertIn('F=576', source)
        huge = geometry([1, 256, 160, 160], [64, 256, 3, 3], 1, 1)
        with self.assertRaisesRegex(ValueError, 'packing alone'):
            coarse_output_channel_tiles(huge)
        with self.assertRaisesRegex(ValueError, 'eight'):
            coarse_output_channel_tiles(dims | {'K': 1024})

    def test_dyadic_blocks_preserve_complete_non_power_two_outputs(self):
        self.assertEqual(dyadic_channel_blocks(80), [(0, 64), (64, 80)])
        self.assertEqual(dyadic_channel_blocks(96), [(0, 64), (64, 96)])
        for channels in (1, 80, 96, 128, 1000):
            dims = geometry([1, 2, 7, 9], [channels, 2, 1, 1])
            tiles = coarse_output_channel_tiles(dims)
            self.assertEqual(tiles, dyadic_channel_blocks(channels))
            self.assertEqual(tiles[0][0], 0)
            self.assertEqual(tiles[-1][1], channels)
            self.assertTrue(all(left[1] == right[0] for left, right in zip(tiles, tiles[1:])))
            for start, end in tiles:
                width = end-start
                self.assertEqual(width & (width-1), 0)
                self.assertLessEqual(_coarse_fp32_working_bytes(dims | {'K': width}), 512 << 20)
        dims = geometry([1, 64, 160, 160], [80, 64, 3, 3], 2, 1)
        self.assertEqual(coarse_output_channel_tiles(dims), [(0, 32), (32, 64), (64, 80)])
        with self.assertRaisesRegex(ValueError, 'eight'):
            coarse_output_channel_tiles(geometry([1, 2, 7, 9], [511, 2, 1, 1]))
        for channels in (0, -1, True, 2.0):
            with self.subTest(channels=channels), self.assertRaises(ValueError):
                dyadic_channel_blocks(channels)

    def test_chain_links_axis_identity_and_rounding_writes(self):
        first = geometry([1, 3, 640, 640], [16, 3, 3, 3], 2, 1)
        second = geometry([1, 16, 320, 320], [32, 16, 3, 3], 2, 1)
        third = geometry([1, 32, 160, 160], [32, 32, 1, 1])
        source = emit_conv_chain([(first, True, True), (second, True, True), (third, True, True)])
        self.assertEqual(source.count('def '), 1)
        self.assertEqual(source.count('tk.EinsumByVe('), 3)
        self.assertIn('w1: [L1K, L0K, L1KH, L1KW]/f32', source)
        self.assertIn('reshape(l0_activation)', source)
        self.assertIn('concat([l1_pixels, l1_zero_row])', source)
        self.assertIn('read(l0_sigmoid)', source)
        self.assertNotIn('/bf16', source)
        self.assertNotIn('L1C=', source)
        self.assertIn('return l2_activation', source)

    def test_refuses_shape_mismatch_and_unbounded_chain(self):
        first = geometry([1, 3, 16, 16], [4, 3, 3, 3], 1, 1)
        wrong = geometry([1, 5, 16, 16], [4, 5, 3, 3], 1, 1)
        with self.assertRaisesRegex(ValueError, 'shape mismatch'):
            emit_conv_chain([(first, False, False), (wrong, False, False)])
        for stages in ([], [(first, False, False)]*9):
            with self.assertRaisesRegex(ValueError, '1..8'):
                emit_conv_chain(stages)


if __name__ == '__main__':
    unittest.main()
