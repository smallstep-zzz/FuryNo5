import unittest

from tplmachine.coarse_convolution import emit_conv_chain
from tplmachine.tcl_conv2d import conv2d_geometry
from tplmachine.tcl_layout import _strides


def geometry(image, weight, stride=1, padding=0):
    specs = [{'shape': s, 'stride': list(_strides(s)), 'dtype': 'float32'} for s in (image, weight)]
    return conv2d_geometry(specs, {'stride': [stride]*2, 'padding': [padding]*2,
                                  'dilation': [1, 1], 'groups': 1})[0]


class CoarseConvolutionTests(unittest.TestCase):
    def test_chain_links_axis_identity_and_rounding_writes(self):
        first = geometry([1, 3, 640, 640], [16, 3, 3, 3], 2, 1)
        second = geometry([1, 16, 320, 320], [32, 16, 3, 3], 2, 1)
        third = geometry([1, 32, 160, 160], [32, 32, 1, 1])
        source = emit_conv_chain([(first, True, True), (second, True, True), (third, True, True)])
        self.assertEqual(source.count('def '), 1)
        self.assertEqual(source.count('tk.EinsumByVe('), 3)
        self.assertIn('w1: [L1K, L0K, L1KH, L1KW]/f32', source)
        self.assertIn('concat([l1_left_right, l0_activation, l1_left_right])', source)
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
