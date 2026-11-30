import unittest

from tplmachine.pooling_rules import build_max_pool2d, max_pool2d_request, validate_max_pool2d
from tplmachine.tcl_layout import _strides

try:
    import torch
except ImportError:
    torch = None


class MaxPool2dTests(unittest.TestCase):
    def setUp(self):
        self.attrs = {'kernel_size': [3, 3], 'stride': [2, 2], 'padding': [1, 1],
                      'dilation': [1, 1], 'ceil_mode': False}

    def spec(self, shape=(1, 64, 112, 112), dtype='bfloat16'):
        return {'shape': shape, 'stride': _strides(shape), 'dtype': dtype}

    def test_dense_bf16_metadata(self):
        self.assertEqual(validate_max_pool2d([self.spec()], self.attrs), (1, 64, 56, 56))
        self.assertEqual(validate_max_pool2d([self.spec((2, 4, 17, 19))], self.attrs), (2, 4, 9, 10))

    def test_reject_unqualified_dtype_stride_and_extent(self):
        for spec in (self.spec(dtype='float32'), self.spec() | {'stride': (802816, 1, 7168, 64)},
                     self.spec((1, 1, 16, 16)), self.spec((1, 4, 182, 182)), self.spec((8, 64, 112, 112))):
            with self.subTest(spec=spec), self.assertRaises(ValueError):
                validate_max_pool2d([spec], self.attrs)

    def test_reject_unqualified_attributes(self):
        for override in ({'kernel_size': [2, 2]}, {'stride': []}, {'padding': 0}, {'dilation': 2},
                         {'ceil_mode': True}, {'padding': [True, True]}, {'return_indices': True}):
            with self.subTest(override=override), self.assertRaises(ValueError):
                validate_max_pool2d([self.spec()], self.attrs | override)

    @unittest.skipIf(torch is None, 'optional PyTorch')
    def test_exported_value_only_overload(self):
        x = torch.zeros(1, 4, 16, 16, dtype=torch.bfloat16)
        exported = torch.export.export(torch.nn.MaxPool2d(3, 2, 1), (x,), strict=False)
        node = next(n for n in exported.graph.nodes if str(n.target) == 'aten.max_pool2d.default')
        inputs, attrs = max_pool2d_request(node)
        self.assertEqual(inputs, [node.args[0]])
        self.assertEqual(attrs, {k: tuple(v) if isinstance(v, list) else v for k, v in self.attrs.items()})
        self.assertEqual(validate_max_pool2d([self.spec(x.shape)], attrs), node.meta['val'].shape)

    def test_public_edsl_source(self):
        try:
            import furiosa.tcl
        except ModuleNotFoundError:
            self.skipTest('optional Furiosa SDK')
        program = build_max_pool2d([self.spec((1, 4, 16, 16))], self.attrs)
        self.assertEqual(program.shape, (1, 4, 8, 8))
        self.assertIn('gather(', program.dsl)
        self.assertIn('max_i t[Window]', program.dsl)
        self.assertIn('transmute(', program.dsl)
        # The result bits are narrowed with a typecast; a bf16[...,2] view sliced to its low half is 10x slower.
        self.assertNotIn('slice(', program.dsl.split('winner')[-1])
