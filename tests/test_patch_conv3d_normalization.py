"""Keep one-patch Conv3d intact until an exact BF16 affine rewrite is proven."""
import unittest

import torch

from tplmachine.vision_normalization import normalize_vision_inference


class PatchConv3dNormalizationTest(unittest.TestCase):
    def test_one_patch_bfloat16_remains_exact(self):
        torch.set_num_threads(2)
        for shape, channels in [((2, 3, 2, 3, 3), 7), ((64, 3, 2, 16, 16), 1024)]:
            for bias in (False, True):
                with self.subTest(shape=shape, bias=bias):
                    torch.manual_seed(5)
                    module = torch.nn.Conv3d(
                        shape[1], channels, shape[2:], stride=shape[2:], bias=bias,
                        dtype=torch.bfloat16,
                    ).eval().requires_grad_(False)
                    x = torch.randn(shape, dtype=torch.bfloat16)
                    exported = torch.export.export(module, (x,))
                    normalized = normalize_vision_inference(exported)
                    # CPU Conv3d and flattened linear use different BF16 accumulation.
                    self.assertTrue(any(node.target == torch.ops.aten.conv3d.default
                                        for node in normalized.graph.nodes))
                    with torch.no_grad():
                        torch.testing.assert_close(normalized.module()(x), module(x),
                                                   atol=0, rtol=0)


if __name__ == '__main__':
    unittest.main()
