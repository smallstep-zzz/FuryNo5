import unittest
import torch
import torch.nn.functional as F
from tplmachine.research.fp32_patch import FP32Patch


class FP32PatchTests(unittest.TestCase):
    def test_matches_independent_unfold_and_slice(self):
        torch.set_num_threads(4)
        generator = torch.Generator().manual_seed(31)
        cases = [((1, 64, 32, 32), 3, 1, 1, 1),
                 ((1, 64, 64, 64), 3, 1, 1, 1),
                 ((2, 6, 7, 9), 3, 2, 2, 3),
                 ((1, 4, 3, 5), 1, 0, 1, 4)]
        for shape, kernel, padding, stride, groups in cases:
            for dtype in (torch.float32, torch.bfloat16):
                x = torch.randn(shape, generator=generator).to(dtype)
                original = x.clone()
                columns = F.unfold(x.float(), kernel, padding=padding, stride=stride)
                oh = (shape[2] + 2 * padding - kernel) // stride + 1
                ow = (shape[3] + 2 * padding - kernel) // stride + 1
                cin = shape[1] // groups
                # Cover every offset/group on small cases and corners/center on real shapes.
                offsets = [(i, j) for i in range(kernel) for j in range(kernel)]
                if shape[1] == 64:
                    offsets = [(0, 0), (1, 1), (2, 2)]
                for group in range(groups):
                    for i, j in offsets:
                        planes = columns.reshape(shape[0], shape[1], kernel, kernel, -1)
                        expected = planes[:, group*cin:(group+1)*cin, i, j].permute(0, 2, 1).reshape(-1, cin)
                        padded = F.pad(x.float(), (padding,) * 4)
                        sliced = padded[:, group*cin:(group+1)*cin, i:i+oh*stride:stride, j:j+ow*stride:stride]
                        sliced = sliced.permute(0, 2, 3, 1).reshape(-1, cin)
                        for route in ("flat", "spatial"):
                            with self.subTest(shape=shape, dtype=dtype, group=group, offset=(i,j), route=route):
                                actual = FP32Patch(shape, kernel, padding, stride, groups, group, (i,j), route)(x)
                                self.assertEqual(actual.dtype, torch.float32)
                                self.assertTrue(actual.is_contiguous())
                                torch.testing.assert_close(actual, expected, atol=1e-4, rtol=1e-4)
                                torch.testing.assert_close(actual, sliced, atol=0, rtol=0)
                torch.testing.assert_close(x, original, atol=0, rtol=0)

    def test_rejects_invalid_geometry(self):
        for kwargs in ({"groups": 3}, {"stride": 0}, {"padding": -1},
                       {"offset": (3, 0)}, {"group": 1}, {"route": "unknown"}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                FP32Patch((1, 4, 4, 4), 3, **kwargs)
