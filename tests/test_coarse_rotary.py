import unittest
import torch
from tplmachine.coarse_rotary import lower_coarse_rotary_layout


class Rotary(torch.nn.Module):
    def forward(self, source, cos, sin):
        q = source.permute(0, 2, 1, 3)
        half = q.shape[-1] // 2
        rotated = torch.cat((-q[..., half:], q[..., :half]), -1)
        return q * cos.unsqueeze(1) + rotated * sin.unsqueeze(1)


class CoarseRotaryTests(unittest.TestCase):
    def check(self, heads, length, width, dtype=torch.float32, strided=False):
        source = torch.randn(2, length, heads, width, dtype=dtype)
        if strided:
            source = source.transpose(1, 2).contiguous().transpose(1, 2)
        args = (source, torch.randn(2, length, width, dtype=dtype),
                torch.randn(2, length, width, dtype=dtype))
        ep = torch.export.export(Rotary(), args, strict=False).run_decompositions({})
        expected = ep.module()(*args)
        rewrites = lower_coarse_rotary_layout(ep)
        actual = ep.module()(*args)
        self.assertEqual(len(rewrites), int(dtype == torch.float32 and width % 2 == 0))
        self.assertEqual(actual.stride(), expected.stride())
        self.assertTrue(torch.equal(actual.contiguous().view(torch.uint8),
                                    expected.contiguous().view(torch.uint8)))
        self.assertEqual(lower_coarse_rotary_layout(ep), [])

    def test_six_heads_and_long_context_keep_exact_values(self):
        for length in (40, 128, 512, 2048, 8192):
            with self.subTest(length=length):self.check(6, length, 64)

    def test_neighbor_head_counts_and_dimensions(self):
        for heads in (4, 5, 8, 24):
            with self.subTest(heads=heads):self.check(heads, 32, 32)

    def test_strided_source_keeps_output_abi(self):self.check(6, 32, 64, strided=True)

    def test_bfloat16_is_unchanged(self):self.check(6, 32, 64, torch.bfloat16)

    def test_odd_rotary_width_is_unchanged(self):self.check(6, 32, 7)
