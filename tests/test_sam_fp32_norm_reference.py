import unittest

import torch

from tplmachine.sam_fp32_norm_reference import fp32_layer_norm_reference


class Fp32LayerNormReferenceTest(unittest.TestCase):
    def test_constant_rows_and_affine(self):
        x = torch.full((1, 4, 4, 1024), 4.0, dtype=torch.float32)
        weight = torch.ones(1024, dtype=torch.float32)
        bias = torch.arange(1024, dtype=torch.float32)
        result = fp32_layer_norm_reference(x, weight, bias, eps=0.25)
        self.assertTrue(torch.equal(result.y, bias.expand_as(x)))
        self.assertTrue(torch.equal(result.mean, x[..., :1]))
        self.assertTrue(torch.equal(result.variance, torch.zeros_like(result.mean)))
        self.assertTrue(torch.equal(result.rstd, torch.full_like(result.mean, 2)))

    @unittest.skipUnless(
        torch.__version__.split("+")[0] == "2.10.0"
        and torch.backends.cpu.get_cpu_capability() in {"AVX2", "AVX512"},
        "native reduction-order parity is scoped to PyTorch 2.10.0 AVX2 dispatch",
    )
    def test_native_bit_parity_on_dense_and_channels_last(self):
        rng = torch.Generator().manual_seed(1895)
        x = torch.randn(1, 4, 4, 1024, generator=rng, dtype=torch.float32)
        x[:, :2] = x[:, :2] / 128 + 16
        weight = torch.randn(1024, generator=rng, dtype=torch.float32)
        bias = torch.randn(1024, generator=rng, dtype=torch.float32)
        for memory_format in (torch.contiguous_format, torch.channels_last):
            with self.subTest(memory_format=memory_format):
                source = x.contiguous(memory_format=memory_format)
                expected = torch.native_layer_norm(source, (1024,), weight, bias, 1e-5)
                actual = fp32_layer_norm_reference(source, weight, bias)
                for candidate, native in zip((actual.y, actual.mean, actual.rstd), expected):
                    self.assertTrue(torch.equal(candidate.view(torch.int32), native.view(torch.int32)))


if __name__ == "__main__":
    unittest.main()
