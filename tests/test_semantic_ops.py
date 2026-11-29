import unittest
try:
    import torch
except ImportError:
    torch = None


def targets(exported):
    return {str(n.target) for n in exported.graph.nodes if n.op == 'call_function'}


@unittest.skipIf(torch is None, 'optional PyTorch')
class SemanticOps(unittest.TestCase):
    def test_unknown_preserve_name_is_rejected(self):
        from tplmachine.semantic_ops import resolve
        with self.assertRaisesRegex(ValueError, 'Unknown preserve op'):
            resolve(['aten.not_an_op.default'])

    def test_preserved_ops_survive_the_inference_table(self):
        from tplmachine.public_decompositions import inference_decompositions

        class Block(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.proj = torch.nn.Linear(8, 8)

            def forward(self, q, k, v):
                attended = torch.nn.functional.scaled_dot_product_attention(q, k, v)
                return torch.nn.functional.gelu(self.proj(attended))

        args = tuple(torch.randn(1, 2, 4, 8) for _ in range(3))
        names = ['aten.scaled_dot_product_attention.default', 'aten.gelu.default', 'aten.linear.default']
        with torch.no_grad():
            exported = torch.export.export(Block().eval(), args, strict=False)
        default = targets(exported.run_decompositions(inference_decompositions()))
        kept = exported.run_decompositions(inference_decompositions(names))
        self.assertFalse(set(names) & default)
        self.assertTrue(set(names) <= targets(kept))
        torch.testing.assert_close(kept.module()(*args), exported.module()(*args))

    def test_model_written_fp32_rms_norm_becomes_one_equal_op(self):
        from tplmachine.semantic_ops import recover_rms_norm
        from tplmachine.public_decompositions import inference_decompositions

        class RMSNorm(torch.nn.Module):  # Llama/Qwen form
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.rand(16) + 0.5)

            def forward(self, x):
                h = x.to(torch.float32)
                h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + 1e-6)
                return self.weight * h.to(x.dtype)

        x = torch.randn(2, 5, 16).to(torch.bfloat16)
        with torch.no_grad():
            exported = torch.export.export(RMSNorm().eval(), (x,), strict=False)
        expected = exported.module()(x)
        self.assertEqual(len(recover_rms_norm(exported)), 1)
        self.assertIn('aten.rms_norm.default', targets(exported))
        self.assertNotIn('aten.rsqrt.default', targets(exported))
        torch.testing.assert_close(exported.module()(x), expected, rtol=0, atol=0)
        kept = exported.run_decompositions(inference_decompositions(['aten.rms_norm.default']))
        self.assertIn('aten.rms_norm.default', targets(kept))

    def test_rms_norm_on_a_different_tensor_is_not_recovered(self):
        from tplmachine.semantic_ops import recover_rms_norm

        class T5Style(torch.nn.Module):  # statistics in FP32, scale applied to the BF16 input
            def forward(self, x):
                variance = x.to(torch.float32).pow(2).mean(-1, keepdim=True)
                return x * torch.rsqrt(variance + 1e-6)

        with torch.no_grad():
            exported = torch.export.export(T5Style().eval(), (torch.randn(2, 16).to(torch.bfloat16),), strict=False)
        self.assertEqual(recover_rms_norm(exported), [])


if __name__ == '__main__':
    unittest.main()
