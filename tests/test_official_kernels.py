import unittest
try:
    import torch
    import torch.nn.functional as F
except ImportError:
    torch = None


def reference_factory(family, constexpr, bindings):
    """CPU stand-in with each official kernel's argument order; returns a tuple like TclModule."""
    class Reference(torch.nn.Module):
        def forward(self, *args):
            if family == 'sdpa':
                q, k, v, mask = args
                return (F.scaled_dot_product_attention(q, k, v, attn_mask=mask.unsqueeze(1), scale=constexpr['scale']),)
            if family == 'swiglu_mlp':
                x, gate, up, down = args
                return (F.linear(F.silu(F.linear(x, gate)) * F.linear(x, up), down),)
            x, weight, bias = args
            return (F.layer_norm(x, [x.shape[-1]], weight, bias, constexpr['eps']),)
    return Reference()


@unittest.skipIf(torch is None, 'optional PyTorch')
class OfficialKernelRouting(unittest.TestCase):
    def block(self):
        class Block(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.norm = torch.nn.LayerNorm(16)
                self.gate = torch.nn.Linear(16, 32, bias=False)
                self.up = torch.nn.Linear(16, 32, bias=False)
                self.down = torch.nn.Linear(32, 16, bias=False)

            def forward(self, x, q, k, v, mask):
                h = self.norm(x)
                h = h + self.down(F.silu(self.gate(h)) * self.up(h))
                plain = F.scaled_dot_product_attention(q, k, v)
                masked = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
                causal = F.scaled_dot_product_attention(q, k, v, is_causal=True)
                return h, plain + masked + causal

        torch.manual_seed(3)
        model = Block().to(torch.bfloat16).eval()
        q, k, v = (torch.randn(2, 4, 6, 8).to(torch.bfloat16) for _ in range(3))
        mask = torch.rand(2, 1, 6, 6) > 0.3
        mask[..., 0] = True
        return model, (torch.randn(2, 5, 16).to(torch.bfloat16), q, k, v, mask)

    def test_qualified_ops_become_official_calls_with_equal_wiring(self):
        from tplmachine.official_kernels import route_official_kernels
        model, args = self.block()
        routed, receipt = route_official_kernels(model, args, factory=reference_factory)
        self.assertEqual(receipt['routed'], {'layer_norm': 1, 'swiglu_mlp': 1, 'sdpa': 3})
        self.assertEqual(receipt['skipped'], {})
        targets = [str(n.target) for n in routed.graph.nodes if n.op == 'call_function']
        self.assertNotIn('aten.scaled_dot_product_attention.default', targets)
        self.assertNotIn('aten.silu.default', targets)
        with torch.no_grad():
            for got, want in zip(routed(*args), model(*args)):
                torch.testing.assert_close(got, want, rtol=0, atol=0)

    def test_grouped_query_attention_stays_on_the_original_op(self):
        from tplmachine.official_kernels import route_official_kernels

        class GQA(torch.nn.Module):
            def forward(self, q, k, v):
                return F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)

        q = torch.randn(1, 4, 6, 8).to(torch.bfloat16)
        k, v = (torch.randn(1, 2, 6, 8).to(torch.bfloat16) for _ in range(2))
        _, receipt = route_official_kernels(GQA(), (q, k, v), factory=reference_factory)
        self.assertEqual(receipt['routed'], {})
        self.assertEqual(receipt['skipped'], {'dropout and enable_gqa are not routed': 1})

    def test_every_routed_call_builds_its_official_kernel_at_its_shape(self):
        try:
            import furiosa.tcl  # noqa: F401  pure-Python part of furiosa-kernels
        except ImportError:
            self.skipTest('furiosa-kernels is not installed')
        from tplmachine.official_kernels import official_kernel, route_official_kernels
        model, args = self.block()
        _, receipt = route_official_kernels(model, args, factory=reference_factory)
        self.assertEqual(len(receipt['kernels']), 5)
        for item in receipt['kernels']:
            kernel = official_kernel(item['family'], item['constexpr'], item['bindings'])
            self.assertTrue(kernel.dsl.startswith('def '), item)

    def test_routed_module_exports_again_for_the_sdk(self):
        from tplmachine.official_kernels import route_official_kernels
        model, args = self.block()
        routed, _ = route_official_kernels(model, args, factory=reference_factory)
        with torch.no_grad():
            exported = torch.export.export(routed, args, strict=False)
        self.assertTrue(any(n.op == 'call_function' for n in exported.graph.nodes))

    def test_fp32_and_unknown_family_are_not_routed(self):
        from tplmachine.official_kernels import route_official_kernels
        model, args = self.block()
        model = model.float()
        args = tuple(a.float() if a.is_floating_point() else a for a in args)
        routed, receipt = route_official_kernels(model, args, factory=reference_factory)
        self.assertEqual(receipt['routed'], {})
        with self.assertRaisesRegex(ValueError, 'Unknown official kernel family'):
            route_official_kernels(model, args, ['flash'], factory=reference_factory)


if __name__ == '__main__':
    unittest.main()
