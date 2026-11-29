"""Semantic Pattern Registry: positive and negative matches, plan and selections (CPU only)."""
import unittest
try:
    import torch
    import torch.nn.functional as F
except ImportError:
    torch = None


def ir_of(fn, *args):
    from tplmachine.semantic_ir import recognize

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.fn = fn

        def forward(self, *values):
            return self.fn(*values)
    return recognize(Model(), args)


def bf16(*shape):
    return torch.randn(*shape).to(torch.bfloat16)


@unittest.skipIf(torch is None, 'optional PyTorch')
class Registry(unittest.TestCase):
    def test_registry_metadata_is_complete(self):
        from tplmachine import semantic_patterns  # noqa: F401
        from tplmachine.semantic_ir import REGISTRY, STAGES
        self.assertGreaterEqual(len(REGISTRY), 25)
        for pattern in REGISTRY.values():
            self.assertIn(pattern.stage, STAGES)
            self.assertTrue(pattern.lowerings, pattern.id)
        self.assertTrue(REGISTRY['llm.kv_cache_update'].stateful)

    def test_recognition_does_not_change_the_graph(self):
        w = torch.nn.Linear(8, 8)
        x = torch.randn(2, 8)
        model = torch.nn.Sequential(w, torch.nn.GELU()).eval()
        exported = torch.export.export(model, (x,), strict=False)
        before = str(exported.graph)
        from tplmachine.semantic_ir import recognize
        recognize(exported)
        self.assertEqual(str(exported.graph), before)


@unittest.skipIf(torch is None, 'optional PyTorch')
class CommonOps(unittest.TestCase):
    def test_linear_bias_and_linear_activation(self):
        w, b = torch.randn(6, 4), torch.randn(6)
        ir = ir_of(lambda x: (F.linear(x, w, b), F.silu(F.linear(x, w))), torch.randn(3, 4))
        self.assertEqual(ir.by_pattern(), {'linear.activation': 1, 'linear.bias': 1})

    def test_layer_norm_aten_and_model_written(self):
        w, b = torch.ones(8), torch.zeros(8)

        def manual(x):
            mean = x.mean(-1, keepdim=True)
            centered = x - mean
            var = centered.pow(2).mean(-1, keepdim=True)
            return centered * torch.rsqrt(var + 1e-5) * w + b
        ir = ir_of(lambda x: (F.layer_norm(x, [8], w, b), manual(x)), torch.randn(2, 8))
        forms = sorted(n.match.attrs['form'] for n in ir.nodes if n.pattern.id == 'norm.layer')
        self.assertEqual(forms, ['aten', 'model_written'])

    def test_rms_norm_forms_and_restorable_flag(self):
        w = torch.ones(8)

        def llama(x):
            h = x.to(torch.float32)
            h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + 1e-6)
            return w * h.to(x.dtype)

        def t5(x):
            return x * torch.rsqrt(x.to(torch.float32).pow(2).mean(-1, keepdim=True) + 1e-6)
        ir = ir_of(lambda x: (llama(x), t5(x)), bf16(2, 8))
        nodes = [n for n in ir.nodes if n.pattern.id == 'norm.rms']
        self.assertEqual(len(nodes), 2)
        flags = sorted(n.match.attrs['scales_statistics_input'] for n in nodes)
        self.assertEqual(flags, [False, True])
        from tplmachine.semantic_ir import plan
        reasons = [next(o for o in options if o['kind'] == 'preserve_aten')['reason']
                   for node, options in zip(ir.nodes, plan(ir)) if node.pattern.id == 'norm.rms']
        # T5's form is not restorable; Llama's is, but SDK 2026.4.0 refuses the preserved op on the NPU
        self.assertEqual(sorted('restored bitwise' in r for r in reasons), [False, True])
        self.assertTrue(any('SDK 2026.4.0' in r for r in reasons))

    def test_residual_norm_keeps_norm_operands(self):
        w, b = torch.ones(8), torch.zeros(8)
        ir = ir_of(lambda x, y: F.layer_norm(x + y, [8], w, b), torch.randn(2, 8), torch.randn(2, 8))
        self.assertEqual(ir.by_pattern(), {'norm.residual_layer': 1})
        self.assertEqual(set(ir.nodes[0].match.inputs), {'input', 'residual', 'branch', 'weight', 'bias'})

    def test_softmax_and_silu_model_written(self):
        def softmax(x):
            e = torch.exp(x - x.amax(-1, keepdim=True))
            return e / e.sum(-1, keepdim=True)
        ir = ir_of(lambda x: (softmax(x), x * torch.sigmoid(x)), torch.randn(2, 5))
        self.assertEqual(ir.by_pattern(), {'activation': 1, 'softmax': 1})

    def test_swiglu_geglu_and_bias_blocks_the_official_mlp(self):
        g, u, d = bf16(16, 8), bf16(16, 8), bf16(8, 16)
        gb = bf16(16)
        swiglu = lambda x: F.linear(F.silu(F.linear(x, g)) * F.linear(x, u), d)
        geglu = lambda x: F.linear(F.gelu(F.linear(x, g), approximate='tanh') * F.linear(x, u), d)
        biased = lambda x: F.linear(F.silu(F.linear(x, g, gb)) * F.linear(x, u), d)
        ir = ir_of(lambda x: (swiglu(x), geglu(x), biased(x)), bf16(3, 8))
        self.assertEqual(ir.by_pattern(), {'mlp.geglu': 1, 'mlp.swiglu': 2})
        from tplmachine.semantic_ir import plan
        official = [o[0]['applies'] for n, o in zip(ir.nodes, plan(ir)) if n.pattern.id == 'mlp.swiglu']
        self.assertEqual(sorted(official), [False, True])

    def test_cast_roundtrip_and_layout_chain(self):
        ir = ir_of(lambda x: (x.float().to(torch.bfloat16) + 1, x.transpose(0, 1).reshape(4, 3).contiguous() * 2),
                   bf16(3, 4))
        self.assertIn('layout.cast_roundtrip', ir.by_pattern())
        self.assertIn('layout.chain', ir.by_pattern())


@unittest.skipIf(torch is None, 'optional PyTorch')
class ModelStructures(unittest.TestCase):
    def attention_block(self, kv_heads, causal=False):
        class Attn(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.q = torch.nn.Linear(16, 16, bias=False)
                self.k = torch.nn.Linear(16, 4 * kv_heads, bias=False)
                self.v = torch.nn.Linear(16, 4 * kv_heads, bias=False)

            def forward(self, x):
                b, s, _ = x.shape
                q = self.q(x).view(b, s, 4, 4).transpose(1, 2)
                k = self.k(x).view(b, s, kv_heads, 4).transpose(1, 2)
                v = self.v(x).view(b, s, kv_heads, 4).transpose(1, 2)
                if kv_heads != 4:  # HF repeat_kv
                    rep = 4 // kv_heads
                    k = k[:, :, None].expand(b, kv_heads, rep, s, 4).reshape(b, 4, s, 4)
                    v = v[:, :, None].expand(b, kv_heads, rep, s, 4).reshape(b, 4, s, 4)
                return F.scaled_dot_product_attention(q, k, v, is_causal=causal)
        from tplmachine.semantic_ir import recognize
        model = Attn().to(torch.bfloat16).eval()
        return recognize(model, (bf16(2, 5, 16),))

    def test_attention_kinds(self):
        for heads, kind in ((4, 'MHA'), (2, 'GQA'), (1, 'MQA')):
            ir = self.attention_block(heads, causal=True)
            node = next(n for n in ir.nodes if n.pattern.id == 'attention')
            self.assertEqual((node.match.attrs['kind'], node.match.attrs['causal']), (kind, True), heads)
            self.assertIn('attention.qkv_projection', ir.by_pattern())

    def test_only_mha_selects_the_official_attention_kernel(self):
        from tplmachine.semantic_ir import selections
        self.assertIn('sdpa', selections(self.attention_block(4))['official_kernels'])
        self.assertNotIn('sdpa', selections(self.attention_block(2))['official_kernels'])

    def test_model_written_attention_with_scale_and_mask(self):
        def attention(q, k, v, mask):
            scores = torch.matmul(q, k.transpose(-1, -2)) * 0.5 + mask
            return torch.matmul(torch.softmax(scores, -1), v)
        args = (torch.randn(1, 2, 4, 8), torch.randn(1, 2, 4, 8), torch.randn(1, 2, 4, 8), torch.zeros(1, 1, 4, 4))
        ir = ir_of(attention, *args)
        node = next(n for n in ir.nodes if n.pattern.id == 'attention')
        self.assertEqual((node.match.attrs['form'], node.match.attrs['scale'], node.match.attrs['masked']),
                         ('model_written', 0.5, True))

    def test_rope_rotate_half(self):
        def rotate_half(x):
            return torch.cat((-x[..., 4:], x[..., :4]), dim=-1)
        ir = ir_of(lambda x, cos, sin: x * cos + rotate_half(x) * sin,
                   torch.randn(1, 2, 3, 8), torch.randn(1, 1, 3, 8), torch.randn(1, 1, 3, 8))
        self.assertEqual(ir.by_pattern(), {'attention.rope': 1})

    def test_conv_bn_act_depthwise_sppf_fpn_pixel_shuffle(self):
        class Vision(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.conv = torch.nn.Conv2d(4, 8, 3, padding=1, bias=False)
                self.bn = torch.nn.BatchNorm2d(8)
                self.dw = torch.nn.Conv2d(8, 8, 3, padding=1, groups=8)
                self.pw = torch.nn.Conv2d(8, 8, 1)
                self.pool = torch.nn.MaxPool2d(5, 1, 2)

            def forward(self, x):
                y = F.silu(self.bn(self.conv(x)))
                y = self.pw(self.dw(y))
                a = self.pool(y); b = self.pool(a); c = self.pool(b)
                spp = torch.cat([y, a, b, c], 1)
                coarse = F.max_pool2d(spp, 2)
                fpn = F.interpolate(coarse, scale_factor=2.0, mode='nearest') + spp
                return F.pixel_shuffle(fpn, 2)
        from tplmachine.semantic_ir import recognize
        ir = recognize(Vision().eval(), (torch.randn(1, 4, 8, 8),))
        found = ir.by_pattern()
        for pattern in ('vision.conv_bn_act', 'vision.depthwise_separable', 'vision.sppf', 'vision.fpn_merge',
                        'vision.pixel_shuffle'):
            self.assertIn(pattern, found)
        conv = next(n for n in ir.nodes if n.pattern.id == 'vision.conv_bn_act')
        self.assertEqual((conv.match.attrs.get('batch_norm'), conv.match.attrs.get('activation')), (True, 'SiLU'))

    def test_msdeform_attention_claims_its_grid_samples(self):
        def deform(value0, value1, grid0, grid1, weights):
            s0 = F.grid_sample(value0, grid0, align_corners=False)
            s1 = F.grid_sample(value1, grid1, align_corners=False)
            return (torch.stack([s0, s1], -2).flatten(-2) * weights).sum(-1)
        args = (torch.randn(2, 4, 6, 6), torch.randn(2, 4, 3, 3), torch.rand(2, 5, 3, 2) * 2 - 1,
                torch.rand(2, 5, 3, 2) * 2 - 1, torch.rand(2, 1, 5, 6))
        ir = ir_of(deform, *args)
        self.assertEqual(ir.by_pattern(), {'vision.msdeform_attn': 1})
        self.assertEqual(ir.nodes[0].match.attrs['levels'], 2)


@unittest.skipIf(torch is None, 'optional PyTorch')
class SpecialStructures(unittest.TestCase):
    def test_gather_reduce_embedding_moe_routing(self):
        table = torch.randn(10, 4)

        def fn(idx, weights, logits):
            gathered = (F.embedding(idx, table) * weights).sum(1)
            top = torch.topk(logits, 2, dim=-1)
            routing = torch.softmax(top.values, -1)
            return gathered, routing, top.indices
        ir = ir_of(fn, torch.randint(0, 10, (3, 5)), torch.rand(3, 5, 1), torch.randn(3, 8))
        found = ir.by_pattern()
        self.assertIn('llm.moe_routing', found)
        self.assertIn('llm.embedding', found)

    def test_report_is_json_serializable(self):
        import json
        w, b = torch.ones(8), torch.zeros(8)
        ir = ir_of(lambda x: F.layer_norm(x, [8], w, b), torch.randn(2, 8))
        text = json.dumps(ir.report())
        self.assertIn('"semantic_op": "LayerNorm"', text)


if __name__ == '__main__':
    unittest.main()


@unittest.skipIf(torch is None, 'optional PyTorch')
class GraphRewrites(unittest.TestCase):
    """Each rewrite changes the graph and keeps the numbers (CPU, original graph as reference)."""

    def export(self, model, *inputs):
        with torch.no_grad():
            return torch.export.export(model.eval(), inputs, strict=False)

    def calls(self, exported):
        return [str(n.target) for n in exported.graph.nodes if n.op == 'call_function']

    def test_cast_roundtrip_is_removed_exactly(self):
        from tplmachine.semantic_rewrites import remove_cast_roundtrip

        class M(torch.nn.Module):
            def forward(self, x):
                return (x.float().to(torch.bfloat16)) * 2

        x = torch.randn(4, 8).bfloat16()
        ep = self.export(M(), x)
        reference = ep.module()(x)
        self.assertEqual(remove_cast_roundtrip(ep)['rewritten'], 1)
        self.assertFalse([c for c in self.calls(ep) if 'to' in c.split('.')[1]])
        self.assertTrue(torch.equal(ep.module()(x), reference))

    def test_cast_with_real_work_between_is_kept(self):
        from tplmachine.semantic_rewrites import remove_cast_roundtrip

        class M(torch.nn.Module):
            def forward(self, x):
                return (x.float() * 3).to(torch.bfloat16)

        ep = self.export(M(), torch.randn(4, 8).bfloat16())
        self.assertEqual(remove_cast_roundtrip(ep)['rewritten'], 0)

    def attention_model(self, heads=4, kv_heads=4, bias=True, repeat=False):
        class M(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.q = torch.nn.Linear(16, heads * 8, bias=bias)
                self.k = torch.nn.Linear(16, kv_heads * 8, bias=bias)
                self.v = torch.nn.Linear(16, kv_heads * 8, bias=bias)

            def forward(self, x):
                b, s, _ = x.shape
                q = self.q(x).view(b, s, heads, 8).transpose(1, 2)
                k = self.k(x).view(b, s, kv_heads, 8).transpose(1, 2)
                v = self.v(x).view(b, s, kv_heads, 8).transpose(1, 2)
                if repeat and heads != kv_heads:  # HF repeat_kv
                    n = heads // kv_heads
                    k = k[:, :, None].expand(b, kv_heads, n, s, 8).reshape(b, heads, s, 8)
                    v = v[:, :, None].expand(b, kv_heads, n, s, 8).reshape(b, heads, s, 8)
                return torch.nn.functional.scaled_dot_product_attention(q, k, v)

        return M()

    def test_qkv_fusion_keeps_numbers_and_replaces_weights(self):
        from tplmachine.semantic_rewrites import fuse_qkv
        for bias in (True, False):
            x = torch.randn(2, 5, 16)
            ep = self.export(self.attention_model(bias=bias), x)
            reference = ep.module()(x)
            names = set(ep.state_dict)
            self.assertEqual(fuse_qkv(ep)['rewritten'], 1)
            self.assertEqual(self.calls(ep).count('aten.linear.default'), 1)
            self.assertEqual(len(ep.state_dict), 2 if bias else 1)  # old parameters are dropped, not shipped twice
            self.assertTrue(names.isdisjoint(ep.state_dict))
            torch.testing.assert_close(ep.module()(x), reference, atol=1e-6, rtol=1e-6)
            ep = ep.run_decompositions({})  # still a valid program for the SDK route
            torch.testing.assert_close(ep.module()(x), reference, atol=1e-6, rtol=1e-6)

    def test_gqa_repeat_is_replaced_by_enable_gqa(self):
        from tplmachine.semantic_rewrites import drop_kv_repeat
        x = torch.randn(2, 5, 16)
        ep = self.export(self.attention_model(heads=4, kv_heads=2, repeat=True), x)
        reference = ep.module()(x)
        self.assertIn('aten.expand.default', self.calls(ep))
        self.assertEqual(drop_kv_repeat(ep)['rewritten'], 1)
        self.assertNotIn('aten.expand.default', self.calls(ep))
        torch.testing.assert_close(ep.module()(x), reference, atol=1e-5, rtol=1e-5)

    def test_mha_is_left_alone_by_gqa_rewrite(self):
        from tplmachine.semantic_rewrites import drop_kv_repeat
        ep = self.export(self.attention_model(), torch.randn(2, 5, 16))
        self.assertEqual(drop_kv_repeat(ep)['rewritten'], 0)

    def test_registry_selects_rewrites_and_run_applies_them(self):
        from tplmachine.semantic_ir import recognize, selections
        from tplmachine.semantic_ops import apply
        x = torch.randn(2, 5, 16)
        ep = self.export(self.attention_model(heads=4, kv_heads=2, repeat=True), x)
        reference = ep.module()(x)
        chosen = selections(recognize(ep))['rewrites']
        self.assertEqual(set(chosen), {'gqa_kv', 'qkv_fusion'})
        receipt = apply(ep, (), chosen)
        self.assertEqual({k: v['rewritten'] for k, v in receipt['rewrites'].items()}, {'qkv_fusion': 1, 'gqa_kv': 1})
        torch.testing.assert_close(ep.module()(x), reference, atol=1e-5, rtol=1e-5)

    def test_unknown_rewrite_is_rejected(self):
        from tplmachine.semantic_rewrites import run
        with self.assertRaisesRegex(ValueError, 'Unknown graph rewrite'):
            run(None, ['nope'])
