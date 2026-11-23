from importlib.util import find_spec
import unittest


@unittest.skipUnless(find_spec('torch'), 'requires PyTorch')
class LayerSplitTests(unittest.TestCase):
    def capture(self, module, inputs):
        from tplmachine.graph_capture import capture_for_export
        return capture_for_export(module.eval(), inputs)

    def test_fused_projection_becomes_one_linear_per_piece(self):
        import torch
        from tplmachine.layer_split import owning_layers, split_layers

        class Block(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.proj = torch.nn.Linear(16, 3 * 8 + 2 * 24)
                self.out = torch.nn.Linear(24, 16)

            def forward(self, x):
                h = self.proj(x)
                qkv, mlp = torch.split(h, [24, 48], dim=-1)
                q, k, v = qkv.chunk(3, dim=-1)
                half = mlp.shape[-1] // 2
                return q + k * v, self.out(torch.nn.functional.silu(mlp[..., :half]) * mlp[..., half:])

        x = torch.randn(1, 5, 16)
        model = Block()
        ep = self.capture(model, (x,))
        silu = next(n for n in ep.graph.nodes if 'silu' in str(n.target))
        (layer, top), = owning_layers(ep.graph, [silu.name])
        self.assertEqual(top, 1)
        applied = split_layers(ep, {layer: 1})
        self.assertEqual([a['kind'] for a in applied], ['linear_pieces'] * len(applied))
        linears = [n for n in ep.graph.nodes if n.target == torch.ops.aten.linear.default]
        widths = sorted(n.meta['val'].shape[-1] for n in linears)
        self.assertNotIn(72, widths)  # the fused 72-wide output is gone
        for got, want in zip(ep.module()(x), model(x)):
            torch.testing.assert_close(got, want, atol=1e-5, rtol=1e-5)

    def test_attention_splits_into_head_groups_per_level(self):
        import torch
        from tplmachine.layer_split import owning_layers, split_layers

        class Attend(torch.nn.Module):
            def forward(self, q, k, v):
                return torch.nn.functional.scaled_dot_product_attention(q, k, v)

        q, k, v = (torch.randn(1, 6, 10, 8) for _ in range(3))
        for level, groups in ((1, 2), (2, 4), (3, 6)):
            ep = self.capture(Attend(), (q, k, v))
            node = next(n for n in ep.graph.nodes if n.target == torch.ops.aten.scaled_dot_product_attention.default)
            self.assertEqual(owning_layers(ep.graph, [node.name]), [(node.name, 3)])  # 6 heads: up to 8 groups
            applied, = split_layers(ep, {node.name: level})
            self.assertEqual(applied['groups'], groups)
            count = sum(n.target == torch.ops.aten.scaled_dot_product_attention.default for n in ep.graph.nodes)
            self.assertEqual(count, groups)
            torch.testing.assert_close(ep.module()(q, k, v), Attend()(q, k, v), atol=1e-5, rtol=1e-5)

    def test_concat_read_by_a_linear_is_tiled_along_tokens(self):
        import torch
        from tplmachine.layer_split import owning_layers, split_layers

        class Out(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.out = torch.nn.Linear(12, 4)

            def forward(self, a, b):
                return self.out(torch.cat([a, b], -1))

        a, b = torch.randn(1, 9, 4), torch.randn(1, 9, 8)
        model = Out()
        ep = self.capture(model, (a, b))
        cat = next(n for n in ep.graph.nodes if n.target == torch.ops.aten.cat.default)
        (layer, top), = owning_layers(ep.graph, [cat.name])
        self.assertEqual(top, 5)
        applied, = split_layers(ep, {layer: 2})
        self.assertEqual(applied, {'layer': layer, 'kind': 'concat_token_chunks', 'chunks': 4})
        torch.testing.assert_close(ep.module()(a, b), model(a, b), atol=1e-5, rtol=1e-5)

    def test_single_head_attention_is_not_a_split_candidate(self):
        import torch
        from tplmachine.layer_split import owning_layers, split_layers

        class Attend(torch.nn.Module):
            def forward(self, q, k, v):
                return torch.nn.functional.scaled_dot_product_attention(q, k, v)

        q, k, v = (torch.randn(1, 1, 10, 8) for _ in range(3))
        ep = self.capture(Attend(), (q, k, v))
        node = next(n for n in ep.graph.nodes if n.target == torch.ops.aten.scaled_dot_product_attention.default)
        self.assertEqual(owning_layers(ep.graph, [node.name]), [])
        self.assertEqual(split_layers(ep, {node.name: 1}), [])

    def test_concat_alias_is_normalized_to_cat(self):
        import torch

        class Join(torch.nn.Module):
            def forward(self, a, b):
                return torch.concat([a, b], -1) * 2

        a, b = torch.randn(2, 3), torch.randn(2, 5)
        ep = self.capture(Join(), (a, b))
        targets = {n.target for n in ep.graph.nodes if n.op == 'call_function'}
        self.assertNotIn(torch.ops.aten.concat.default, targets)
        self.assertIn(torch.ops.aten.cat.default, targets)
        torch.testing.assert_close(ep.module()(a, b), Join()(a, b))

    def test_admitted_layers_and_other_readers_stay_whole(self):
        import torch
        from tplmachine.layer_split import split_layers

        class Whole(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.proj = torch.nn.Linear(4, 8)

            def forward(self, x):
                h = self.proj(x)
                return h * 2, h[..., :4]  # one reader uses the whole output

        ep = self.capture(Whole(), (torch.randn(2, 4),))
        before = str(ep.graph)
        linear = next(n for n in ep.graph.nodes if n.target == torch.ops.aten.linear.default)
        self.assertEqual(split_layers(ep, {linear.name: 1}), [])
        self.assertEqual(split_layers(ep, {}), [])
        self.assertEqual(str(ep.graph), before)


if __name__ == '__main__':
    unittest.main()
