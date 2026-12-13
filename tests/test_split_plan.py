import json
import tempfile
import unittest
from pathlib import Path

import torch

from furyno5.coarse_export import capture_stage
from furyno5.split_plan import applied_split_plan, load_split_plan, sink_mask_row_slices, tag_split_chunks


class BiasedAttention(torch.nn.Module):
    """SAM-style global attention: an additive mask with one row per query (decomposed rel-pos)."""
    def __init__(self, heads=2, tokens=256, dim=8):
        super().__init__()
        self.bias = torch.nn.Parameter(torch.randn(1, heads, tokens, tokens) * .1)
        self.proj = torch.nn.Linear(dim, dim)

    def forward(self, q, k, v):
        return self.proj(torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=self.bias))


def plan(chunks, q=(1, 2, 256, 8), k=(1, 2, 256, 8)):
    return dict(schema='furyfast.split-plan.v1', budget_bytes=1,
                rules=[dict(op='scaled_dot_product_attention', q_shape=list(q), k_shape=list(k),
                            split=dict(axis='query', chunks=chunks), why={})])


def sdpa_nodes(exported):
    return [n for n in exported.graph.nodes if 'scaled_dot_product' in str(n.target)]


class SplitPlanTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.model = BiasedAttention().eval()
        self.args = tuple(torch.randn(1, 2, 256, 8) for _ in range(3))

    def test_query_chunks_match_the_whole_attention(self):
        hits = {}
        with applied_split_plan(plan(4), hits):
            exported = torch.export.export(self.model, self.args, strict=False)
        self.assertEqual(len(sdpa_nodes(exported)), 4)
        self.assertEqual(hits, {'scaled_dot_product_attention [1, 2, 256, 8]x[1, 2, 256, 8]': 1})
        torch.testing.assert_close(exported.module()(*self.args), self.model(*self.args), rtol=1e-5, atol=1e-6)
        # the patch is gone after the block
        self.assertEqual(len(sdpa_nodes(torch.export.export(self.model, self.args, strict=False))), 1)

    def test_capture_records_which_rules_matched(self):
        with tempfile.TemporaryDirectory() as root:
            cases = {'a': self.args, 'b': tuple(torch.randn(1, 2, 256, 8) for _ in range(3))}
            contract = capture_stage(self.model, cases, Path(root)/'captured', split_plan=plan(8))
            self.assertEqual(contract['split_plan'], {'hits': {'scaled_dot_product_attention [1, 2, 256, 8]x[1, 2, 256, 8]': 1}, 'mask_slices_moved': 0, 'chunks_tagged': 8})
            saved = torch.export.load(Path(root)/'captured'/'stage.pt2')
            self.assertEqual(len(sdpa_nodes(saved)), 8)

    def test_other_shapes_and_causal_calls_stay_whole(self):
        for rule, kwargs in ((plan(4, q=(1, 2, 128, 8), k=(1, 2, 128, 8)), {}), (plan(4), {'is_causal': True})):
            hits = {}
            with self.subTest(kwargs=kwargs), applied_split_plan(rule, hits):
                q, k, v = self.args
                y = torch.nn.functional.scaled_dot_product_attention(q, k, v, **kwargs)
                torch.testing.assert_close(y, torch.nn.functional.scaled_dot_product_attention(q, k, v, **kwargs))
                self.assertEqual(hits, {})

    def test_column_chunks_match_the_whole_linear(self):
        model, x, hits = torch.nn.Linear(12, 24).eval(), torch.randn(2, 5, 12), {}
        rule = dict(op='linear', x_shape=[2, 5, 12], w_shape=[24, 12], split=dict(axis='columns', chunks=3), why={})
        with applied_split_plan(dict(schema='furyfast.split-plan.v1', budget_bytes=1, rules=[rule]), hits):
            exported = torch.export.export(model, (x,), strict=False)
        self.assertEqual(sum('linear' in str(n.target) for n in exported.graph.nodes), 3)
        self.assertEqual(hits, {'linear [2, 5, 12]x[24, 12] columns': 1})
        torch.testing.assert_close(exported.module()(x), model(x))

    def test_two_split_calls_in_one_module_get_their_own_chunk_scopes(self):
        class Two(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.a, self.b = torch.nn.Linear(12, 24), torch.nn.Linear(12, 24)

            def forward(self, x):
                return self.a(x), self.b(x)

        rule = dict(op='linear', x_shape=[2, 5, 12], w_shape=[24, 12], split=dict(axis='columns', chunks=3), why={})
        with applied_split_plan(dict(schema='furyfast.split-plan.v1', budget_bytes=1, rules=[rule]), {}):
            exported = torch.export.export(Two().eval(), (torch.randn(2, 5, 12),), strict=False)
        self.assertEqual(tag_split_chunks(exported), 6)
        scopes = {str(list(n.meta['nn_module_stack'].values())[-1][0]) for n in exported.graph.nodes
                  if 'linear' in str(n.target)}
        self.assertEqual(len(scopes), 6)

    def test_plan_is_checked_and_can_be_read_from_a_file(self):
        with self.assertRaisesRegex(ValueError, 'schema'):
            load_split_plan(dict(plan(4), schema='other'))
        with self.assertRaisesRegex(ValueError, 'divide'):
            load_split_plan(plan(3))
        whole = plan(4); whole['rules'][0]['split'] = None
        self.assertEqual(load_split_plan(whole), {})
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)/'split_plan.json'; path.write_text(json.dumps(plan(4)))
            self.assertEqual(load_split_plan(str(path)), {('scaled_dot_product_attention', (1, 2, 256, 8), (1, 2, 256, 8)): 4})

    def test_linear_and_matmul_run_in_row_chunks(self):
        class Mlp(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.fc = torch.nn.Linear(8, 32)
            def forward(self, x):
                h = self.fc(x)
                return h @ h.transpose(-1, -2)
        model, x = Mlp().eval(), torch.randn(1, 3, 64, 8)
        rules = [dict(op='linear', x_shape=[1, 3, 64, 8], w_shape=[32, 8], split=dict(axis='rows', chunks=4), why={}),
                 dict(op='matmul', a_shape=[1, 3, 64, 32], b_shape=[1, 3, 32, 64], split=dict(axis='rows', chunks=2), why={})]
        hits = {}
        with applied_split_plan(dict(schema='furyfast.split-plan.v1', budget_bytes=1, rules=rules), hits):
            exported = torch.export.export(model, (x,), strict=False)
        self.assertEqual(hits, {'linear [1, 3, 64, 8]x[32, 8]': 1, 'matmul [1, 3, 64, 32]x[1, 3, 32, 64]': 1})
        targets = [str(n.target) for n in exported.graph.nodes]
        self.assertEqual(sum('linear' in t for t in targets), 4)
        self.assertEqual(sum('matmul' in t for t in targets), 2)
        torch.testing.assert_close(exported.module()(x), model(x), rtol=1e-5, atol=1e-5)
        self.assertEqual(torch.Tensor.__matmul__.__name__, '__matmul__')
        with self.assertRaisesRegex(ValueError, 'unsupported'):
            load_split_plan(dict(schema='furyfast.split-plan.v1', rules=[dict(rules[0], split=dict(axis='query', chunks=4))]))

    def test_decomposed_bias_rows_are_built_per_chunk(self):
        class DecomposedBias(torch.nn.Module):
            """SAM global attention: bias = (rel_h + rel_w).view(B, H, N, N) over an h x w grid."""
            def __init__(self, heads=2, side=16):
                super().__init__()
                self.rh = torch.nn.Parameter(torch.randn(heads, side, side))
                self.rw = torch.nn.Parameter(torch.randn(heads, side, side))
                self.heads, self.side = heads, side
            def forward(self, q, k, v):
                n, s = q.shape[-2], self.side
                rel_h = q.view(1, self.heads, s, s, -1).sum(-1, keepdim=True) * self.rh[None, :, :, None, :]    # (q_h, q_w, k_h)
                rel_w = q.view(1, self.heads, s, s, -1).mean(-1, keepdim=True) * self.rw[None, :, None, :, :]   # (q_h, q_w, k_w)
                bias = (rel_h.reshape(1, self.heads, n, s, 1) + rel_w.reshape(1, self.heads, n, 1, s)).view(1, self.heads, n, n)
                return torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        model = DecomposedBias().eval()
        args = tuple(torch.randn(1, 2, 256, 8) for _ in range(3))
        with applied_split_plan(plan(4), {}):
            exported = torch.export.export(model, args, strict=False)
        self.assertEqual(sink_mask_row_slices(exported), 4)
        adds = [n for n in exported.graph.nodes if n.target is torch.ops.aten.add.Tensor]
        self.assertEqual(len(adds), 4)
        self.assertTrue(all(list(n.meta['val'].shape) == [1, 2, 64, 16, 16] for n in adds))
        self.assertTrue(all('nn_module_stack' in n.meta for n in adds))
        torch.testing.assert_close(exported.module()(*args), model(*args), rtol=1e-5, atol=1e-5)
        self.assertEqual(sink_mask_row_slices(exported), 0)

    def test_chunks_become_module_boundaries_for_bisection(self):
        from furyno5.coarse_adaptive import semantic_bisection
        with applied_split_plan(plan(4), {}):
            exported = torch.export.export(self.model, self.args, strict=False)
        self.assertEqual(tag_split_chunks(exported), 4)
        with tempfile.TemporaryDirectory() as root:   # tags survive save/load, which the builder reads
            torch.export.save(exported, Path(root)/'s.pt2')
            graph = torch.export.load(Path(root)/'s.pt2').module().graph
        nodes = [dict(name=n.name, op=n.target.__name__.split('.')[0], inputs=[a.name for a in n.all_input_nodes], modules=[str(v[0]) for v in n.meta.get('nn_module_stack', {}).values()])
                 for n in graph.nodes if n.op == 'call_function']
        chunk = [n['modules'][-1] for n in nodes if 'scaled_dot_product' in n['name']]
        self.assertEqual(len(set(chunk)), 4)
        self.assertTrue(all(c.endswith(f'split_chunk_{i}') for i, c in enumerate(chunk)))
        try:   # pieces of one layer never go to different EDFs
            halves, _ = semantic_bisection(nodes, [n['name'] for n in nodes])
            self.assertIn(0, [sum('scaled_dot_product' in name for name in half) for half in halves])
        except ValueError:
            pass
        self.assertEqual(tag_split_chunks(exported), 0)


if __name__ == '__main__':
    unittest.main()


class EinsumConvTest(unittest.TestCase):
    def test_einsum_and_conv2d_run_in_row_chunks(self):
        class Net(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.conv = torch.nn.Conv2d(3, 4, 3, stride=2, padding=(1, 2), dilation=(2, 1))
                self.rel = torch.nn.Parameter(torch.randn(8, 8, 4))
            def forward(self, x):
                h = self.conv(x).permute(0, 2, 3, 1)[:, :8, :8]          # b h w c
                return torch.einsum('bhwc,hkc->bhwk', h, self.rel)
        torch.manual_seed(0)
        model, x = Net().eval(), torch.randn(1, 3, 18, 20)
        conv_rows = (18 + 2 - 2*2 - 1) // 2 + 1   # 8
        rules = [dict(op='conv2d', x_shape=[1, 3, 18, 20], w_shape=[4, 3, 3, 3], stride=[2, 2], padding=[1, 2],
                      dilation=[2, 1], groups=1, split=dict(axis='rows', chunks=4), why={}),
                 dict(op='einsum', equation='bhwc,hkc->bhwk', a_shape=[1, 8, 8, 4], b_shape=[8, 8, 4],
                      split=dict(axis='rows', chunks=2), why={})]
        self.assertEqual(conv_rows, 8)
        hits = {}
        with applied_split_plan(dict(schema='furyfast.split-plan.v1', budget_bytes=1, rules=rules), hits):
            exported = torch.export.export(model, (x,), strict=False)
        self.assertEqual(hits, {'conv2d [1, 3, 18, 20]x[4, 3, 3, 3] stride[2, 2]': 1,
                                'einsum [1, 8, 8, 4]x[8, 8, 4] bhwc,hkc->bhwk': 1})
        self.assertEqual(sum('conv2d' in str(n.target) for n in exported.graph.nodes), 4)
        torch.testing.assert_close(exported.module()(x), model(x), rtol=1e-5, atol=1e-5)
        self.assertEqual(tag_split_chunks(exported), 6)
        with self.assertRaisesRegex(ValueError, 'do not divide'):
            load_split_plan(dict(schema='furyfast.split-plan.v1', rules=[dict(rules[1], split=dict(axis='rows', chunks=3))]))
        with self.assertRaisesRegex(ValueError, 'do not divide'):   # h and w are in both operands: no split axis
            load_split_plan(dict(schema='furyfast.split-plan.v1', rules=[dict(rules[1], equation='hwc,hwc->hw', a_shape=[8, 8, 4])]))
        # SAM's w term: w is in both operands, so h (first operand only) is split
        a, rw = torch.randn(2, 8, 6, 4), torch.randn(6, 5, 4)
        rule = dict(op='einsum', equation='bhwc,wkc->bhwk', a_shape=[2, 8, 6, 4], b_shape=[6, 5, 4], split=dict(axis='rows', chunks=4), why={})
        with applied_split_plan(dict(schema='furyfast.split-plan.v1', rules=[rule]), hits := {}):
            y = torch.einsum('bhwc,wkc->bhwk', a, rw)
        self.assertEqual(len(hits), 1)
        torch.testing.assert_close(y, torch.einsum('bhwc,wkc->bhwk', a, rw))
