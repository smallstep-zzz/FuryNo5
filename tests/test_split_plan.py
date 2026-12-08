import json
import tempfile
import unittest
from pathlib import Path

import torch

from tplmachine.coarse_export import capture_stage
from tplmachine.split_plan import applied_split_plan, load_split_plan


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
        self.assertEqual(hits, {'[1, 2, 256, 8]x[1, 2, 256, 8]': 1})
        torch.testing.assert_close(exported.module()(*self.args), self.model(*self.args), rtol=1e-5, atol=1e-6)
        # the patch is gone after the block
        self.assertEqual(len(sdpa_nodes(torch.export.export(self.model, self.args, strict=False))), 1)

    def test_capture_records_which_rules_matched(self):
        with tempfile.TemporaryDirectory() as root:
            cases = {'a': self.args, 'b': tuple(torch.randn(1, 2, 256, 8) for _ in range(3))}
            contract = capture_stage(self.model, cases, Path(root)/'captured', split_plan=plan(8))
            self.assertEqual(contract['split_plan'], {'hits': {'[1, 2, 256, 8]x[1, 2, 256, 8]': 1}})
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

    def test_plan_is_checked_and_can_be_read_from_a_file(self):
        with self.assertRaisesRegex(ValueError, 'schema'):
            load_split_plan(dict(plan(4), schema='other'))
        with self.assertRaisesRegex(ValueError, 'divide'):
            load_split_plan(plan(3))
        whole = plan(4); whole['rules'][0]['split'] = None
        self.assertEqual(load_split_plan(whole), {})
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)/'split_plan.json'; path.write_text(json.dumps(plan(4)))
            self.assertEqual(load_split_plan(str(path)), {((1, 2, 256, 8), (1, 2, 256, 8)): 4})


if __name__ == '__main__':
    unittest.main()
