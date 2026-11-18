import unittest

import torch

from tplmachine.edf_export import bind_exported
from tplmachine.execution_plan import _node_scope
from tplmachine.graph_capture import capture_for_export
from tplmachine.static_sdpa import lower_static_sdpa


class MaskCasts(torch.nn.Module):
    def forward(self, x, mask):
        keep = mask.to('cpu', torch.bool)  # aten.to.device, as Transformers 5 mask builders emit it
        same = torch.ops.aten.to.dtype_layout(keep, dtype=torch.bool, layout=torch.strided, device=torch.device('cpu'))
        return (x * same.to(x.dtype),)


class PaddedAttention(torch.nn.Module):
    def forward(self, q, k, v, mask):
        n = q.shape[2]
        rows = torch.arange(n).unsqueeze(1).unsqueeze(0).unsqueeze(0)
        cols = torch.arange(n).unsqueeze(0).unsqueeze(0).unsqueeze(0)
        keep = (cols <= rows) & mask.to(torch.bool).view(1, 1, 1, n)
        return (torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=keep) * 2,)  # SDPA itself is not an output ABI


class ModeSupport(unittest.TestCase):
    def test_tensor_casts_are_canonical(self):
        x, mask = torch.randn(2, 8), torch.tensor([[1, 0] * 4] * 2, dtype=torch.int32)
        ep = capture_for_export(MaskCasts(), (x, mask))
        targets = {str(n.target) for n in ep.graph.nodes if n.op == 'call_function'}
        self.assertFalse(targets & {'aten.to.device', 'aten.to.dtype_layout'})
        torch.testing.assert_close(ep.module()(x, mask)[0], MaskCasts()(x, mask)[0], rtol=0, atol=0)

    def test_padded_causal_attention_tiles_exactly(self):
        torch.manual_seed(0)
        q, k, v = (torch.randn(1, 4, 16, 8, dtype=torch.bfloat16) for _ in range(3))
        mask = torch.ones(1, 16, dtype=torch.int32); mask[0, 10:] = 0
        model = PaddedAttention()
        ep = capture_for_export(model, (q, k, v, mask))
        lowered = lower_static_sdpa(ep, bind_exported(ep, (q, k, v, mask)), working_set_bytes=16 << 10)  # forces head/query tiles
        self.assertEqual(len(lowered), 1)
        self.assertTrue(lowered[0]['dynamic_padding'] and lowered[0]['causal'])
        self.assertGreater(sum(lowered[0]['tile_counts'].values()), 3)  # really tiled
        torch.testing.assert_close(ep.module()(q, k, v, mask)[0].float(), model(q, k, v, mask)[0].float(),
                                   rtol=2e-2, atol=2e-2)

    def test_node_scope_is_deepest_module_path(self):
        class Inner(torch.nn.Module):
            def forward(self, x):
                return x + 1

        class Outer(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.layers = torch.nn.ModuleList([Inner(), Inner()])

            def forward(self, x):
                return self.layers[1](x) * 2

        ep = torch.export.export(Outer(), (torch.randn(2),))
        scopes = {_node_scope(n) for n in ep.graph.nodes if n.op == 'call_function'}
        self.assertIn('layers.1', scopes)
        self.assertIn('', scopes)


if __name__ == '__main__':
    unittest.main()
