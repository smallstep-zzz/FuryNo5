from importlib.util import find_spec
import unittest


@unittest.skipUnless(find_spec('torch'), 'requires PyTorch')
class BoundedPointwiseTests(unittest.TestCase):
    def test_large_binary_pointwise_uses_4096_aligned_slabs(self):
        import torch
        from tplmachine.bounded_pointwise import lower_large_pointwise
        from tplmachine.graph_capture import capture_for_export

        class Mul(torch.nn.Module):
            def forward(self, a, b):
                return a * b

        a, b = (torch.randn(1, 4096, 3072).bfloat16() for _ in range(2))
        ep = capture_for_export(Mul().eval(), (a, b))
        change, = lower_large_pointwise(ep)
        self.assertGreater(change['slabs'], 1)
        cat = next(n for n in ep.graph.nodes if n.target == torch.ops.aten.cat.default)
        sizes = [p.meta['val'].numel() for p in cat.args[0]]
        self.assertTrue(all(n % 4096 == 0 for n in sizes[:-1]), sizes)
        self.assertEqual(sum(sizes), a.numel())
        torch.testing.assert_close(ep.module()(a, b), a * b, atol=0, rtol=0)


if __name__ == '__main__':
    unittest.main()
