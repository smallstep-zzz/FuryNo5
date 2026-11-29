import unittest
try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, 'optional PyTorch')
class ScalarTensorOperands(unittest.TestCase):
    def test_zero_dim_constant_becomes_an_equal_literal_scalar(self):
        from tplmachine.exact_scalar_division import fold_scalar_tensor_operands

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer('scale', torch.tensor(0.125 + 2**-9, dtype=torch.bfloat16))
                self.register_buffer('vector', torch.ones(3, dtype=torch.bfloat16))

            def forward(self, x):
                return (self.scale * x) - self.scale + x * self.vector

        x = torch.randn(2, 3).to(torch.bfloat16)
        exported = torch.export.export(Model(), (x,), strict=False)
        expected = exported.module()(x)
        changed = fold_scalar_tensor_operands(exported)
        targets = [str(n.target) for n in exported.graph.nodes if n.op == 'call_function']
        self.assertEqual(len(changed), 2)
        self.assertIn('aten.mul.Scalar', targets)
        self.assertIn('aten.sub.Scalar', targets)
        self.assertIn('aten.mul.Tensor', targets)  # a rank-1 buffer stays a tensor operand
        torch.testing.assert_close(exported.module()(x), expected, rtol=0, atol=0)


if __name__ == '__main__':
    unittest.main()
