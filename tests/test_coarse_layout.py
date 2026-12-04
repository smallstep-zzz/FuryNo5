"""Reshape-after-transpose materialization keeps values and only touches that pattern."""
import os
import unittest


@unittest.skipUnless(os.environ.get('FURY_TEST_TORCH')=='1','explicit Torch oracle opt-in')
class MaterializeReshapeInputs(unittest.TestCase):
    def test_inserts_copy_only_after_transpose_and_keeps_values(self):
        import torch
        from tplmachine.coarse_layout import materialize_reshape_inputs
        class M(torch.nn.Module):
            def forward(self,x):
                a=x.transpose(1,2).reshape(2,12)   # fed by transpose
                b=(x+1).reshape(2,12)              # plain reshape stays untouched
                return a+b
        x=torch.arange(24.).reshape(2,3,4)
        ep=torch.export.export(M(),(x,),strict=False)
        expected=M()(x)
        self.assertEqual(materialize_reshape_inputs(ep),1)
        clones=[n for n in ep.graph.nodes if n.op=='call_function' and n.target==torch.ops.aten.clone.default]
        self.assertEqual(len(clones),1)
        torch.testing.assert_close(ep.module()(x),expected,atol=0,rtol=0)
        self.assertEqual(materialize_reshape_inputs(ep),0)  # idempotent


if __name__=='__main__':unittest.main()
