import unittest
import torch
from tplmachine.coarse_state import materialize_frozen_state


class CoarseStateTests(unittest.TestCase):
    def test_offset_weight_view_keeps_cpu_bits(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.arange(48.).reshape(12,4)[4:8], requires_grad=False)
            def forward(self,x):return x @ self.weight.t()
        x = torch.randn(3,4)
        ep = torch.export.export(Model(),(x,),strict=False).run_decompositions({})
        expected = ep.module()(x)
        changed = materialize_frozen_state(ep)
        self.assertEqual(len(changed),1)
        self.assertEqual(ep.state_dict['weight'].storage_offset(),0)
        self.assertTrue(torch.equal(expected.view(torch.uint8),ep.module()(x).view(torch.uint8)))
        self.assertEqual(materialize_frozen_state(ep),[])

    def test_mutation_and_trainable_state_are_rejected(self):
        class Model(torch.nn.Module):
            def __init__(self):super().__init__();self.weight=torch.nn.Parameter(torch.ones(4))
            def forward(self,x):return x*self.weight
        ep=torch.export.export(Model(),(torch.ones(4),),strict=False)
        with self.assertRaisesRegex(ValueError,'frozen'):materialize_frozen_state(ep)
