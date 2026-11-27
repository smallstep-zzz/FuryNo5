import unittest


class StaticFrequencyTables(unittest.TestCase):
    def test_folds_only_input_independent_frequency_schedule(self):
        try:
            import torch
        except ImportError:
            self.skipTest('optional PyTorch')
        from tplmachine.public_decompositions import fold_static_frequency_tables

        class Phase(torch.nn.Module):
            def forward(self, position):
                axis = torch.arange(128, dtype=torch.float32, device=position.device)
                table = 10000 ** (2 * torch.div(axis, 2, rounding_mode='floor') / 128)
                dynamic = torch.div(position * 3, 2, rounding_mode='floor')
                return (position / table).sin(), (2 ** (2 * dynamic / 128))

        model = Phase().eval()
        args = (torch.linspace(0, 1, 128),)
        original = torch.export.export(model, args, strict=False)
        lowered, names = fold_static_frequency_tables(original)
        self.assertEqual(len(names), 1)
        self.assertEqual(dict(lowered.named_buffers())[names[0]].dtype, torch.float32)
        self.assertEqual(sum(str(n.target) == 'aten.div.Tensor_mode' for n in lowered.graph.nodes), 1)
        self.assertTrue(any(str(n.target) == 'aten.arange.default' for n in original.graph.nodes))
        for position in (args[0], -args[0]):
            torch.testing.assert_close(lowered(position), model(position), atol=0, rtol=0)
        dynamic_only = torch.export.export(torch.nn.Sigmoid(), args, strict=False)
        self.assertEqual(fold_static_frequency_tables(dynamic_only), (None, []))
try:
 import torch
except ImportError:torch=None
from tplmachine.public_decompositions import checked_int32_token_ids,embedding_as_index_select,stable_log1p,inference_mean,inference_layer_norm,lower_boolean_casts
@unittest.skipIf(torch is None,'PyTorch optional')
class EmbeddingTests(unittest.TestCase):
 def test_boolean_or_preserves_truth_table_broadcast_and_integer_bits(self):
  class Or(torch.nn.Module):
   def forward(self,a,b):return a|b
  cases=[(torch.tensor([[False],[True]]),torch.tensor([[False,True]])),
         (torch.tensor(True),torch.tensor([False,True])),
         (torch.tensor([[False,True],[True,False]]).t(),torch.tensor([[False,True],[False,True]]).t())]
  for a,b in cases:
   ep=torch.export.export(Or(),(a,b),strict=False).run_decompositions({})
   expected=ep.module()(a,b)
   self.assertEqual(lower_boolean_casts(ep),1)
   actual=ep.module()(a,b)
   self.assertTrue(torch.equal(actual,expected));self.assertEqual(actual.stride(),expected.stride())
   self.assertFalse(any(n.target in (torch.ops.aten.bitwise_or.Tensor,torch.ops.aten.__or__.Tensor) for n in ep.graph.nodes))
  a=torch.tensor([3,5],dtype=torch.int32);b=torch.tensor([6,3],dtype=torch.int32)
  ep=torch.export.export(Or(),(a,b),strict=False).run_decompositions({})
  self.assertEqual(lower_boolean_casts(ep),0);self.assertTrue(torch.equal(ep.module()(a,b),a|b))

 def test_boolean_and_uses_selection_but_integer_bits_are_preserved(self):
  class And(torch.nn.Module):
   def forward(self,a,b):return a&b
  cases=[(torch.tensor(True),torch.tensor([[[[True],[False]]]])),
         (torch.tensor([[True],[False]]),torch.tensor([[False,True,True]])),
         (torch.tensor([[True,False],[False,True]]).t(),torch.tensor([[True,True],[False,False]]).t())]
  for a,b in cases:
   ep=torch.export.export(And(),(a,b),strict=False).run_decompositions({})
   expected=ep.module()(a,b)
   self.assertEqual(lower_boolean_casts(ep),1)
   actual=ep.module()(a,b)
   self.assertTrue(torch.equal(actual,expected));self.assertEqual(actual.stride(),expected.stride())
   self.assertFalse(any(n.target in (torch.ops.aten.bitwise_and.Tensor,torch.ops.aten.__and__.Tensor) for n in ep.graph.nodes))
  a=torch.tensor([3,5],dtype=torch.int32);b=torch.tensor([6,3],dtype=torch.int32)
  ep=torch.export.export(And(),(a,b),strict=False).run_decompositions({})
  self.assertEqual(lower_boolean_casts(ep),0);self.assertTrue(torch.equal(ep.module()(a,b),a&b))

 def test_inverted_numeric_mask_uses_one_comparison(self):
  from tplmachine.export import normalize_metadata_assertions
  class Mask(torch.nn.Module):
   def forward(self,x):return ~x.bool()
  value=torch.tensor([0.,-0.,1.,-2.,float('nan'),float('inf')])
  ep=torch.export.export(Mask(),(value,),strict=False).run_decompositions({})
  self.assertEqual(lower_boolean_casts(ep),2)
  normalize_metadata_assertions(ep)
  ops=[n.target for n in ep.graph.nodes if n.op=='call_function']
  self.assertEqual(ops,[torch.ops.aten.eq.Scalar])
  self.assertTrue(torch.equal(ep.module()(value),~value.bool()))

 def test_token_id_adapter_checks_before_narrowing(self):
  ids=torch.tensor([[3,0],[7,2]],dtype=torch.int64).t()
  converted=checked_int32_token_ids(ids,8)
  self.assertEqual(converted.dtype,torch.int32)
  self.assertTrue(converted.is_contiguous())
  self.assertTrue(torch.equal(converted.long(),ids))
  for invalid in ([-1],[8],[2**32+1]):
   with self.subTest(invalid=invalid),self.assertRaisesRegex(ValueError,'outside vocabulary'):
    checked_int32_token_ids(torch.tensor(invalid),8)

 def test_boolean_cast_rewrite_keeps_values_and_output_contract(self):
  class Bool(torch.nn.Module):
   def forward(self,x):return x.to(torch.bool)
  for dtype in (torch.float32,torch.bfloat16):
   x=torch.tensor([[0.,-0.,1.,float('nan')],[-2.,0.,float('inf'),-float('inf')]],dtype=dtype).t()
   ep=torch.export.export(Bool(),(x,),strict=False).run_decompositions()
   self.assertEqual(lower_boolean_casts(ep),1);actual=ep.module()(x)
   self.assertTrue(torch.equal(actual,x.to(torch.bool)));self.assertEqual(actual.stride(),x.to(torch.bool).stride())
 def test_forward_values_shapes_dtypes_and_padding(self):
  weight=torch.arange(40,dtype=torch.float32).reshape(10,4)
  for dtype in (torch.int32,torch.int64):
   for ids in (torch.tensor(2,dtype=dtype),torch.tensor([0,2,2],dtype=dtype),torch.tensor([[0,2],[7,1]],dtype=dtype)):
    actual=embedding_as_index_select(weight,ids,padding_idx=0)
    self.assertTrue(torch.equal(actual,torch.nn.functional.embedding(ids,weight,padding_idx=0)))
 def test_autograd_is_rejected(self):
  with self.assertRaises(ValueError):embedding_as_index_select(torch.ones(10,4,requires_grad=True),torch.tensor([1]))
 def test_log1p_extremes_and_small_values(self):
  for dtype in (torch.float32,torch.bfloat16):
   x=torch.tensor([-1.,-.999,-.5,-1e-8,-0.,0.,1e-8,1e-4,.01,1.,100.,float('inf'),float('nan')],dtype=dtype)
   torch.testing.assert_close(stable_log1p(x),torch.log1p(x),atol=1e-7,rtol=1e-6 if dtype==torch.float32 else .008,equal_nan=True)
 def test_mean_and_layer_norm_across_dtypes(self):
  torch.manual_seed(29)
  for dtype in (torch.float32,torch.bfloat16):
   x=torch.randn(2,5,16).to(dtype);w=torch.randn(16).to(dtype);b=torch.randn(16).to(dtype)
   for dims in ((-1,),(-2,-1),None,[]):
    torch.testing.assert_close(inference_mean(x,dims,True),torch.mean(x,dim=dims,keepdim=True),atol=1e-6,rtol=.008 if dtype==torch.bfloat16 else 1e-6)
   actual=inference_layer_norm(x,(16,),w,b,1e-5)
   expected=torch.native_layer_norm(x,(16,),w,b,1e-5)
   for a,e in zip(actual,expected):torch.testing.assert_close(a,e,atol=1e-6,rtol=.008 if dtype==torch.bfloat16 else 1e-5)
if __name__=='__main__':unittest.main()
