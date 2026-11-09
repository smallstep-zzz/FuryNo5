import unittest
try:
 import torch
except ImportError:torch=None
from tplmachine.public_decompositions import embedding_as_index_select,stable_log1p,inference_mean,inference_layer_norm,lower_boolean_casts
@unittest.skipIf(torch is None,'PyTorch optional')
class EmbeddingTests(unittest.TestCase):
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
