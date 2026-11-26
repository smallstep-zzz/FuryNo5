import unittest
try:
 import torch
except ImportError:torch=None
from tplmachine.spatial_convolution import convolution_as_matmul,max_pool_values

@unittest.skipIf(torch is None,'optional PyTorch')
class SpatialConvolution(unittest.TestCase):
 def test_coarse_specs_ignore_only_inert_singleton_strides(self):
  from tplmachine.spatial_convolution import _coarse_dense_specs
  parent=torch.randn(1,8,5,7)
  for value in (parent[:,:4],parent[:,4:],torch.empty_strided((1,4,5,7),(9999,35,7,1))):
   before=(value.shape,value.stride(),value.storage_offset())
   spec=_coarse_dense_specs([value])[0]
   self.assertEqual(spec['stride'],[140,35,7,1])
   self.assertEqual(before,(value.shape,value.stride(),value.storage_offset()))
  for value in (parent[:,:,::2],parent.transpose(2,3),parent[:,::2],parent.expand(2,-1,-1,-1),parent.to(memory_format=torch.channels_last)):
   with self.subTest(stride=value.stride()),self.assertRaises(ValueError):_coarse_dense_specs([value])
  with self.assertRaises(ValueError):_coarse_dense_specs([parent.requires_grad_()])
 def test_values_only_pool_keeps_padding_and_odd_shapes(self):
  for shape in ((1,3,17,19),(1,8,32,32)):
   x=torch.randn(*shape,dtype=torch.bfloat16)
   expected=torch.nn.functional.max_pool2d(x,3,2,1)
   self.assertTrue(torch.equal(max_pool_values(x,[3,3],[2,2],[1,1],[1,1],False),expected))
 def test_spatial_rewrite_keeps_native_pooling(self):
  from tplmachine.spatial_convolution import lower_spatial_convolutions
  from tplmachine.public_decompositions import inference_decompositions
  class Model(torch.nn.Module):
   def __init__(self,indices):
    super().__init__();self.conv=torch.nn.Conv2d(3,8,3,padding=1);self.indices=indices
   def forward(self,x):return torch.nn.functional.max_pool2d(self.conv(x),3,2,1,return_indices=self.indices)
  for indices in (False,True):
   model=Model(indices).eval().requires_grad_(False);inputs=(torch.randn(1,3,9,11),)
   table=inference_decompositions();ep=torch.export.export(model,inputs,strict=False).run_decompositions(table)
   repaired,_=lower_spatial_convolutions(ep,inputs,table)
   torch.testing.assert_close(repaired.module()(*inputs),model(*inputs),atol=3e-5,rtol=1e-5)
   self.assertTrue(any(n.target==torch.ops.aten.max_pool2d_with_indices.default for n in repaired.graph.nodes))
 def test_public_values_strides_padding_and_bias(self):
  torch.manual_seed(26)
  for dtype in (torch.float32,torch.bfloat16):
   for kernel,stride,pad in ((3,1,1),(7,2,3),(1,2,0)):
    x=torch.randn(1,3,17,19).to(dtype);w=torch.randn(8,3,kernel,kernel).to(dtype)
    for bias in (None,torch.randn(8).to(dtype)):
     y=convolution_as_matmul(x,w,bias,[stride]*2,[pad]*2,[1,1],False,[0,0],1)
     expected=torch.nn.functional.conv2d(x,w,bias,stride=stride,padding=pad)
     torch.testing.assert_close(y,expected,atol=.02 if dtype==torch.bfloat16 else 3e-5,rtol=.02 if dtype==torch.bfloat16 else 1e-5)
 def test_grouped_convolution_does_not_silently_change_semantics(self):
  with self.assertRaises(NotImplementedError):convolution_as_matmul(torch.ones(1,2,5,5),torch.ones(2,1,3,3),None,[1,1],[0,0],[1,1],False,[0,0],2)
 def test_exported_graph_rewrite_preserves_public_input_contract(self):
  from tplmachine.spatial_convolution import lower_spatial_convolutions
  from tplmachine.public_decompositions import inference_decompositions
  model=torch.nn.Conv2d(3,8,3,padding=1,bias=False).eval().requires_grad_(False);inputs=(torch.randn(1,3,9,11),)
  table=inference_decompositions();ep=torch.export.export(model,inputs,strict=False).run_decompositions(table)
  repaired,count=lower_spatial_convolutions(ep,inputs,table);self.assertEqual(count,1)
  torch.testing.assert_close(repaired.module()(*inputs),model(*inputs),atol=3e-5,rtol=1e-5)
  self.assertFalse(any(n.target==torch.ops.aten.convolution.default for n in repaired.graph.nodes))
 def test_row_strips_keep_model_output_signature(self):
  # SegFormer-b2..b5: the classifier 1x1 conv is the model output and exceeds the packing budget.
  from tplmachine.spatial_convolution import lower_large_pointwise_convolutions
  conv=torch.nn.Conv2d(768,150,1).to(torch.bfloat16).eval()
  x=torch.randn(1,768,128,128,dtype=torch.bfloat16)
  ep=torch.export.export(conv,(x,))
  self.assertTrue(lower_large_pointwise_convolutions(ep))
  output=[n for n in ep.graph.nodes if n.op=='output'][0]
  self.assertEqual([s.arg.name for s in ep.graph_signature.output_specs],[n.name for n in output.args[0]])
  torch.testing.assert_close(ep.module()(x),conv(x),atol=2e-2,rtol=2e-2)  # CPU BF16 kernels round per shape
