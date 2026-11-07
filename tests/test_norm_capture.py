import unittest

from tplmachine.research.corpus import module_fixture


class LayerNormCaptureTests(unittest.TestCase):
 def test_channel_first_override_is_verified_without_class_name(self):
  import torch
  class ChannelNorm(torch.nn.LayerNorm):
   def forward(self,x):
    return torch.nn.functional.layer_norm(x.permute(0,2,3,1),self.normalized_shape,self.weight,self.bias,self.eps).permute(0,3,1,2)
  for dtype in (torch.float32,torch.bfloat16):
   with self.subTest(dtype=dtype):
    torch.manual_seed(9)
    module=ChannelNorm(6).to(dtype=dtype)
    x=torch.randn(2,6,4,3,dtype=dtype);output=module(x)
    family,attrs,values,reference=module_fixture(module,(x,),output)
    self.assertEqual(family,'layer_norm')
    self.assertEqual(attrs['normalized_shape'],[6])
    self.assertEqual(attrs['normalized_axes'],[1])
    self.assertEqual(attrs['channel_axis'],1)
    self.assertIs(values[0],x)
    self.assertIs(reference,output)

 def test_standard_and_verified_trailing_subclass_keep_metadata(self):
  import torch
  class TrailingNorm(torch.nn.LayerNorm):
   def forward(self,x):return super().forward(x)
  for cls in (torch.nn.LayerNorm,TrailingNorm):
   module=cls((3,4));x=torch.randn(2,3,4)
   family,attrs,_,_=module_fixture(module,(x,),module(x))
   self.assertEqual(family,'layer_norm')
   self.assertEqual(attrs,{'eps':module.eps,'affine':True,'normalized_shape':[3,4]})

 def test_changed_subclass_and_instance_forward_are_not_mislabeled(self):
  import torch
  class ChangedNorm(torch.nn.LayerNorm):
   def forward(self,x):return super().forward(x)+1
  module=ChangedNorm(4);x=torch.randn(2,3,4)
  self.assertIsNone(module_fixture(module,(x,),module(x)))
  module=torch.nn.LayerNorm(4)
  module.forward=lambda x:x+2
  self.assertIsNone(module_fixture(module,(x,),module(x)))

 def test_ambiguous_override_axes_are_not_guessed(self):
  import torch
  class ChannelNorm(torch.nn.LayerNorm):
   def forward(self,x):
    return torch.nn.functional.layer_norm(x.movedim(1,-1),self.normalized_shape,self.weight,self.bias,self.eps).movedim(-1,1)
  module=ChannelNorm(4);x=torch.zeros(2,4,4,4)
  self.assertIsNone(module_fixture(module,(x,),module(x)))

 def test_nonaffine_channel_normalization_keeps_single_input(self):
  import torch
  class ChannelNorm(torch.nn.LayerNorm):
   def forward(self,x):
    return torch.nn.functional.layer_norm(x.movedim(1,-1),self.normalized_shape,None,None,self.eps).movedim(-1,1)
  module=ChannelNorm(6,elementwise_affine=False);x=torch.randn(1,6,4,3)
  _,attrs,values,_=module_fixture(module,(x,),module(x))
  self.assertFalse(attrs['affine'])
  self.assertEqual(attrs['normalized_axes'],[1])
  self.assertEqual(len(values),1)

 def test_captured_channel_axes_are_honored_by_both_rule_plans(self):
  import torch
  from tplmachine.research.rules import build,SchedulePlan
  for dtype in (torch.float32,torch.bfloat16):
   x=torch.randn(2,6,4,3,dtype=dtype);w=torch.randn(6,dtype=dtype);b=torch.randn(6,dtype=dtype)
   c={'family':'layer_norm','attributes':{'eps':1e-5,'affine':True,'normalized_shape':[6],
      'normalized_axes':[1],'channel_axis':1},'inputs':[{'dtype':str(dtype).split('.')[-1]}]*3}
   expected=torch.nn.functional.layer_norm(x.movedim(1,-1),(6,),w,b,1e-5).movedim(-1,1)
   for decompose in (False,True):
    actual=build(c,SchedulePlan(decomposition=decompose))(x,w,b)
    torch.testing.assert_close(actual,expected,atol=.02,rtol=.02)


if __name__=='__main__':unittest.main()
