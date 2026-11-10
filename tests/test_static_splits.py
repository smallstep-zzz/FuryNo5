import operator,unittest
try:
 import torch
except ImportError:
 torch=None
from tplmachine.graph_capture import normalize_static_splits,capture_for_export

@unittest.skipIf(torch is None,'optional PyTorch')
class StaticSplits(unittest.TestCase):
 def test_split_and_sizes_reuse_slices_and_preserve_outputs(self):
  for sizes in (3,[2,3,3]):
   class Model(torch.nn.Module):
    def forward(self,x):
     values=torch.split(x,sizes,dim=-1)
     return values[-1],values[0]
   m=Model().eval();x=torch.randn(2,8)
   e=torch.export.export(m,(x,),strict=False)
   self.assertEqual(normalize_static_splits(e),1)
   self.assertFalse(any(n.target is operator.getitem for n in e.graph.nodes))
   actual=e.module()(x);expected=m(x)
   for a,b in zip(actual,expected):torch.testing.assert_close(a,b,atol=0,rtol=0)
   self.assertEqual(normalize_static_splits(e),0)
 def test_split_before_value_consumers_materializes_on_device_graph(self):
  class Model(torch.nn.Module):
   def forward(self,x):
    a,b=x.split(4,dim=-1)
    return a+b
  m=Model();x=torch.randn(2,8);e=capture_for_export(m,(x,))
  self.assertFalse(any('split' in str(n.target) for n in e.graph.nodes))
  torch.testing.assert_close(e.module()(x),m(x),atol=0,rtol=0)
 def test_zero_chunks_are_not_rewritten(self):
  class Model(torch.nn.Module):
   def forward(self,x):return torch.split(x,[0,8],-1)[1]
  e=torch.export.export(Model(),(torch.randn(2,8),),strict=False)
  self.assertEqual(normalize_static_splits(e),0)

if __name__=='__main__':unittest.main()
