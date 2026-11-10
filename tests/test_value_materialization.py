import unittest
try:
 import torch
except ImportError:
 torch=None

@unittest.skipIf(torch is None,'optional PyTorch')
class ValueMaterialization(unittest.TestCase):
 def capture(self,fn,args):
  class Model(torch.nn.Module):
   def forward(self,*args):return fn(*args)
  from tplmachine.graph_capture import capture_for_export
  return capture_for_export(Model(),args)
 def boundaries(self,ep):
  return [n for n in ep.graph.nodes if n.meta.get('tclmachine_layout_boundary')]
 def test_permutation_and_expand_reuse_closed_layout_before_contraction(self):
  from tplmachine.graph_layout import collect_layout
  cases=[(lambda x,w:x.t()@w,(torch.randn(8,4),torch.randn(8,6))),
         (lambda x,w:x.transpose(1,2).bmm(w),(torch.randn(2,8,4),torch.randn(2,8,6))),
         (lambda x,w:x.expand(2,4,8).bmm(w),(torch.randn(1,4,8),torch.randn(2,8,6)))]
  for fn,args in cases:
   ep=self.capture(fn,args);self.assertEqual(len(self.boundaries(ep)),1)
   torch.testing.assert_close(ep.module()(*args),fn(*args),rtol=0,atol=0)
   boundary=self.boundaries(ep)[0];layout=collect_layout(boundary.args[0])
   self.assertIs(layout['last'],boundary)
   self.assertEqual(layout['operations'][-1]['op'],'contiguous')
   from tplmachine.graph_capture import materialize_value_inputs
   materialize_value_inputs(ep);self.assertEqual(len(self.boundaries(ep)),1)
 def test_escaping_or_stride_sensitive_views_are_not_changed(self):
  for fn,args in [(lambda x,w:(x.t(),x.t()@w),(torch.randn(8,4),torch.randn(8,6))),
                  (lambda x,w:x.transpose(0,1).as_strided((4,4),(1,4)),(torch.randn(4,4),torch.randn(4,4)))]:
   ep=self.capture(fn,args)
   # Distinct transpose nodes can be independently packed; the escaping one stays unchanged.
   outputs=next(n for n in ep.graph.nodes if n.op=='output')
   for n in outputs.args[0]:
    if hasattr(n,'meta') and not n.meta['val'].is_contiguous():
     self.assertNotIn('tclmachine_layout_boundary',n.meta)
   torch.testing.assert_close(ep.module()(*args),fn(*args),rtol=0,atol=0)
 def test_inherited_pointwise_layout_is_recomputed(self):
  fn=lambda x,b:(x.transpose(1,2)+b)+b
  args=(torch.randn(2,8,4),torch.randn(8))
  ep=self.capture(fn,args)
  self.assertEqual(len(self.boundaries(ep)),1)
  for node in ep.graph.nodes:
   if str(node.target)=='aten.add.Tensor':self.assertTrue(node.meta['val'].is_contiguous())
  torch.testing.assert_close(ep.module()(*args),fn(*args),rtol=0,atol=0)
 def test_independent_branches_do_not_replay_the_entire_graph_per_boundary(self):
  from unittest.mock import patch
  from torch.fx.passes.fake_tensor_prop import FakeTensorProp
  class Model(torch.nn.Module):
   def forward(self,x):return tuple(x.transpose(1,2)+i for i in range(12))
  calls=[];original=FakeTensorProp.run_node
  def observe(instance,node):calls.append(node.name);return original(instance,node)
  x=torch.randn(2,8,4)
  with patch.object(FakeTensorProp,'run_node',observe):
   from tplmachine.graph_capture import capture_for_export
   ep=capture_for_export(Model(),(x,))
  self.assertLess(len(calls),60)
  for a,b in zip(ep.module()(x),Model()(x)):torch.testing.assert_close(a,b,atol=0,rtol=0)
 def test_shared_escape_blocks_boundary_and_value_fanout_reuses_one(self):
  def escape(x,w):
   view=x.t();return view,view@w
  args=(torch.randn(8,4),torch.randn(8,6));ep=self.capture(escape,args)
  self.assertEqual(len(self.boundaries(ep)),0)
  def fanout(x,w):
   view=x.t();return view@w,view@(w+1)
  ep=self.capture(fanout,args);self.assertEqual(len(self.boundaries(ep)),1)
  torch.testing.assert_close(ep.module()(*args),fanout(*args),rtol=0,atol=0)
 def test_boolean_and_noncontiguous_external_inputs_stay_guarded(self):
  ep=self.capture(lambda x:x.expand(2,4)&True,(torch.ones(1,4,dtype=torch.bool),))
  self.assertEqual(len(self.boundaries(ep)),0)
  ep=self.capture(lambda x,w:x@w,(torch.randn(8,4).t(),torch.randn(8,6)))
  self.assertEqual(len(self.boundaries(ep)),0)
  ep=self.capture(lambda x,w:(x.t()*2)@w,(torch.randn(8,4),torch.randn(8,6)))
  self.assertEqual(len(self.boundaries(ep)),1)
  ep=self.capture(lambda x,w:x[:,::2]@w,(torch.randn(4,16),torch.randn(8,6)))
  self.assertEqual(len(self.boundaries(ep)),0)
