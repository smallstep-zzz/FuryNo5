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
 def test_channel_slice_into_convolution_gets_canonical_storage(self):
  # torch calls the second half of a channel split contiguous; the conv rule needs offset 0.
  weight=torch.randn(4,4,3,3).to(torch.bfloat16)
  fn=lambda x:torch.nn.functional.conv2d(x.split(4,1)[1],weight,padding=1)
  args=(torch.randn(1,8,6,6).to(torch.bfloat16),)
  ep=self.capture(fn,args)
  conv=next(n for n in ep.graph.nodes if str(n.target)=='aten.conv2d.default')
  value=conv.args[0].meta['val']
  self.assertEqual((value.storage_offset(),tuple(value.stride())),(0,(144,36,6,1)))
  self.assertIn('tclmachine_layout_boundary',conv.args[0].meta)
  torch.testing.assert_close(ep.module()(*args),fn(*args),rtol=0,atol=0)
 def test_inherited_pointwise_layout_is_recomputed(self):
  fn=lambda x,b:((x.transpose(1,2)+b)+b).contiguous()
  args=(torch.randn(2,8,4),torch.randn(8))
  ep=self.capture(fn,args)
  self.assertEqual(len(self.boundaries(ep)),1)
  for node in ep.graph.nodes:
   if str(node.target)=='aten.add.Tensor':self.assertTrue(node.meta['val'].is_contiguous())
  torch.testing.assert_close(ep.module()(*args),fn(*args),rtol=0,atol=0)
 def test_packed_attention_can_materialize_a_previously_dense_view(self):
  def fn(x):
   q=x.transpose(1,2)
   y=torch.nn.functional.scaled_dot_product_attention(q,q,q)
   return y.transpose(1,2).view(x.shape[0],x.shape[1],-1).clone()
  x=torch.randn(2,17,6,8)
  ep=self.capture(fn,(x,))
  torch.testing.assert_close(ep.module()(x),fn(x),atol=1e-6,rtol=1e-6)
  self.assertTrue(self.boundaries(ep))
  self.assertTrue(any(node.target == torch.ops.aten.reshape.default for node in ep.graph.nodes))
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
 def test_closed_qkv_layout_fanout_shares_one_upstream_boundary(self):
  def operation(x):
   y=x.transpose(1,2)
   return tuple(torch.ops.aten.slice.Tensor(y,2,i*2048,(i+1)*2048).view(1,16,16,128)
                .transpose(1,2).float().contiguous() for i in range(3))
  x=torch.arange(6144*16).reshape(1,6144,16).to(torch.bfloat16)
  ep=self.capture(operation,(x,));boundaries=self.boundaries(ep)
  shared=[n for n in boundaries if len(n.users)==3]
  self.assertEqual(len(shared),1)
  self.assertTrue(all(user.args[0] is shared[0] for user in shared[0].users))
  self.assertEqual(len(boundaries),7)  # One shared transpose, then slice and transpose packing per head group.
  for actual,expected in zip(ep.module()(x),operation(x)):torch.testing.assert_close(actual,expected,rtol=0,atol=0)
 def test_rotary_fanout_closes_layout_and_value_consumers(self):
  def operation(x,c,s):
   y=x.transpose(1,2);a=torch.ops.aten.slice.Tensor(y,3,0,32);b=torch.ops.aten.slice.Tensor(y,3,32,64)
   return (y*c+torch.cat((-b,a),-1)*s).contiguous()
  args=(torch.randn(1,16,8,64,dtype=torch.bfloat16),torch.randn(1,1,16,64,dtype=torch.bfloat16),torch.randn(1,1,16,64,dtype=torch.bfloat16))
  ep=self.capture(operation,args);self.assertEqual(len(self.boundaries(ep)),3)
  torch.testing.assert_close(ep.module()(*args),operation(*args),rtol=0,atol=0)
 def test_decomposition_exposed_split_is_normalized_before_frontier_packing(self):
  def operation(x):
   y=torch.nn.functional.layer_norm(x,(24,))
   a,b,c=y.transpose(1,2).chunk(3,dim=1)
   return ((a*b+c).transpose(1,2)*1.5).clone(memory_format=torch.contiguous_format)
  x=torch.randn(1,16,24);ep=self.capture(operation,(x,))
  self.assertFalse(any('split' in str(n.target) or str(n.target)=='<built-in function getitem>' for n in ep.graph.nodes))
  self.assertEqual(sum(len(n.users)==3 for n in self.boundaries(ep)),1)
  self.assertLessEqual(len(self.boundaries(ep)),2)
  torch.testing.assert_close(ep.module()(x),operation(x),rtol=2e-5,atol=2e-5)
 def test_existing_shared_boundary_is_reused_for_a_new_value_consumer(self):
  def operation(x,w):
   y=x.t();return y@w,y@(w+1)
  args=(torch.randn(8,4),torch.randn(8,6));ep=self.capture(operation,args)
  packed=self.boundaries(ep)[0];source=packed.args[0];user=list(packed.users)[-1]
  user.replace_input_with(packed,source)
  from tplmachine.graph_capture import materialize_value_inputs
  materialize_value_inputs(ep)
  self.assertEqual(self.boundaries(ep),[packed]);self.assertEqual(len(packed.users),2)
  torch.testing.assert_close(ep.module()(*args),operation(*args),rtol=0,atol=0)
 def test_identity_cast_does_not_hide_an_escaping_view_alias(self):
  def operation(x,reference):
   y=x.t();return y[:2].type_as(reference),(y[2:]+1).contiguous()
  x=torch.randn(8,4);reference=torch.empty(1,dtype=x.dtype)
  ep=self.capture(operation,(x,reference));self.assertEqual(len(self.boundaries(ep)),0)
  source=next(n for n in ep.graph.nodes if str(n.target)=='aten.t.default')
  self.assertEqual(source.meta['tclmachine_layout_skip_reason'],'aliasing_consumer')
  alias,_=ep.module()(x,reference);alias.zero_()
  self.assertTrue(torch.equal(x[:,:2],torch.zeros_like(x[:,:2])))
 def test_value_frontier_cannot_change_a_later_escaping_layout(self):
  def operation(x):
   a,b,c=x.transpose(1,2).split(8,dim=1)
   return (a*b+c).transpose(1,2).contiguous()
  x=torch.randn(1,16,24);expected=operation(x);ep=self.capture(operation,(x,))
  self.assertEqual(len(self.boundaries(ep)),0)
  source=next(n for n in ep.graph.nodes if str(n.target)=='aten.transpose.int')
  self.assertEqual(source.meta['tclmachine_layout_skip_reason'],'escaping_output_layout')
  actual=ep.module()(x)
  self.assertEqual(actual.stride(),expected.stride())
  torch.testing.assert_close(actual,expected,atol=0,rtol=0)
 def test_deep_escape_unknown_stride_and_bad_metadata_prevent_fanout_packing(self):
  def escape(x):
   y=x.t();return y[:2],(y[2:]+1).contiguous()
  def stride(x):
   y=x.t();return y.as_strided((2,8),(1,4)),(y+1).contiguous()
  for fn in (escape,stride):
   ep=self.capture(fn,(torch.randn(8,4),));self.assertEqual(len(self.boundaries(ep)),0)
   source=next(n for n in ep.graph.nodes if str(n.target)=='aten.t.default')
   self.assertIn(source.meta['tclmachine_layout_skip_reason'],('escaping_output','stride_sensitive_or_unknown_consumer'))
  class Bad(torch.nn.Module):
   def forward(self,x):
    y=x.t();return (y[:2]+1).contiguous(),(y[2:]+1).contiguous()
  ep=torch.export.export(Bad(),(torch.randn(8,4),),strict=False)
  source=next(n for n in ep.graph.nodes if str(n.target)=='aten.t.default')
  branch=next(n for n in source.users if str(n.target)=='aten.slice.Tensor')
  branch.meta['val']=torch.empty(branch.meta['val'].shape)
  from tplmachine.graph_capture import materialize_value_inputs
  materialize_value_inputs(ep);self.assertEqual(len(self.boundaries(ep)),0)
  self.assertEqual(source.meta['tclmachine_layout_skip_reason'],'layout_metadata')
 def test_boolean_and_noncontiguous_external_inputs_stay_guarded(self):
  ep=self.capture(lambda x:x.expand(2,4)&True,(torch.ones(1,4,dtype=torch.bool),))
  self.assertEqual(len(self.boundaries(ep)),0)
  ep=self.capture(lambda x,w:x@w,(torch.randn(8,4).t(),torch.randn(8,6)))
  self.assertEqual(len(self.boundaries(ep)),0)
  ep=self.capture(lambda x,w:(x.t()*2)@w,(torch.randn(8,4),torch.randn(8,6)))
  self.assertEqual(len(self.boundaries(ep)),1)
  operation=lambda x,w:x[:,::2]@w
  args=(torch.randn(4,16),torch.randn(8,6))
  ep=self.capture(operation,args)
  self.assertEqual(len(self.boundaries(ep)),1)
  torch.testing.assert_close(ep.module()(*args),operation(*args),rtol=0,atol=0)
