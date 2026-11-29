"""CPU-only capture regressions; none of these establish NPU/model acceptance."""
import unittest
try:
 import torch
except ImportError:torch=None
from tplmachine.graph_capture import capture_for_export,normalize_exported


@unittest.skipIf(torch is None,'optional Torch')
class GraphCapture(unittest.TestCase):
 def test_eval_dropout_is_removed_without_losing_output_binding(self):
  class Model(torch.nn.Module):
   def forward(self,x):return torch.nn.functional.dropout(x,p=.7,training=False)
  x=torch.randn(2,4);ep=capture_for_export(Model(),(x,))
  self.assertFalse(any(n.target==torch.ops.aten.dropout.default for n in ep.graph.nodes))
  self.assertTrue(torch.equal(ep.module()(x),x))
  from tplmachine.edf_export import bind_exported
  self.assertEqual(bind_exported(ep,(x,)).contract['outputs'][0]['name'],ep.graph_signature.output_specs[0].arg.name)
 def test_training_dropout_is_preserved(self):
  class Model(torch.nn.Module):
   def forward(self,x):return torch.nn.functional.dropout(x,p=.7,training=True)
  ep=capture_for_export(Model(),(torch.randn(2,4),))
  self.assertTrue(any(n.target==torch.ops.aten.dropout.default for n in ep.graph.nodes))
 def test_native_eval_dropout_rewrites_only_when_mask_is_unobserved(self):
  class Model(torch.nn.Module):
   def __init__(self, return_mask):
    super().__init__()
    self.return_mask = return_mask
   def forward(self, x):
    value, mask = torch.ops.aten.native_dropout.default(x, .75, False)
    return (value, mask) if self.return_mask else value

  x = torch.randn(2, 4)
  values = capture_for_export(Model(False), (x,))
  actual = values.module()(x)
  self.assertTrue(torch.equal(actual, x))
  self.assertNotEqual(actual.data_ptr(), x.data_ptr())
  self.assertFalse(any(n.target == torch.ops.aten.native_dropout.default for n in values.graph.nodes))
  both = capture_for_export(Model(True), (x,))
  self.assertTrue(any(n.target == torch.ops.aten.native_dropout.default for n in both.graph.nodes))
 def fixture(self):
  class Model(torch.nn.Module):
   def __init__(self):
    super().__init__();self.linear=torch.nn.Linear(8,4).eval().requires_grad_(False)
   @torch.no_grad()
   def rotary_like(self,x):return x.sin()
   def forward(self,x):return self.linear(x)+self.rotary_like(x)[:,:4]
  torch.manual_seed(71);model=Model().eval();args=(torch.randn(2,8),)
  return model,args

 def test_existing_grad_wrapper_is_inlined_bitexact_and_linear_is_retained(self):
  model,args=self.fixture();ep=torch.export.export(model,args,strict=False)
  self.assertTrue(any(n.op=='get_attr' for n in ep.graph.nodes))
  normalized=normalize_exported(ep)
  self.assertFalse(any(n.op=='get_attr' for n in normalized.graph.nodes))
  self.assertTrue(any(n.target==torch.ops.aten.linear.default for n in normalized.graph.nodes))
  self.assertEqual([s.kind for s in ep.graph_signature.input_specs],[s.kind for s in normalized.graph_signature.input_specs])
  self.assertEqual([s.target for s in ep.graph_signature.input_specs],[s.target for s in normalized.graph_signature.input_specs])
  self.assertEqual(list(ep.state_dict),list(normalized.state_dict))
  for name in ep.state_dict:self.assertTrue(torch.equal(ep.state_dict[name],normalized.state_dict[name]))
  with torch.no_grad():self.assertTrue(torch.equal(normalized.module()(*args),model(*args)))

 def test_fresh_inference_capture_avoids_wrapper_without_mutating_model(self):
  model,args=self.fixture();training=model.training
  parameters=[p.clone() for p in model.parameters()]
  captured=capture_for_export(model,args)
  self.assertEqual(model.training,training)
  self.assertTrue(all(torch.equal(a,b) for a,b in zip(parameters,model.parameters())))
  self.assertFalse(any(n.op=='get_attr' for n in captured.graph.nodes))
  self.assertTrue(any(n.target==torch.ops.aten.linear.default for n in captured.graph.nodes))
  with torch.no_grad():self.assertTrue(torch.equal(captured.module()(*args),model(*args)))
  self.assertIs(capture_for_export(captured,args),captured)

 def test_unknown_tensor_attribute_is_not_silently_removed_with_wrapper(self):
  model,args=self.fixture();ep=torch.export.export(model,args,strict=False)
  ep.graph_module.register_buffer('unreviewed',torch.ones(1))
  output=next(n for n in ep.graph.nodes if n.op=='output')
  with ep.graph.inserting_before(output):ep.graph.get_attr('unreviewed')
  ep.graph_module.recompile()
  normalized=normalize_exported(ep)
  self.assertIs(normalized,ep)
  self.assertTrue(any(n.op=='get_attr' and n.target=='unreviewed' for n in normalized.graph.nodes))
  from tplmachine.edf_export import bind_exported,EDFExportError
  with self.assertRaises(EDFExportError) as caught:bind_exported(normalized,args)
  self.assertEqual(caught.exception.code,'UNLIFTED_GRAPH')

 def test_requires_real_exported_program(self):
  with self.assertRaises(TypeError):normalize_exported(object())

 def test_local_copy_is_functionalized_without_mutating_user_input(self):
  class LocalCopy(torch.nn.Module):
   def forward(self,x):
    result=x.clone();result[:,:2].copy_(x[:,:2]+1);return result
  x=torch.randn(2,4);saved=x.clone();model=LocalCopy()
  ep=torch.export.export(model,(x,),strict=False)
  self.assertTrue(any(getattr(getattr(n.target,'_schema',None),'is_mutable',False) for n in ep.graph.nodes))
  normalized=normalize_exported(ep)
  self.assertFalse(any(getattr(getattr(n.target,'_schema',None),'is_mutable',False) for n in normalized.graph.nodes))
  self.assertTrue(torch.equal(normalized.module()(x),model(x)))
  self.assertTrue(torch.equal(x,saved))
  from torch.export.graph_signature import OutputKind
  self.assertTrue(all(s.kind==OutputKind.USER_OUTPUT for s in normalized.graph_signature.output_specs))

 def test_module_buffer_mutation_remains_explicit_and_binder_rejects_it(self):
  class Stateful(torch.nn.Module):
   def __init__(self):super().__init__();self.register_buffer('state',torch.zeros(2,4))
   def forward(self,x):self.state.add_(x);return self.state.clone()
  model=Stateful();x=torch.ones(2,4)
  normalized=normalize_exported(torch.export.export(model,(x,),strict=False))
  from torch.export.graph_signature import OutputKind
  self.assertIn(OutputKind.BUFFER_MUTATION,[s.kind for s in normalized.graph_signature.output_specs])
  self.assertIn('state',normalized.state_dict)
  self.assertTrue(torch.equal(normalized.module()(x),torch.ones(2,4)))
  from tplmachine.edf_export import bind_exported,EDFExportError
  with self.assertRaises(EDFExportError) as caught:bind_exported(normalized,(x,))
  self.assertEqual(caught.exception.code,'MUTATION_UNSUPPORTED')

 def test_only_static_true_metadata_guards_removed_from_new_program(self):
  from unittest.mock import patch
  from tplmachine.io import InputError
  class LocalCopy(torch.nn.Module):
   def forward(self,x):
    result=x.clone();result.copy_(x+1);return result
  x=torch.randn(2,4)
  for valid in (True,False):
   original=torch.export.export(LocalCopy(),(x,),strict=False)
   before=str(original.graph);rewritten=original.run_decompositions({})
   value=next(n for n in rewritten.graph.nodes if n.op=='placeholder')
   output=next(n for n in rewritten.graph.nodes if n.op=='output')
   with rewritten.graph.inserting_before(output):
    rewritten.graph.call_function(torch.ops.aten._assert_tensor_metadata.default,(value,),
        {'size':list(x.shape),'stride':list(x.stride()),'dtype':x.dtype if valid else torch.float64})
   rewritten.graph_module.recompile()
   with patch.object(original,'run_decompositions',return_value=rewritten) as functionalize:
    if valid:
     actual=normalize_exported(original)
     self.assertFalse(any(n.target==torch.ops.aten._assert_tensor_metadata.default for n in actual.graph.nodes))
     self.assertTrue(torch.equal(actual.module()(x),x+1))
    else:
     with self.assertRaisesRegex(InputError,'static metadata assertion failed'):normalize_exported(original)
    functionalize.assert_called_once_with({})
   self.assertEqual(str(original.graph),before)


@unittest.skipIf(torch is None,'optional PyTorch')
class StaticCastGuards(unittest.TestCase):
    def test_static_metadata_checks_do_not_become_model_kernels(self):
        from tplmachine.graph_capture import capture_for_export
        class M(torch.nn.Module):
            def forward(self,x):return x.float()
        ep=capture_for_export(M(),(torch.ones(8,dtype=torch.bfloat16),))
        self.assertFalse(any(str(n.target)=='aten._assert_tensor_metadata.default' for n in ep.graph.nodes))
        torch.testing.assert_close(ep.module()(torch.ones(8,dtype=torch.bfloat16)),torch.ones(8))

@unittest.skipIf(torch is None,'optional PyTorch')
class IntegerIdentityTests(unittest.TestCase):
 def test_integer_identity_does_not_change_output_signature(self):
  class Model(torch.nn.Module):
   def forward(self,x):return (x+0).reshape(2,4)
  ep=capture_for_export(Model(),(torch.arange(8),))
  self.assertFalse(any(str(n.target).startswith('aten.add.') for n in ep.graph.nodes))
  torch.testing.assert_close(ep.module()(torch.arange(8)),torch.arange(8).reshape(2,4))
 def test_float_signed_zero_and_direct_output_remain(self):
  class Model(torch.nn.Module):
   def forward(self,x):return x+0
  for dtype in (torch.int64,torch.float32):
   ep=capture_for_export(Model(),(torch.ones(8,dtype=dtype),))
   self.assertTrue(any(str(n.target).startswith('aten.add.') for n in ep.graph.nodes))

@unittest.skipIf(torch is None,'optional PyTorch')
class LayerNormDecompositionTests(unittest.TestCase):
 def test_preserving_layer_norm_keeps_native_results_exact(self):
  model=torch.nn.LayerNorm(32).eval().requires_grad_(False)
  x=torch.randn(2,4,32,generator=torch.Generator().manual_seed(71))
  ep=capture_for_export(model,(x,),preserve_layer_norm=True)
  self.assertTrue(any(node.target==torch.ops.aten.layer_norm.default for node in ep.graph.nodes))
  torch.testing.assert_close(ep.module()(x),model(x),atol=0,rtol=0)

 def test_public_decomposition_reuses_primitives_and_matches_cpu(self):
  class Norm(torch.nn.Module):
   def forward(self,x,w,b):return torch.nn.functional.layer_norm(x,(32,),w,b,1e-5)
  torch.manual_seed(71)
  for dtype in (torch.float32,torch.bfloat16):
   args=(torch.randn(2,4,32,dtype=dtype),torch.ones(32,dtype=dtype),torch.zeros(32,dtype=dtype))
   model=Norm();ep=capture_for_export(model,args)
   self.assertFalse(any(str(n.target)=='aten.layer_norm.default' for n in ep.graph.nodes))
   torch.testing.assert_close(ep.module()(*args),model(*args),atol=.002 if dtype==torch.bfloat16 else 2e-6,rtol=.01 if dtype==torch.bfloat16 else 3e-5)


@unittest.skipIf(torch is None,'optional PyTorch')
class LiftedConstantPruningTests(unittest.TestCase):
 def test_only_unused_lifted_constants_are_removed(self):
  from torch.export.graph_signature import InputKind
  from tplmachine.edf_export import EDFExportError,bind_exported

  class Lookup(torch.nn.Module):
   def __init__(self,use_constant):
    super().__init__()
    self.use_constant=use_constant
    self.lifted=torch.arange(4.)
    self.register_buffer('bias',torch.ones(4))
   def forward(self,x):
    value=self.lifted+1
    torch.ops.aten._assert_tensor_metadata.default(value,dtype=torch.float32)
    return x+self.bias+value if self.use_constant else x+self.bias

  x=torch.ones(4)
  for live in (False,True):
   model=Lookup(live)
   raw=torch.export.export(model,(x,),strict=False)
   self.assertIn('lifted',raw.constants)
   pruned=normalize_exported(raw)
   if live:
    self.assertIs(pruned,raw)
    with self.assertRaises(EDFExportError) as error:bind_exported(pruned,(x,))
    self.assertEqual(error.exception.code,'BINDING_UNSUPPORTED')
   else:
    self.assertEqual([s.kind for s in pruned.graph_signature.input_specs],
                     [InputKind.BUFFER,InputKind.USER_INPUT])
    self.assertNotIn('lifted',pruned.constants)
    self.assertIn('lifted',raw.constants)
    torch.testing.assert_close(pruned.module()(x),model(x),atol=0,rtol=0)
    bind_exported(pruned,(x,))
