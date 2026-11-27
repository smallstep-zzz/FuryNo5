"""Producer logic only; fake artifacts do not establish NPU execution."""
import json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
try:import torch
except ImportError:torch=None

@unittest.skipIf(torch is None,'optional Torch')
class Producer(unittest.TestCase):
 def test_fifty_regions_warn_in_preflight_and_the_returned_compilation_report(self):
  from tplmachine.execution_plan import export_model
  class Chain(torch.nn.Module):
   def forward(self,x,y):
    for _ in range(50):x=x+y
    return x
  inputs=(torch.ones(1,8,dtype=torch.bfloat16),)*2
  with tempfile.TemporaryDirectory() as folder:
   preflight=export_model(Chain(),inputs,Path(folder)/'preflight.fxbx',preflight_only=True,region_fusion='off')
   self.assertEqual(preflight['fragmentation_review']['code'],'FRAGMENTATION_REVIEW_REQUIRED')
   with patch('tplmachine.execution_plan._compile_kernel',side_effect=self.compile), \
        patch('tplmachine.fxb_export.execution_fxb.export_execution_plan',return_value={}):
    report=export_model(Chain(),inputs,Path(folder)/'final.fxbx',compile_workers=1,region_fusion='off')
   self.assertEqual(report['fragmentation_review']['counts']['compiler_units'],50)
   saved=json.loads((Path(folder)/'final.fxbx.plan/result.json').read_text())
   self.assertEqual(saved['fragmentation_review'],report['fragmentation_review'])
 def test_frozen_embedding_gradient_options_preserve_padding_row_values(self):
  from tplmachine.execution_plan import export_model
  class Lookup(torch.nn.Module):
   def __init__(self):
    super().__init__();self.table=torch.nn.Embedding(32,8,padding_idx=3,scale_grad_by_freq=True,sparse=True)
    with torch.no_grad():self.table.weight[3].fill_(7)
   def forward(self,ids):return self.table(ids)
  model=Lookup().bfloat16().eval().requires_grad_(False);ids=torch.tensor([[3,1]],dtype=torch.int32)
  self.assertTrue(torch.equal(model(ids)[0,0],torch.full((8,),7,dtype=torch.bfloat16)))
  with tempfile.TemporaryDirectory() as d,patch('tplmachine.execution_plan._compile_kernel',side_effect=self.compile) as compile,patch('tplmachine.fxb_export.execution_fxb.export_execution_plan',return_value={}):
   export_model(model,(ids,),Path(d)/'m.fxb',compile_workers=1)
   self.assertEqual(compile.call_args.args[0][0],'embedding')
 def compile(self,request):
  kind,specs,root,*region=request
  return {'edf_path':'test-only.edf','edf_sha256':'a'*64,'abi':{'inputs':['arg']*len(specs),'outputs':['result']},'expected_num_fusion':8,
      'inputs':[{'user_index':i} for i in range(len(specs))],
      'compatibility':{'torch':'fixture','furiosa-torch':'fixture','furiosa-tcc':'fixture'},'compiler_identity':{'version':'fixture','revision':'fixture'},'compile_reused':False}
 def test_biased_multilayer_graph_fuses_relu_and_binds_external_weights(self):
  from tplmachine.execution_plan import export_model
  model=torch.nn.Sequential(torch.nn.Linear(8,12),torch.nn.ReLU(),torch.nn.Linear(12,8)).bfloat16().eval().requires_grad_(False)
  with tempfile.TemporaryDirectory() as d,patch('tplmachine.execution_plan._compile_kernel',side_effect=self.compile) as compile,patch('tplmachine.fxb_export.execution_fxb.export_execution_plan',return_value={}) as writer:
   result=export_model(model,(torch.ones(4,8,dtype=torch.bfloat16),),Path(d)/'m.fxb',compile_workers=1)
   self.assertEqual([c.args[0][0] for c in compile.call_args_list],['region'])
   plan=writer.call_args.args[0];self.assertEqual(len(plan['entries']['forward']['steps']),1)
   self.assertEqual([n['op'] for n in compile.call_args.args[0][3]['nodes']],['linear','relu','linear'])
   self.assertEqual(len([s for s in plan['tensors'].values() if s['kind']=='parameter']),4)
   self.assertEqual(result['contract_owner'],'TCLMachine')
   mapping=json.loads(Path(str(Path(d)/'m.fxb')+'.inspector.json').read_text())
   self.assertEqual(len(mapping['regions']),1)
   self.assertGreaterEqual(len(mapping['regions'][0]['original_nodes']),3)
   from tplmachine.inspector.mapping import plan_identity
   self.assertEqual(mapping['plan_identity'],plan_identity(plan))
 def test_partial_fusion_and_rejection_preserve_public_outputs(self):
  from tplmachine.edf_export import EDFExportError
  from tplmachine.execution_plan import export_model

  class Block(torch.nn.Module):
   def forward(self, x, y, z):
    return (x * y) + z, x - y

  x = torch.ones(1, 8, dtype=torch.bfloat16)

  for policy, reject in (('partial', False), ('pointwise', False), ('partial', True)):
   with self.subTest(policy=policy, reject=reject), tempfile.TemporaryDirectory() as temp:
    def compile_kernel(request):
     if reject and request[0] == 'region':
      raise EDFExportError('TCL_COMPILE_FAILED', 'fixture compiler rejection')
     return self.compile(request)

    path = Path(temp) / 'partial.fxb'
    with patch('tplmachine.execution_plan._compile_kernel', side_effect=compile_kernel), \
         patch('tplmachine.fxb_export.execution_fxb.export_execution_plan', return_value={}) as writer:
     report = export_model(Block().eval(), (x, x, x), path, compile_workers=1, region_fusion=policy)
    plan = writer.call_args.args[0]
    entry = plan['entries']['forward']
    self.assertEqual(len(entry['steps']), 3 if reject else 2)
    self.assertEqual(entry['outputs'], ['add', 'sub'])
    self.assertEqual('mul' in plan['tensors'], reject)
    self.assertEqual(report['fusion']['applied'], not reject)
    decisions = report['fusion']['partial']['compilation']
    self.assertEqual(next(iter(decisions.values()))['status'],
                     'rejected' if reject else 'compiled_not_runtime_validated')

 def test_partial_fusion_retries_a_smaller_region_after_rejection(self):
  from tplmachine.edf_export import EDFExportError
  from tplmachine.execution_plan import export_model

  class MLP(torch.nn.Module):
   def __init__(self):
    super().__init__()
    self.up_proj = torch.nn.Linear(8, 12)
    self.down_proj = torch.nn.Linear(12, 8, bias=False)

   def forward(self, x, gate):
    return self.down_proj(self.up_proj(x) * gate)

  class Block(torch.nn.Module):
   def __init__(self):
    super().__init__()
    self.mlp = MLP()

   def forward(self, x, gate):
    return x + self.mlp(x, gate)

  triple = ['linear', 'mul', 'linear']
  attempts = []

  def compile_kernel(request):
   if request[0] == 'region':
    ops = [node['op'] for node in request[3]['nodes']]
    attempts.append(ops)
    if ops != triple:
     raise EDFExportError('TCL_COMPILE_FAILED', 'fixture compiler rejection')
   return self.compile(request)

  inputs = (torch.ones(1, 4, 8, dtype=torch.bfloat16),
            torch.ones(1, 4, 12, dtype=torch.bfloat16))
  with tempfile.TemporaryDirectory() as temp, \
       patch('tplmachine.execution_plan._compile_kernel', side_effect=compile_kernel), \
       patch('tplmachine.fxb_export.execution_fxb.export_execution_plan', return_value={}) as writer:
   result = export_model(Block().bfloat16().eval().requires_grad_(False), inputs,
                         Path(temp) / 'partial.fxb', compile_workers=1, region_fusion='partial')
  self.assertEqual(attempts[0], triple + ['add'])
  self.assertIn(triple, attempts[1:])
  self.assertEqual(result['fusion']['partial']['applied_region_sizes'], {3: 1})
  self.assertEqual(len(writer.call_args.args[0]['entries']['forward']['steps']), 2)

 def test_compile_size_splits_a_fusion_before_submitting_it(self):
  from tplmachine.execution_plan import export_model

  class Block(torch.nn.Module):
   def __init__(self):
    super().__init__()
    self.up = torch.nn.Linear(8, 12)
    self.down = torch.nn.Linear(12, 8)

   def forward(self, x, gate):
    return self.down(self.up(x) * gate)

  model = Block().bfloat16().eval().requires_grad_(False)
  inputs = (torch.ones(1, 4, 8, dtype=torch.bfloat16), torch.ones(1, 4, 12, dtype=torch.bfloat16))
  for strict in (False, True):
   with self.subTest(strict=strict), tempfile.TemporaryDirectory() as temp, \
        patch('tplmachine.split_retry.BF16_COMPILE_PRODUCTS', 500), \
        patch('tplmachine.execution_plan._compile_kernel', side_effect=self.compile) as compile, \
        patch('tplmachine.fxb_export.execution_fxb.export_execution_plan', return_value={}):
    result = export_model(model, inputs, Path(temp) / 'model.fxbx', compile_workers=1,
                          region_fusion='partial', strict=strict)
    regions = [call.args[0][3]['nodes'] for call in compile.call_args_list if call.args[0][0]=='region']
    self.assertEqual(len(regions[0]), 3 if strict else 2)
    self.assertEqual(result['fusion']['partial'].get('oversized_regions_split', 0), 0 if strict else 1)

 def test_state_outputs_remain_device_state_not_default_user_results(self):
  from tplmachine.execution_plan import export_model
  class Cell(torch.nn.Module):
   def forward(self,x,state):
    y=x+state
    return y,y
  x=torch.ones(4,8,dtype=torch.bfloat16)
  with tempfile.TemporaryDirectory() as d,patch('tplmachine.execution_plan._compile_kernel',side_effect=self.compile),patch('tplmachine.fxb_export.execution_fxb.export_execution_plan',return_value={}) as writer:
   export_model(Cell(),(x,torch.zeros_like(x)),Path(d)/'m.fxb',state_inputs={1:'state_slot'},state_updates={'state_slot':1},compile_workers=1)
   plan=writer.call_args.args[0];entry=plan['entries']['forward']
   self.assertEqual(len(entry['inputs']),1);self.assertEqual(len(entry['outputs']),1)
   self.assertEqual(entry['state_updates']['state_slot'],entry['outputs'][0]);self.assertEqual(plan['tensors']['state_slot']['initial'],'zeros')
 def test_unsupported_semantics_are_grouped_before_any_compile(self):
  from tplmachine.execution_plan import export_model
  class Divide(torch.nn.Module):
   def forward(self,x,y):return x/y,y/x
  with tempfile.TemporaryDirectory() as d,patch('tplmachine.execution_plan._compile_kernel') as compile:
   inputs=(torch.ones(4,8,dtype=torch.bfloat16),torch.full((4,8),2,dtype=torch.bfloat16))
   with self.assertRaisesRegex(ValueError,'unresolved nodes'):export_model(Divide(),inputs,Path(d)/'m.fxb',compile_workers=1)
   compile.assert_not_called();r=json.loads((Path(d)/'m.fxb.plan/preflight.json').read_text());self.assertEqual(r['counts']['aten.div.Tensor'],2)
   self.assertEqual(r['distinct_failure_groups'],1);self.assertEqual(r['failure_groups'][0]['occurrences'],2)
 def test_invalid_output_annotation_never_compiles(self):
  from tplmachine.execution_plan import export_model
  class Add(torch.nn.Module):
   def forward(self,x):return x+x
  with tempfile.TemporaryDirectory() as d,patch('tplmachine.execution_plan._compile_kernel') as compile:
   with self.assertRaisesRegex(ValueError,'unique valid'):export_model(Add(),(torch.ones(4,8,dtype=torch.bfloat16),),Path(d)/'m.fxb',user_output_indices=[0,0],compile_workers=1)
   compile.assert_not_called()
 def test_contiguous_output_opt_in_preserves_values_and_original_export(self):
  from tclmachine import export_model
  from tplmachine.edf_export import EDFExportError
  from tplmachine.graph_capture import canonicalize_channels_last_outputs

  class ChannelsLast(torch.nn.Module):
   def forward(self, x):
    return x.permute(0, 3, 1, 2)

  bits = torch.arange(72, dtype=torch.int16).reshape(1, 4, 6, 3)
  bits.flatten()[:3] = torch.tensor([-32768, 1, 0x7FC1], dtype=torch.int16)
  inputs = (bits.view(torch.bfloat16),)
  model = ChannelsLast()
  exported = torch.export.export(model, inputs, strict=False)
  expected = model(*inputs)
  canonical, copies = canonicalize_channels_last_outputs(exported)
  result = canonical.module()(*inputs)
  self.assertEqual(result.shape, expected.shape)
  self.assertEqual(result.dtype, expected.dtype)
  self.assertTrue(result.is_contiguous())
  self.assertTrue(torch.equal(result.view(torch.int16), expected.view(torch.int16)))
  self.assertEqual(exported.module()(*inputs).stride(), expected.stride())
  self.assertEqual(copies[0]['source_stride'], [72, 1, 18, 3])

  with tempfile.TemporaryDirectory() as directory, patch('tplmachine.execution_plan._compile_groups') as compile:
   options = {'source_metadata': {'architecture': 'ChannelsLast'}, 'preflight_only': True}
   with patch('fxbex.execution_fxb.ExecutionFXB.supports_output_boundaries', False, create=True):
    with self.assertRaises(EDFExportError) as rejected:
     export_model(exported, inputs, Path(directory)/'preserve.fxb', **options)
   self.assertEqual(rejected.exception.code, 'LAYOUT_UNSUPPORTED')
   report = export_model(exported, inputs, Path(directory)/'contiguous.fxb',
                         output_layout='contiguous', **options)
   self.assertEqual(report['status'], 'admitted_not_compiled')
   self.assertEqual(report['output_layout']['copies'], copies)
   self.assertEqual(report['regions'], 1)
   self.assertEqual(exported.module()(*inputs).stride(), expected.stride())
   compile.assert_not_called()

 def test_contiguous_output_copy_is_admitted_after_internal_packing(self):
  from tplmachine.graph_capture import canonicalize_channels_last_outputs
  from tplmachine.graph_layout import collect_layout

  class ChannelsLastRelu(torch.nn.Module):
   def forward(self, x):
    return x.permute(0, 3, 1, 2).relu()

  inputs = (torch.randn(1, 4, 6, 3),)
  exported = torch.export.export(ChannelsLastRelu(), inputs, strict=False)
  canonical, [copy] = canonicalize_channels_last_outputs(exported)
  output = next(node for node in canonical.graph.nodes if node.name == copy['output'])
  self.assertTrue(output.args[0].meta['val'].is_contiguous())
  self.assertEqual(collect_layout(output)['operations'], [{'op': 'contiguous'}])
  self.assertTrue(canonical.module()(*inputs).is_contiguous())
  torch.testing.assert_close(canonical.module()(*inputs), exported.module()(*inputs))

 def test_contiguous_output_opt_in_accepts_proved_transpose_but_rejects_state_updates(self):
  from tclmachine import export_model
  from tplmachine.edf_export import EDFExportError

  class Transpose(torch.nn.Module):
   def forward(self, x):
    return x.transpose(2, 3)

  inputs = (torch.empty(1, 3, 4, 6),)
  with tempfile.TemporaryDirectory() as directory, patch('tplmachine.execution_plan._compile_groups') as compile:
   options = {'output_layout': 'contiguous', 'preflight_only': True}
   with patch('fxbex.execution_fxb.ExecutionFXB.supports_output_boundaries', False, create=True):
    with self.assertRaises(EDFExportError) as rejected:
     export_model(Transpose(), inputs, Path(directory)/'preserve.fxb', preflight_only=True)
   self.assertEqual(rejected.exception.code, 'LAYOUT_UNSUPPORTED')
   result = export_model(Transpose(), inputs, Path(directory)/'transpose.fxb', **options)
   self.assertEqual(result['output_layout']['copies'][0]['output_stride'], [72,24,4,1])
   with self.assertRaisesRegex(ValueError, 'stateless export'):
    export_model(Transpose(), inputs, Path(directory)/'state.fxb', state_inputs={0: 'state'},
                 state_updates={'state': 0}, **options)
   compile.assert_not_called()
 def test_batched_linear_reuses_existing_public_kernel_rules(self):
  from tplmachine.execution_plan import export_model
  model=torch.nn.Sequential(torch.nn.Linear(8,12),torch.nn.ReLU()).bfloat16().eval().requires_grad_(False)
  with tempfile.TemporaryDirectory() as d,patch('tplmachine.execution_plan._compile_kernel',side_effect=self.compile) as compile,patch('tplmachine.fxb_export.execution_fxb.export_execution_plan',return_value={}):
   report=export_model(model,(torch.ones(2,4,8,dtype=torch.bfloat16),),Path(d)/'m.fxb',compile_workers=1)
   self.assertEqual(compile.call_args.args[0][0],'batch_linear_relu');self.assertEqual(report['regions'],1)
 def test_lookup_bounds_and_typed_semantics_do_not_depend_on_class_name(self):
  from tplmachine.execution_plan import export_model
  class Lookup(torch.nn.Module):
   def __init__(self):super().__init__();self.table=torch.nn.Embedding(32,8)
   def forward(self,ids):return self.table(ids)
  class DifferentName(Lookup):pass
  model=Lookup().bfloat16().eval().requires_grad_(False)
  with tempfile.TemporaryDirectory() as d,patch('tplmachine.execution_plan._compile_kernel',side_effect=self.compile) as compile,patch('tplmachine.fxb_export.execution_fxb.export_execution_plan',return_value={}) as writer:
   export_model(model,(torch.ones(2,8,dtype=torch.int32),),Path(d)/'m.fxb',compile_workers=1)
   plan=writer.call_args.args[0];index=plan['entries']['forward']['inputs'][0]
   self.assertEqual(plan['tensors'][index]['value_range'],{'min':0,'max_exclusive':32})
   self.assertEqual(compile.call_args.args[0][0],'embedding')
   other=DifferentName().bfloat16().eval().requires_grad_(False)
   export_model(other,(torch.ones(2,8,dtype=torch.int32),),Path(d)/'other.fxb',compile_workers=1)
   second=writer.call_args.args[0]
   self.assertEqual(plan['kernels'],second['kernels'])
   self.assertNotEqual(plan['source_metadata']['architecture'],second['source_metadata']['architecture'])
 def test_identity_index_view_keeps_external_bounds_for_every_lookup(self):
  from tplmachine.execution_plan import export_model
  class SharedLookup(torch.nn.Module):
   def __init__(self):
    super().__init__()
    self.a=torch.nn.Embedding(32,8)
    self.b=torch.nn.Embedding(17,8)
   def forward(self,ids):
    return self.a(ids.view(-1,77)),self.b(ids.reshape(1,77))
  model=SharedLookup().bfloat16().eval().requires_grad_(False)
  ids=torch.ones(1,77,dtype=torch.int32)
  with tempfile.TemporaryDirectory() as d,patch('tplmachine.execution_plan._compile_kernel',side_effect=self.compile) as compile,patch('tplmachine.fxb_export.execution_fxb.export_execution_plan',return_value={}) as writer:
   export_model(model,(ids,),Path(d)/'m.fxb',compile_workers=1)
   plan=writer.call_args.args[0];entry=plan['entries']['forward'];index=entry['inputs'][0]
   self.assertEqual(plan['tensors'][index]['value_range'],{'min':0,'max_exclusive':17})
   self.assertEqual([s['inputs'][1] for s in entry['steps']],[index,index])
   self.assertEqual([c.args[0][0] for c in compile.call_args_list],['embedding','embedding'])

 def test_lookup_reuses_external_int32_abi_through_exclusive_widening(self):
  from tplmachine.execution_plan import export_model

  class Lookup(torch.nn.Module):
   def __init__(self):
    super().__init__()
    self.weight=torch.nn.Parameter(torch.randn(16,8),requires_grad=False)
   def forward(self,ids):
    return torch.ops.aten.embedding.default(self.weight,ids.to(torch.int64))

  ids=torch.tensor([0,8,15],dtype=torch.int32)
  with tempfile.TemporaryDirectory() as d,patch('tplmachine.execution_plan._compile_kernel',side_effect=self.compile) as compile,patch('tplmachine.fxb_export.execution_fxb.export_execution_plan',return_value={}) as writer:
   export_model(Lookup(),(ids,),Path(d)/'m.fxb',compile_workers=1)
   plan=writer.call_args.args[0];entry=plan['entries']['forward'];index=entry['inputs'][0]
   self.assertEqual(plan['tensors'][index]['dtype'],'int32')
   self.assertEqual(plan['tensors'][index]['value_range'],{'min':0,'max_exclusive':16})
   self.assertEqual(entry['steps'][0]['inputs'][1],index)
   self.assertEqual(compile.call_args_list[0].args[0][0],'embedding')
 def test_residual_state_fuses_and_preserves_shared_user_state_output(self):
  from tplmachine.execution_plan import export_model
  class Cell(torch.nn.Module):
   def forward(self,x,state):
    y=torch.relu(x+state)+x
    return y,y
  x=torch.ones(4,8,dtype=torch.bfloat16)
  with tempfile.TemporaryDirectory() as d,patch('tplmachine.execution_plan._compile_kernel',side_effect=self.compile) as compile,patch('tplmachine.fxb_export.execution_fxb.export_execution_plan',return_value={}) as writer:
   report=export_model(Cell(),(x,torch.zeros_like(x)),Path(d)/'m.fxb',state_inputs={1:'slot'},state_updates={'slot':1},compile_workers=1)
   plan=writer.call_args.args[0];entry=plan['entries']['forward']
   self.assertEqual(compile.call_args.args[0][0],'region');self.assertEqual(len(entry['steps']),1)
   self.assertIn('slot',entry['steps'][0]['inputs']);self.assertEqual(entry['state_updates']['slot'],entry['outputs'][0])
   self.assertTrue(report['fusion']['applied'])
 def test_identity_view_inside_fusion_does_not_create_an_external_input(self):
  from tplmachine.execution_plan import export_model
  class Block(torch.nn.Module):
   def forward(self,x):
    y=x+x
    return torch.relu(y.view(-1,8)).reshape(4,8)
  x=torch.ones(4,8,dtype=torch.bfloat16)
  with tempfile.TemporaryDirectory() as d,patch('tplmachine.execution_plan._compile_kernel',side_effect=self.compile),patch('tplmachine.fxb_export.execution_fxb.export_execution_plan',return_value={}) as writer:
   report=export_model(Block(),(x,),Path(d)/'m.fxb',compile_workers=1)
   entry=writer.call_args.args[0]['entries']['forward']
   self.assertTrue(report['fusion']['applied'])
   self.assertEqual(entry['steps'][0]['inputs'],entry['inputs'])
   self.assertEqual(entry['steps'][0]['outputs'],entry['outputs'])
 def test_region_identity_ignores_model_class_and_parameter_names(self):
  from tplmachine.execution_plan import export_model
  class First(torch.nn.Module):
   def __init__(self):super().__init__();self.projection=torch.nn.Linear(8,8)
   def forward(self,x):return self.projection(x)+x
  class Second(torch.nn.Module):
   def __init__(self):super().__init__();self.different=torch.nn.Linear(8,8)
   def forward(self,x):return self.different(x)+x
  with tempfile.TemporaryDirectory() as d,patch('tplmachine.execution_plan._compile_kernel',side_effect=self.compile) as compile,patch('tplmachine.fxb_export.execution_fxb.export_execution_plan',return_value={}) as writer:
   for i,cls in enumerate((First,Second)):
    export_model(cls().bfloat16().eval().requires_grad_(False),(torch.ones(4,8,dtype=torch.bfloat16),),Path(d)/f'{i}.fxb',compile_workers=1)
   self.assertEqual(compile.call_args_list[0].args[0],compile.call_args_list[1].args[0])
 def test_large_region_and_rejected_compile_keep_original_npu_partitions(self):
  from tplmachine.execution_plan import export_model
  from tplmachine.edf_export import EDFExportError
  class Large(torch.nn.Module):
   def forward(self,x):
    y=x
    for _ in range(9):y=y+x
    return y
  with tempfile.TemporaryDirectory() as d,patch('tplmachine.execution_plan._compile_kernel',side_effect=self.compile) as compile,patch('tplmachine.fxb_export.execution_fxb.export_execution_plan',return_value={}) as writer:
   report=export_model(Large(),(torch.ones(4,8,dtype=torch.bfloat16),),Path(d)/'large.fxb',compile_workers=1)
   self.assertFalse(report['fusion']['applied']);self.assertEqual(report['regions'],9)
   self.assertEqual({c.args[0][0] for c in compile.call_args_list},{'add'})
  class Small(torch.nn.Module):
   def forward(self,x):return torch.relu(x+x)+x
  for code in ('TCL_COMPILE_FAILED','TCL_COMPILE_TIMEOUT'):
   def rejected(request):
    if request[0]=='region':raise EDFExportError(code,'fixture rejection')
    return self.compile(request)
   with tempfile.TemporaryDirectory() as d,patch('tplmachine.execution_plan._compile_kernel',side_effect=rejected),patch('tplmachine.fxb_export.execution_fxb.export_execution_plan',return_value={}) as writer:
    report=export_model(Small(),(torch.ones(4,8,dtype=torch.bfloat16),),Path(d)/'small.fxb',compile_workers=1)
    self.assertFalse(report['fusion']['applied']);self.assertEqual(report['regions'],3)
    self.assertEqual(report['fusion']['rejection']['code'],code)
    work=Path(d)/'small.fxb.plan'
    self.assertEqual(json.loads((work/'fusion-compile-status.json').read_text())['status'],'failed')
    self.assertEqual(json.loads((work/'compile-status.json').read_text())['status'],'compiled')
    self.assertTrue((work/'fusion-compile-requests.json').is_file())
 def test_closed_layout_chain_is_one_typed_region(self):
  from tplmachine.execution_plan import export_model
  class Layout(torch.nn.Module):
   def forward(self,x):return x[None].expand(2,4,8)[:,1:3].contiguous()
  for dtype in (torch.bfloat16,torch.float32,torch.int32):
   with self.subTest(dtype=dtype),tempfile.TemporaryDirectory() as d,patch('tplmachine.execution_plan._compile_kernel',side_effect=self.compile) as compile,patch('tplmachine.fxb_export.execution_fxb.export_execution_plan',return_value={}) as writer:
    result=export_model(Layout(),(torch.ones(4,8,dtype=dtype),),Path(d)/'m.fxb',compile_workers=1)
    self.assertEqual(result['regions'],1);self.assertEqual(compile.call_args.args[0][0],'layout')
    plan=writer.call_args.args[0];out=plan['entries']['forward']['outputs'][0]
    self.assertEqual(plan['tensors'][out]['shape'],[2,2,8]);self.assertEqual(plan['tensors'][out]['stride'],[16,8,1])
