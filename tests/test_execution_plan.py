"""Producer logic only; fake artifacts do not establish NPU execution."""
import json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
try:import torch
except ImportError:torch=None

@unittest.skipIf(torch is None,'optional Torch')
class Producer(unittest.TestCase):
 def test_frozen_embedding_gradient_options_preserve_padding_row_values(self):
  from tplmachine.execution_plan import export_model
  class Lookup(torch.nn.Module):
   def __init__(self):
    super().__init__();self.table=torch.nn.Embedding(32,8,padding_idx=3,scale_grad_by_freq=True,sparse=True)
    with torch.no_grad():self.table.weight[3].fill_(7)
   def forward(self,ids):return self.table(ids)
  model=Lookup().bfloat16().eval().requires_grad_(False);ids=torch.tensor([[3,1]],dtype=torch.int32)
  self.assertTrue(torch.equal(model(ids)[0,0],torch.full((8,),7,dtype=torch.bfloat16)))
  with tempfile.TemporaryDirectory() as d,patch('tplmachine.execution_plan._compile_kernel',side_effect=self.compile) as compile,patch('fxbex.execution_fxb.export_execution_plan',return_value={}):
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
  with tempfile.TemporaryDirectory() as d,patch('tplmachine.execution_plan._compile_kernel',side_effect=self.compile) as compile,patch('fxbex.execution_fxb.export_execution_plan',return_value={}) as writer:
   result=export_model(model,(torch.ones(4,8,dtype=torch.bfloat16),),Path(d)/'m.fxb',compile_workers=1)
   self.assertEqual([c.args[0][0] for c in compile.call_args_list],['region'])
   plan=writer.call_args.args[0];self.assertEqual(len(plan['entries']['forward']['steps']),1)
   self.assertEqual([n['op'] for n in compile.call_args.args[0][3]['nodes']],['linear','relu','linear'])
   self.assertEqual(len([s for s in plan['tensors'].values() if s['kind']=='parameter']),4)
   self.assertEqual(result['contract_owner'],'TCLMachine')
 def test_state_outputs_remain_device_state_not_default_user_results(self):
  from tplmachine.execution_plan import export_model
  class Cell(torch.nn.Module):
   def forward(self,x,state):
    y=x+state
    return y,y
  x=torch.ones(4,8,dtype=torch.bfloat16)
  with tempfile.TemporaryDirectory() as d,patch('tplmachine.execution_plan._compile_kernel',side_effect=self.compile),patch('fxbex.execution_fxb.export_execution_plan',return_value={}) as writer:
   export_model(Cell(),(x,torch.zeros_like(x)),Path(d)/'m.fxb',state_inputs={1:'state_slot'},state_updates={'state_slot':1},compile_workers=1)
   plan=writer.call_args.args[0];entry=plan['entries']['forward']
   self.assertEqual(len(entry['inputs']),1);self.assertEqual(len(entry['outputs']),1)
   self.assertEqual(entry['state_updates']['state_slot'],entry['outputs'][0]);self.assertEqual(plan['tensors']['state_slot']['initial'],'zeros')
 def test_unsupported_semantics_are_grouped_before_any_compile(self):
  from tplmachine.execution_plan import export_model
  class Multiply(torch.nn.Module):
   def forward(self,x):return (x*x)*x
  with tempfile.TemporaryDirectory() as d,patch('tplmachine.execution_plan._compile_kernel') as compile:
   with self.assertRaisesRegex(ValueError,'unresolved nodes'):export_model(Multiply(),(torch.ones(4,8,dtype=torch.bfloat16),),Path(d)/'m.fxb',compile_workers=1)
   compile.assert_not_called();r=json.loads((Path(d)/'m.fxb.plan/preflight.json').read_text());self.assertEqual(r['counts']['aten.mul.Tensor'],2)
   self.assertEqual(r['distinct_failure_groups'],1);self.assertEqual(r['failure_groups'][0]['occurrences'],2)
 def test_invalid_output_annotation_never_compiles(self):
  from tplmachine.execution_plan import export_model
  class Add(torch.nn.Module):
   def forward(self,x):return x+x
  with tempfile.TemporaryDirectory() as d,patch('tplmachine.execution_plan._compile_kernel') as compile:
   with self.assertRaisesRegex(ValueError,'unique valid'):export_model(Add(),(torch.ones(4,8,dtype=torch.bfloat16),),Path(d)/'m.fxb',user_output_indices=[0,0],compile_workers=1)
   compile.assert_not_called()
 def test_batched_linear_reuses_existing_public_kernel_rules(self):
  from tplmachine.execution_plan import export_model
  model=torch.nn.Sequential(torch.nn.Linear(8,12),torch.nn.ReLU()).bfloat16().eval().requires_grad_(False)
  with tempfile.TemporaryDirectory() as d,patch('tplmachine.execution_plan._compile_kernel',side_effect=self.compile) as compile,patch('fxbex.execution_fxb.export_execution_plan',return_value={}):
   report=export_model(model,(torch.ones(2,4,8,dtype=torch.bfloat16),),Path(d)/'m.fxb',compile_workers=1)
   self.assertEqual(compile.call_args.args[0][0],'batch_linear_relu');self.assertEqual(report['regions'],1)
 def test_lookup_bounds_and_typed_semantics_do_not_depend_on_class_name(self):
  from tplmachine.execution_plan import export_model
  class Lookup(torch.nn.Module):
   def __init__(self):super().__init__();self.table=torch.nn.Embedding(32,8)
   def forward(self,ids):return self.table(ids)
  class DifferentName(Lookup):pass
  model=Lookup().bfloat16().eval().requires_grad_(False)
  with tempfile.TemporaryDirectory() as d,patch('tplmachine.execution_plan._compile_kernel',side_effect=self.compile) as compile,patch('fxbex.execution_fxb.export_execution_plan',return_value={}) as writer:
   export_model(model,(torch.ones(2,8,dtype=torch.int32),),Path(d)/'m.fxb',compile_workers=1)
   plan=writer.call_args.args[0];index=plan['entries']['forward']['inputs'][0]
   self.assertEqual(plan['tensors'][index]['value_range'],{'min':0,'max_exclusive':32})
   self.assertEqual(compile.call_args.args[0][0],'embedding')
   other=DifferentName().bfloat16().eval().requires_grad_(False)
   export_model(other,(torch.ones(2,8,dtype=torch.int32),),Path(d)/'other.fxb',compile_workers=1)
   second=writer.call_args.args[0]
   self.assertEqual(plan['kernels'],second['kernels'])
   self.assertNotEqual(plan['source_metadata']['architecture'],second['source_metadata']['architecture'])
 def test_residual_state_fuses_and_preserves_shared_user_state_output(self):
  from tplmachine.execution_plan import export_model
  class Cell(torch.nn.Module):
   def forward(self,x,state):
    y=torch.relu(x+state)+x
    return y,y
  x=torch.ones(4,8,dtype=torch.bfloat16)
  with tempfile.TemporaryDirectory() as d,patch('tplmachine.execution_plan._compile_kernel',side_effect=self.compile) as compile,patch('fxbex.execution_fxb.export_execution_plan',return_value={}) as writer:
   report=export_model(Cell(),(x,torch.zeros_like(x)),Path(d)/'m.fxb',state_inputs={1:'slot'},state_updates={'slot':1},compile_workers=1)
   plan=writer.call_args.args[0];entry=plan['entries']['forward']
   self.assertEqual(compile.call_args.args[0][0],'region');self.assertEqual(len(entry['steps']),1)
   self.assertIn('slot',entry['steps'][0]['inputs']);self.assertEqual(entry['state_updates']['slot'],entry['outputs'][0])
   self.assertTrue(report['fusion']['applied'])
 def test_region_identity_ignores_model_class_and_parameter_names(self):
  from tplmachine.execution_plan import export_model
  class First(torch.nn.Module):
   def __init__(self):super().__init__();self.projection=torch.nn.Linear(8,8)
   def forward(self,x):return self.projection(x)+x
  class Second(torch.nn.Module):
   def __init__(self):super().__init__();self.different=torch.nn.Linear(8,8)
   def forward(self,x):return self.different(x)+x
  with tempfile.TemporaryDirectory() as d,patch('tplmachine.execution_plan._compile_kernel',side_effect=self.compile) as compile,patch('fxbex.execution_fxb.export_execution_plan',return_value={}) as writer:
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
  with tempfile.TemporaryDirectory() as d,patch('tplmachine.execution_plan._compile_kernel',side_effect=self.compile) as compile,patch('fxbex.execution_fxb.export_execution_plan',return_value={}) as writer:
   report=export_model(Large(),(torch.ones(4,8,dtype=torch.bfloat16),),Path(d)/'large.fxb',compile_workers=1)
   self.assertFalse(report['fusion']['applied']);self.assertEqual(report['regions'],9)
   self.assertEqual({c.args[0][0] for c in compile.call_args_list},{'add'})
  class Small(torch.nn.Module):
   def forward(self,x):return torch.relu(x+x)+x
  def rejected(request):
   if request[0]=='region':raise EDFExportError('TCL_COMPILE_FAILED','fixture rejection')
   return self.compile(request)
  with tempfile.TemporaryDirectory() as d,patch('tplmachine.execution_plan._compile_kernel',side_effect=rejected),patch('fxbex.execution_fxb.export_execution_plan',return_value={}) as writer:
   report=export_model(Small(),(torch.ones(4,8,dtype=torch.bfloat16),),Path(d)/'small.fxb',compile_workers=1)
   self.assertFalse(report['fusion']['applied']);self.assertEqual(report['regions'],3)
   self.assertEqual(report['fusion']['rejection']['code'],'TCL_COMPILE_FAILED')
 def test_closed_layout_chain_is_one_typed_region(self):
  from tplmachine.execution_plan import export_model
  class Layout(torch.nn.Module):
   def forward(self,x):return x[None].expand(2,4,8)[:,1:3].contiguous()
  for dtype in (torch.bfloat16,torch.float32,torch.int32):
   with self.subTest(dtype=dtype),tempfile.TemporaryDirectory() as d,patch('tplmachine.execution_plan._compile_kernel',side_effect=self.compile) as compile,patch('fxbex.execution_fxb.export_execution_plan',return_value={}) as writer:
    result=export_model(Layout(),(torch.ones(4,8,dtype=dtype),),Path(d)/'m.fxb',compile_workers=1)
    self.assertEqual(result['regions'],1);self.assertEqual(compile.call_args.args[0][0],'layout')
    plan=writer.call_args.args[0];out=plan['entries']['forward']['outputs'][0]
    self.assertEqual(plan['tensors'][out]['shape'],[2,2,8]);self.assertEqual(plan['tensors'][out]['stride'],[16,8,1])
