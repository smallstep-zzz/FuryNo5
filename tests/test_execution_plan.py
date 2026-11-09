"""Producer logic only; fake artifacts do not establish NPU execution."""
import json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
try:import torch
except ImportError:torch=None

@unittest.skipIf(torch is None,'optional Torch')
class Producer(unittest.TestCase):
 def compile(self,request):
  kind,specs,root=request
  return {'edf_path':'test-only.edf','edf_sha256':'a'*64,'abi':{'inputs':['arg']*len(specs),'outputs':['result']},'expected_num_fusion':8,
      'inputs':[{'user_index':i} for i in range(len(specs))],
      'compatibility':{'torch':'fixture','furiosa-torch':'fixture','furiosa-tcc':'fixture'},'compiler_identity':{'version':'fixture','revision':'fixture'},'compile_reused':False}
 def test_biased_multilayer_graph_fuses_relu_and_binds_external_weights(self):
  from tplmachine.execution_plan import export_model
  model=torch.nn.Sequential(torch.nn.Linear(8,12),torch.nn.ReLU(),torch.nn.Linear(12,8)).bfloat16().eval().requires_grad_(False)
  with tempfile.TemporaryDirectory() as d,patch('tplmachine.execution_plan._compile_kernel',side_effect=self.compile) as compile,patch('fxbex.execution_fxb.export_execution_plan',return_value={}) as writer:
   result=export_model(model,(torch.ones(4,8,dtype=torch.bfloat16),),Path(d)/'m.fxb',compile_workers=1)
   self.assertEqual([c.args[0][0] for c in compile.call_args_list],['linear_relu','linear'])
   plan=writer.call_args.args[0];self.assertEqual(len(plan['entries']['forward']['steps']),2)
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
