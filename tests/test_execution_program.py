"""Program composition without real compilation; hardware test is separate."""
import json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import torch
from tplmachine.execution_program import export_program

class ExecutionProgramTests(unittest.TestCase):
    def compiler(self,request):
        _,specs,*_=request
        return {'edf_path':'test-only.edf','edf_sha256':'a'*64,'abi':{'inputs':['arg']*len(specs),'outputs':['result']},
                'expected_num_fusion':8,'inputs':[{'user_index':i} for i in range(len(specs))],
                'compatibility':{'torch':'fixture','furiosa-torch':'fixture','furiosa-tcc':'fixture'},
                'compiler_identity':{'version':'fixture','revision':'fixture'},'compile_reused':False}
    def cell(self):
        class Cell(torch.nn.Module):
            def forward(self,x,state):
                y=x+state
                return y,y
        return Cell()
    def entry(self,model,rows=2):
        x=torch.ones(rows,4,dtype=torch.bfloat16)
        return {'model':model,'example_inputs':(x,torch.zeros_like(x)),
                'state_inputs':{1:'slot'},'state_updates':{'slot':1}}
    def test_named_calls_share_state_and_deduplicate_identical_kernels(self):
        with tempfile.TemporaryDirectory() as d,patch('tplmachine.execution_plan._compile_kernel',side_effect=self.compiler),patch('tplmachine.fxb_export.execution_fxb.export_execution_plan',return_value={}):
            result=export_program({'prefill':self.entry(self.cell()),'decode':self.entry(self.cell())},Path(d)/'p.fxb',compile_workers=1)
            plan=json.loads(Path(result['plan']).read_text())
            from fxbex.execution_fxb import validate_execution_plan
            validate_execution_plan(plan)
            self.assertEqual(set(plan['entries']),{'prefill','decode'})
            self.assertEqual(result['shared_state_slots'],1);self.assertEqual(len(plan['kernels']),1)
            self.assertEqual(list(plan['entries']['prefill']['state_updates']),['state:slot'])
            self.assertNotEqual(plan['entries']['prefill']['inputs'],plan['entries']['decode']['inputs'])
            mapping=json.loads(Path(str(Path(d)/'p.fxb')+'.inspector.json').read_text())
            self.assertTrue(any(n['name'].startswith('prefill:') for n in mapping['nodes']))
            self.assertTrue(any(n['name'].startswith('decode:') for n in mapping['nodes']))
            self.assertEqual({r['kernel'] for r in mapping['regions']},set(plan['kernels']))
    def test_incompatible_state_shape_is_not_silently_reallocated(self):
        with tempfile.TemporaryDirectory() as d,patch('tplmachine.execution_plan._compile_kernel',side_effect=self.compiler),patch('tplmachine.fxb_export.execution_fxb.export_execution_plan',return_value={}):
            out=Path(d)/'p.fxb'
            with self.assertRaisesRegex(ValueError,'shared tensor contracts differ'):
                export_program({'prefill':self.entry(self.cell()),'decode':self.entry(self.cell(),rows=3)},out,compile_workers=1)
            self.assertFalse(out.exists())
    def test_same_named_weight_must_be_shared_not_only_same_shape(self):
        class Cell(torch.nn.Module):
            def __init__(self):super().__init__();self.weight=torch.nn.Parameter(torch.ones(2,4,dtype=torch.bfloat16),requires_grad=False)
            def forward(self,x,state):
                y=x+self.weight+state
                return y,y
        with tempfile.TemporaryDirectory() as d,patch('tplmachine.execution_plan._compile_kernel',side_effect=self.compiler),patch('tplmachine.fxb_export.execution_fxb.export_execution_plan',return_value={}):
            with self.assertRaisesRegex(ValueError,'same tensor object'):
                export_program({'a':self.entry(Cell()),'b':self.entry(Cell())},Path(d)/'p.fxb',compile_workers=1)

if __name__=='__main__':unittest.main()
