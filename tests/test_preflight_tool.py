import json,tempfile,unittest
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace
try:
 import torch
except ImportError:
 torch=None
from tplmachine.research.preflight import worker,main,implementation_identity

def fixture(case):
 class Mean(torch.nn.Module):
  def forward(self,x):return x.mean([-1],True)
 return Mean(),(torch.ones(2,8),),{'fixture':case}
class PreflightTool(unittest.TestCase):
 def test_source_identity_records_exact_paths_hashes_and_missing_capabilities(self):
  class Consumer:
   supports_zero_input_kernels=True
  with tempfile.TemporaryDirectory() as d:
   modules={}
   for name in ('tplmachine','tplmachine.execution_plan','tplmachine.static_values','fxbx','fxbex.execution_fxb'):
    path=Path(d)/(name+'.py');path.write_text(name+'\n')
    modules[name]=SimpleNamespace(__file__=str(path))
   modules['fxbx'].ExecutionFXB=Consumer
   with patch('tplmachine.research.preflight.importlib.import_module',side_effect=modules.__getitem__):
    identity=implementation_identity()
   for role,names in (('producer',('tplmachine','tplmachine.execution_plan','tplmachine.static_values')),
                      ('consumer',('fxbx','fxbex.execution_fxb'))):
    for name in names:
     self.assertEqual(identity[role][name],{'path':str((Path(d)/(name+'.py')).resolve()),
       'sha256':sha256((name+'\n').encode()).hexdigest()})
   flags=identity['consumer']['feature_flags']
   self.assertEqual(flags['supports_zero_input_kernels'],{'present':True,'value':True})
   self.assertEqual(flags['supports_frozen_buffer_guards'],{'present':False,'value':None})
 def test_source_diagnostics_record_missing_imports_without_raising(self):
  with patch('tplmachine.research.preflight.importlib.import_module',side_effect=ImportError('missing consumer')):
   identity=implementation_identity()
  self.assertIsNone(identity['consumer']['fxbx']['path'])
  self.assertEqual(identity['consumer']['fxbx']['error']['type'],'ImportError')
  self.assertFalse(identity['consumer']['feature_flags']['supports_zero_input_kernels']['present'])
 @unittest.skipIf(torch is None,'optional PyTorch')
 def test_cpu_worker_does_not_compile_or_create_package(self):
  try:import fxbx
  except ImportError:self.skipTest("optional matching fxbX consumer")
  with tempfile.TemporaryDirectory() as d:
   root=Path(d)/'one';worker(__name__+':fixture','one',root)
   r=json.loads((root/'result.json').read_text());self.assertEqual(r['status'],'admitted_not_compiled')
   self.assertEqual(r['npu_execution'],'not_run');self.assertEqual(r['compilation'],'not_run');self.assertFalse((root/'model.fxb').exists())
   self.assertEqual(r['implementation_identity']['schema'],'tclmachine.preflight-implementation.v1')
 def test_crashed_worker_is_recorded_and_next_case_runs(self):
  with tempfile.TemporaryDirectory() as d,patch('sys.argv',['preflight','--factory','unused:factory','--cases','one','two','--out',str(Path(d)/'run')]),patch('tplmachine.research.preflight.subprocess.run',return_value=SimpleNamespace(returncode=-11)) as run:
   with self.assertRaises(SystemExit) as exit:main()
   self.assertEqual(exit.exception.code,1);self.assertEqual(run.call_count,2)
   rows=json.loads((Path(d)/'run/summary.json').read_text());self.assertTrue(all(r['status']=='worker_failed' and r['exit_code']==-11 for r in rows))
