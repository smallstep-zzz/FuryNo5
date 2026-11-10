import json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace
try:
 import torch
except ImportError:
 torch=None
from tplmachine.research.preflight import worker,main

def fixture(case):
 class Mean(torch.nn.Module):
  def forward(self,x):return x.mean([-1],True)
 return Mean(),(torch.ones(2,8),),{'fixture':case}
class PreflightTool(unittest.TestCase):
 @unittest.skipIf(torch is None,'optional PyTorch')
 def test_cpu_worker_does_not_compile_or_create_package(self):
  try:import fxbx
  except ImportError:self.skipTest("optional matching fxbX consumer")
  with tempfile.TemporaryDirectory() as d:
   root=Path(d)/'one';worker(__name__+':fixture','one',root)
   r=json.loads((root/'result.json').read_text());self.assertEqual(r['status'],'admitted_not_compiled')
   self.assertEqual(r['npu_execution'],'not_run');self.assertEqual(r['compilation'],'not_run');self.assertFalse((root/'model.fxb').exists())
 def test_crashed_worker_is_recorded_and_next_case_runs(self):
  with tempfile.TemporaryDirectory() as d,patch('sys.argv',['preflight','--factory','unused:factory','--cases','one','two','--out',str(Path(d)/'run')]),patch('tplmachine.research.preflight.subprocess.run',return_value=SimpleNamespace(returncode=-11)) as run:
   with self.assertRaises(SystemExit) as exit:main()
   self.assertEqual(exit.exception.code,1);self.assertEqual(run.call_count,2)
   rows=json.loads((Path(d)/'run/summary.json').read_text());self.assertTrue(all(r['status']=='worker_failed' and r['exit_code']==-11 for r in rows))
