"""Metadata/producer tests; mocked compiler bytes are not NPU acceptance."""
from pathlib import Path
from types import SimpleNamespace
import tempfile,unittest
from unittest.mock import patch
try:
 import torch,furiosa.tcl
except ImportError:torch=None

@unittest.skipIf(torch is None,'optional Torch and Furiosa TCL SDK')
class TclEDF(unittest.TestCase):
 def test_public_tcc_keeps_kernel_argument_order_and_external_state(self):
  from tplmachine.tcl_edf import export_single_aten
  m=torch.nn.Linear(8,6).bfloat16().eval().requires_grad_(False);args=(torch.ones(4,8,dtype=torch.bfloat16),)
  ep=torch.export.export(m,args,strict=False)
  def compile(command,**kwargs):
   Path(command[command.index('--output')+1]).write_bytes(b'test-only-edf');return 0
  loader=lambda raw:SimpleNamespace(input_dram_shapes=['x','weight','bias'],output_dram_shapes=['y'],expected_num_fusion=8)
  with tempfile.TemporaryDirectory() as d,patch('subprocess.check_output',return_value='tcc v2026.4.0 (runtime), furiosa-compiler 2026.4.0 (compiler)'),patch('tplmachine.compile_job.run_compiler',side_effect=compile) as compiler:
   r=export_single_aten(ep,args,artifact_root=d,edf_loader=loader)
   self.assertEqual([s['kind'] for s in r.contract['inputs']],['user_input','parameter','parameter'])
   self.assertEqual([s.get('target') for s in r.contract['inputs']],[None,'weight','bias'])
   self.assertEqual(r.contract['compiler_identity']['revision'],'compiler')
   self.assertIn('--no-compiler-cache',compiler.call_args.args[0])
   self.assertEqual(Path(r.contract['edf_path']).read_bytes(),b'test-only-edf')
 def test_multi_operation_graph_and_unmapped_config_stop_before_compile(self):
  from tplmachine.tcl_edf import export_single_aten
  model=torch.nn.Sequential(torch.nn.Linear(8,6),torch.nn.Sigmoid()).bfloat16().eval().requires_grad_(False)
  args=(torch.ones(4,8,dtype=torch.bfloat16),);ep=torch.export.export(model,args,strict=False)
  with patch('tplmachine.compile_job.run_compiler') as compiler:
   with self.assertRaisesRegex(ValueError,'one supported region'):export_single_aten(ep,args)
   with self.assertRaisesRegex(ValueError,'default config'):export_single_aten(ep,args,config={})
   compiler.assert_not_called()
