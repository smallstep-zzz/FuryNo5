import itertools,unittest
from unittest.mock import patch
from pathlib import Path
import tempfile,json
try:
 import torch
except ImportError:
 torch=None
from tplmachine.edf_export import _tensor
from tplmachine.reduction_rules import build_reduction
from tplmachine.execution_plan import export_model
@unittest.skipIf(torch is None,'optional PyTorch')
class ReductionRules(unittest.TestCase):
 def test_metadata_matches_torch_for_axis_and_dtype_classes(self):
  for shape in ((2,8),(2,3,8),(2,3,4,8)):
   dims=[[-1],[0]]+([[0,2]] if len(shape)>2 else [])
   for dtype,op,dim,keep in itertools.product((torch.bfloat16,torch.float32),('sum','mean'),dims,(False,True)):
    x=torch.ones(shape,dtype=dtype);expected=getattr(torch,op)(x,dim,keepdim=keep)
    p=build_reduction(op,[_tensor(x,'x')],{'dims':dim,'keepdim':keep})
    self.assertEqual(p.shape,tuple(expected.shape));self.assertEqual(p.dtype,str(expected.dtype).removeprefix('torch.'))
    self.assertNotIn('t[A0, A2]',p.dsl)
 def test_invalid_axes_and_downcast_remain_explicit(self):
  spec=_tensor(torch.ones(2,8),'x')
  for attrs in ({'dims':[1,1]},{'dims':[2]},{'dims':[1],'dtype':'bfloat16'}):
   with self.assertRaises(ValueError):build_reduction('sum',[spec],attrs)

 def test_all_axes_have_a_true_scalar_output(self):
  spec=_tensor(torch.ones(2,8),'x')
  for operation,dims in (('mean',None),('sum',[]),('sum',[0,1])):
   with self.subTest(operation=operation,dims=dims):
    program=build_reduction(operation,[spec],{'dims':dims})
    self.assertEqual(program.shape,())
    self.assertIn('-> []/f32',program.dsl)
 def test_preflight_only_never_compiles_or_writes_an_fxb(self):
  try:import fxbx
  except ImportError:self.skipTest("optional matching fxbX consumer")
  class M(torch.nn.Module):
   def forward(self,x):return torch.mean(x,[-1],True)
  with tempfile.TemporaryDirectory() as d,patch('tplmachine.execution_plan._compile_groups') as compile,patch('tplmachine.fxb_export.execution_fxb.export_execution_plan') as writer:
   path=Path(d)/'m.fxb';r=export_model(M(),(torch.ones(2,8),),path,preflight_only=True)
   self.assertEqual(r['status'],'admitted_not_compiled');self.assertFalse(path.exists());self.assertEqual(r['npu_execution'],'not_run')
   compile.assert_not_called();writer.assert_not_called()
   inventory=json.loads((Path(str(path)+'.plan')/'operator-inventory.json').read_text())
   self.assertTrue(all(n['admission']=='metadata_admitted' and n['npu_execution']=='unknown' for n in inventory['nodes']))
