import tempfile,unittest
from pathlib import Path
from unittest.mock import patch,MagicMock
from tplmachine.io import InputError,write_json
from tplmachine.research.improvement_model import contracts,region_tasks

class BoundaryIntegration(unittest.TestCase):
 def test_public_planner_is_the_same_tested_core_not_a_playground_dependency(self):
  import tclmachine
  from tests.test_region_planner import fixture,add
  g,b=fixture();add(g,b,'whole',['a','b'],5,baseline=True)
  self.assertEqual(tclmachine.plan_regions(g,b)['selected']['plan']['cost'],5)
 def test_only_explicit_gated_silu_configs_add_synthetic_pairs(self):
  cfg={'hidden_size':128,'intermediate_size':256,'num_hidden_layers':2,'num_attention_heads':4,'hidden_act':'silu'}
  tasks=contracts(cfg,'source/name',[1,16]);pairs=region_tasks(cfg,'source/name',tasks)
  self.assertEqual(len(pairs),2);self.assertTrue(all(t['operator']=='region.gated_mlp_pair' for t in pairs))
  self.assertEqual(region_tasks(dict(cfg,hidden_act='gelu'),'source/name',tasks),[])
  self.assertEqual(region_tasks(dict(cfg,num_hidden_layers=1),'source/name',tasks),[])
 def test_matrix_prior_cannot_train_on_whole_region_costs(self):
  from tplmachine.improvement import fit_tool_surrogate
  with tempfile.TemporaryDirectory() as d:
   root=Path(d);write_json(root/'sample_index.json',[{'key':'pair','contexts':[{'operator':'region.gated_mlp_pair','shape':[1,128,256]}]}])
   work=MagicMock();work.store.get.return_value={'status':'estimated','source_kind':'compiler_estimate','estimated_cycles':100}
   with patch('tplmachine.improvement.Workspace',return_value=work):
    r=fit_tool_surrogate(root,root,root/'model')
   self.assertEqual(r['status'],'insufficient_data');self.assertEqual(r['rows'],0)
 def test_template_bounds_are_explicit(self):
  from tplmachine.region_templates import packed_mlp_region
  for h,n,blocks in ((0,16,2),(16,0,2),(16,32,3)):
   with self.assertRaises(InputError):packed_mlp_region(h,n,blocks=blocks)

try:
 import torch
except ImportError:torch=None

@unittest.skipIf(torch is None,'CPU template check needs torch')
class TorchRegion(unittest.TestCase):
 def test_pair_preserves_bf16_rounding_and_distinct_weight_sets(self):
  import tclmachine
  import torch.nn.functional as F
  torch.manual_seed(2);x=torch.randn(4,16,dtype=torch.bfloat16)
  weights=[torch.randn(*s,dtype=torch.bfloat16) for s in ((64,16),(16,32),(64,16),(16,32))]
  expected=x
  for gu,d in ((weights[0],weights[1]),(weights[2],weights[3])):
   v=F.linear(expected,gu);g,u=v[:,:32],v[:,32:]
   expected=F.linear(F.silu(g.float()).to(g.dtype)*u,d)
  self.assertTrue(torch.equal(tclmachine.packed_mlp_region(16,32)(x,*weights),expected))

if __name__=='__main__':unittest.main()
