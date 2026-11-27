import unittest
import torch
from tplmachine.coarse_partition import partition_exported
from torch.export.graph_signature import InputKind

class StaticStateTest(unittest.TestCase):
 def test_frozen_weights_keep_parameter_roles_and_runtime_input_stays_live(self):
  torch.manual_seed(12)
  model=torch.nn.Sequential(torch.nn.Linear(4,4),torch.nn.ReLU(),torch.nn.Linear(4,3)).eval().requires_grad_(False)
  x=torch.randn(2,4)
  ep=torch.export.export(model,(x,),strict=False)
  graph,parts,args=partition_exported(ep,(x,),parts=2,bind_static_state=True)
  self.assertTrue(any(s.kind==InputKind.PARAMETER for part in parts.values() for s in part.graph_signature.input_specs))
  with torch.no_grad():
   for value in (x,x+1):torch.testing.assert_close(graph(value),model(value),atol=0,rtol=0)
  self.assertEqual(graph.meta['coarse_partition']['static_binding_cpu_bitwise'],'passed')
  known={p.data_ptr() for p in model.parameters()}
  self.assertTrue({p.data_ptr() for part in parts.values() for p in part.state_dict.values()}<=known)

if __name__=='__main__':unittest.main()
