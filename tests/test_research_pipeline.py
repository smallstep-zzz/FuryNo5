import unittest
from tplmachine.research.rules import propose,build,SchedulePlan
from tplmachine.research.features import extract,WorkingSet
from tplmachine.research.manager import fairness
from tplmachine.research.validation import evaluate_new_models

class ResearchPipelineTests(unittest.TestCase):
 def test_composed_linear_rules_preserve_output(self):
  import torch
  torch.manual_seed(19)
  contract={'family':'linear','attributes':{'out_features':8,'bias':True},
    'inputs':[{'shape':[2,3,4],'dtype':'float32'},{'shape':[8,4],'dtype':'float32'},{'shape':[8],'dtype':'float32'}],
    'outputs':[{'shape':[2,3,8],'dtype':'float32'}]}
  args=(torch.randn(2,3,4),torch.randn(8,4),torch.randn(8))
  reference=build(contract,SchedulePlan())(*args)
  plans=propose(contract)
  self.assertGreater(len(plans),3)
  for plan in plans:
   torch.testing.assert_close(build(contract,plan)(*args),reference)
   f=extract(contract,plan)
   self.assertEqual(f['graph_submission_count'],1)
   self.assertNotIn('model',f)
 def test_grouped_conv_never_channel_splits(self):
  c={'family':'conv2d','attributes':{'groups':4,'padding':[1,1]},'inputs':[{'shape':[1,4,8,8]}]}
  self.assertTrue(all(p.split==1 for p in propose(c)))
 def test_fairness_deduplicates_contracts(self):
  rows=[{'model':m,'query_id':q,'split':'train'} for m,q in [('a','x'),('b','x'),('b','y')]]
  self.assertEqual(len(fairness(rows,10,'train')),2)
 def test_working_set_capacity_bound(self):
  cache=WorkingSet(10)
  cache.access('a',6);cache.access('b',6)
  self.assertEqual(cache.evictions,1)
  self.assertLessEqual(cache.bytes,10)
  cache.access('huge',20)
  self.assertLessEqual(cache.bytes,10)

if __name__=='__main__':unittest.main()

class PredictorRoleTests(unittest.TestCase):
 def test_role_selection_and_legacy_snapshot(self):
  from unittest.mock import patch
  from tplmachine.research.learning import predict
  snapshot={'selected':'M0','selected_latency':'M2','models':{'M0':{'type':'analytical','path':'M0.json'},'M2':{'type':'analytical','path':'M2.json'}}}
  with patch('tplmachine.research.learning.read_json',side_effect=lambda p:snapshot if p.name=='snapshot.json' else {'chosen':p.name}),patch('tplmachine.research.learning.analytical_predict',side_effect=lambda m,r:m['chosen']):
   self.assertEqual(predict('.',[],role='latency'),'M2.json')
   self.assertEqual(predict('.',[]),'M0.json')
   del snapshot['selected_latency']
   self.assertEqual(predict('.',[],role='latency'),'M0.json')
   with self.assertRaises(ValueError):predict('.',[],role='bad')
