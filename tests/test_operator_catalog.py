import unittest
from unittest.mock import Mock
try:
 import torch
except ImportError:
 torch=None
from tplmachine.operator_catalog import inventory,classify
from tplmachine.cost_provider import CostEstimator

class CatalogTests(unittest.TestCase):
    @unittest.skipIf(torch is None,'optional PyTorch')
    def test_missing_rule_is_not_hardware_failure(self):
        class M(torch.nn.Module):
            def forward(self,x,y):return (x+y)/y
        ep=torch.export.export(M(),(torch.ones(2,8),torch.ones(8)),strict=False)
        r=inventory(ep);self.assertEqual(r['counts']['generatable_requires_exact_validation'],1)
        self.assertEqual(r['counts']['implementation_candidate'],1)
        self.assertTrue(all(n['hardware_support']=='not_established' for n in r['nodes']))
    def test_backward_is_out_of_scope_not_hardware_impossible(self):
        n=Mock();n.target='aten.threshold_backward.default';n.name='backward';n.args=();n.meta={}
        r=classify(n);self.assertEqual(r['status'],'excluded_from_inference_scope');self.assertFalse(r['implementation_target'])
    def test_cost_recommendation_is_not_activation_and_unknown_is_not_zero(self):
        estimator=CostEstimator(tool={})
        estimator.evaluate=Mock(side_effect=[{'estimated_cycles':None},{'estimated_cycles':20,'value_origin':'official_estimator'},RuntimeError('local failure')])
        r=estimator.recommend([{'id':str(i),'source':'unused.tc'} for i in range(3)])
        self.assertEqual(r['recommended_candidate'],'1');self.assertFalse(r['runtime_activation'])
        self.assertEqual(len(r['candidates']),3)
