import unittest
from unittest.mock import Mock,patch
from types import SimpleNamespace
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
            def forward(self,x,y):return torch.fmod(x,y+2)  # fmod.Tensor still has no rule; atan gained one
        ep=torch.export.export(M(),(torch.ones(2,8),torch.ones(8)),strict=False)
        r=inventory(ep);self.assertEqual(r['counts']['generatable_requires_exact_validation'],1)
        self.assertEqual(r['counts']['implementation_candidate'],1)
        self.assertTrue(all(n['hardware_support']=='not_established' for n in r['nodes']))
    def test_backward_is_out_of_scope_not_hardware_impossible(self):
        n=Mock();n.target='aten.threshold_backward.default';n.name='backward';n.args=();n.meta={}
        r=classify(n);self.assertEqual(r['status'],'excluded_from_inference_scope');self.assertFalse(r['implementation_target'])
    @unittest.skipIf(torch is None,'optional PyTorch')
    def test_conv2d_inventory_uses_static_geometry_and_records_output_stride(self):
        model=torch.nn.Conv2d(3,8,3,stride=(1,2),padding=1).to(torch.bfloat16).eval().requires_grad_(False)
        args=(torch.zeros((1,3,12,16),dtype=torch.bfloat16),)
        row=next(row for row in inventory(torch.export.export(model,args,strict=False))['nodes']
                 if row['operator']=='aten.conv2d.default')
        self.assertEqual(row['status'],'generatable_requires_exact_validation')
        self.assertEqual(row['attributes']['stride'],[1,2])
        self.assertEqual(row['output']['stride'],[768,96,8,1])
        self.assertEqual(row['npu_execution'],'unknown')
    def test_cost_recommendation_is_not_activation_and_unknown_is_not_zero(self):
        estimator=CostEstimator(tool={})
        estimator.evaluate=Mock(side_effect=[{'estimated_cycles':None},{'estimated_cycles':20,'value_origin':'official_estimator'},RuntimeError('local failure')])
        r=estimator.recommend([{'id':str(i),'source':'unused.tc'} for i in range(3)])
        self.assertEqual(r['recommended_candidate'],'1');self.assertFalse(r['runtime_activation'])
        self.assertEqual(len(r['candidates']),3)

    def test_inventory_additive_graph_includes_placeholders_and_output(self):
        x=SimpleNamespace(name='x',op='placeholder',all_input_nodes=[])
        y=SimpleNamespace(name='nested',op='call_function',all_input_nodes=[x])
        out=SimpleNamespace(name='output',op='output',all_input_nodes=[y])
        exported=SimpleNamespace(graph=SimpleNamespace(nodes=[x,y,out]))
        with patch('tplmachine.operator_catalog.classify',return_value={'node':'nested','status':'candidate'}):
            value=inventory(exported)
        self.assertEqual(value['schema'],'tclmachine.operator-inventory.v1')
        self.assertEqual(value['dependency_graph'],{'x':[],'nested':['x'],'output':['nested']})
        self.assertEqual(len(value['nodes']),1)
