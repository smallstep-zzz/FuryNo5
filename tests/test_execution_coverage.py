import unittest
from tplmachine.evidence import execution_plan_coverage
class ExecutionCoverage(unittest.TestCase):
 def plan(self):
  return {'kernels':{'c':{'execution_kind':'static_value_preparation','abi':{'inputs':[]}},'k':{'abi':{'inputs':['x']}}},
   'entries':{'forward':{'steps':[{'kernel':'c','inputs':[],'outputs':['c']},{'kernel':'k','inputs':['c'],'outputs':['y']}]}}}
 def test_preparation_is_not_counted_as_npu_compute(self):
  p=self.plan();r=execution_plan_coverage(p,[{'name':'execution_plan::forward::0::c'},{'name':'npu2::Task::execution_plan::forward::1::k'}])
  self.assertEqual(r['npu_confirmed_graphs'],1);self.assertEqual(r['expected_compute_graphs'],1)
  self.assertTrue(r['static_preparation_steps'][0]['call_observed'])
  self.assertFalse(r['static_preparation_steps'][0]['compute_task_observed'])
 def test_no_trace_and_mislabelled_preparation_fail_closed(self):
  r=execution_plan_coverage(self.plan(),[]);self.assertEqual(r['unknown_graphs'],1)
  self.assertFalse(r['static_preparation_steps'][0]['call_observed'])
  p=self.plan();p['entries']['forward']['steps'][0]['inputs']=['x']
  with self.assertRaises(ValueError):execution_plan_coverage(p,[])
