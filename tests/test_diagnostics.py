import unittest
from tplmachine.diagnostics import diagnose,trace_hotspots
class Diagnosis(unittest.TestCase):
 def test_host_hotspots_produce_bounded_actions_not_cpu_fallback_claim(self):
  rows=[{'function':'io.open','calls':500,'self_s':.1,'cumulative_s':.4},{'function':'furiosa.torch Runnable.run','calls':300,'self_s':.2,'cumulative_s':.3}]
  r=diagnose({'top_host_elapsed':rows})
  self.assertEqual({a['code'] for a in r['next_actions']},{'warm_audit_io','dense_launch_boundaries'})
  self.assertFalse(any(f['code']=='model_cpu_route' for f in r['facts']))

 def test_trace_gap_is_not_called_cpu_fallback(self):
  d=diagnose({'coverage':{'unknown_graphs':1},'status':'failed'})
  self.assertEqual(d['facts'][0]['code'],'execution_evidence_gap');self.assertFalse(d['runtime_promotion'])
 def test_distinguish_wait_cold_start_and_sync(self):
  d=diagnose({'status':'passed','mean_ns':{'split_sync':100,'split_deferred':60,'torch_joint':40}},cost={'seconds':{'load':8,'execute_phase_excluding_admission':10,'npu_queue_wait':20}})
  self.assertEqual({x['code'] for x in d['next_actions']},{'resource_wait','cold_start_dominated','synchronization_opportunity','region_opportunity'})
 def test_nested_trace_intervals_not_double_counted(self):
  d=trace_hotspots([{'name':'npu::Task','ph':'X','ts':a,'dur':b,'args':{'uid':0}} for a,b in [(0,10),(1,5),(9,5)]])
  self.assertEqual(d[0]['union_duration_us'],14)
 def test_no_metrics_no_performance_claim(self):
  self.assertEqual(diagnose({'status':'passed'})['next_actions'],[])
