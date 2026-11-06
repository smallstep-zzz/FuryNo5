import unittest
from tplmachine.semantics import gemm,reduction,TensorContract
from tplmachine.stages import PipelineTask,simulate_pipeline
from tplmachine.costmodel import fit_cost,predict
from tplmachine.adaptive import choose,run
from tplmachine.io import InputError

import tempfile,json,hashlib
from pathlib import Path
_PROOF=tempfile.TemporaryDirectory()
_PROOF_ROOT=Path(_PROOF.name)
(_PROOF_ROOT/'source').mkdir()
(_PROOF_ROOT/'trace.json').write_text('{}')
PROOF_SHA=hashlib.sha256(b'{}').hexdigest()
CONTRACT={'unit':'ns','clock_domain':'host_monotonic','end_bound':'exact','completion_confirmed':True,'profiling_enabled':False}
def record(i):
 f={'kernel_calls':1,'flops':i*100,'transfer_bytes':i*i*10}
 return {'group':str(i),'candidate_id':str(i),'features':f,'source':'hardware','environment':{},'contract':CONTRACT,'samples_ns':[10000]*5,'compiler_calls':0,'completion_confirmed':True,
         'coverage':{'expected_invocations':1,'observed_task_uid_groups':1,'unknown_graphs':0},
         'source_path':str(_PROOF_ROOT/'source'),'proof_files':{'trace.json':PROOF_SHA},
         'numerical_passed':True,'npu_tasks':1,'cpu_routes':0,'unknown_graphs':0,'duration_ns':100+2*f['flops']+3*f['transfer_bytes']}

class Research(unittest.TestCase):
 def test_logical_gemm_reuse_tail_partial_and_buffers(self):
  a=gemm(4,4,4,tile=(2,2,2));b=gemm(4,4,4,tile=(2,2,2),reuse_b=True)
  self.assertEqual(a['logical_reads'],{'A':64,'B':64,'partial':0})
  self.assertEqual(b['logical_reads']['B'],32);self.assertEqual(a['flops'],b['flops'])
  self.assertEqual(gemm(3,3,3,tile=(2,2,2))['flops'],54)
  self.assertEqual(gemm(3,3,3,tile=(2,2,2),pad=True)['flops'],128)
  spill=gemm(4,4,4,tile=(2,2,2),keep_partial=False)
  self.assertEqual(spill['logical_reads']['partial'],64);self.assertEqual(spill['logical_writes']['C_fp32'],128)
  double=gemm(4,4,4,tile=(2,2,2),double_buffer=True)
  self.assertEqual(double['scratch_bytes']-a['scratch_bytes'],16)
  self.assertFalse(gemm(4,4,4,scratch_bytes=1)['legal'])
  self.assertIsNone(a['physical_dma_bytes'])
 def test_contract_and_other_family(self):
  a=TensorContract((1,4),'bfloat16',(4,1));b=TensorContract((1,4),'bfloat16',(0,1),alias='a',state='cache')
  self.assertNotEqual(a.fingerprint,b.fingerprint)
  self.assertGreater(reduction(2,9,tile=4)['logical_partial_bytes'],0)
 def test_pipeline_throughput_dependencies_and_queue(self):
  tasks=[PipelineTask(str(i),10,2,'engine',pipeline_evidence='synthetic fixture') for i in range(10)]
  self.assertEqual(simulate_pipeline(tasks,{'engine':1})['makespan'],28)
  dependent=[PipelineTask(str(i),10,2,'engine',(str(i-1),) if i else (),pipeline_evidence='synthetic') for i in range(10)]
  self.assertEqual(simulate_pipeline(dependent,{'engine':1})['makespan'],100)
  bounded=[PipelineTask(str(i),10,2,'engine',pipeline_evidence='synthetic',queue_capacity=1) for i in range(3)]
  self.assertEqual(simulate_pipeline(bounded,{'engine':1})['makespan'],30)
  with self.assertRaises(InputError):simulate_pipeline([PipelineTask('x',10,2,'engine')],{'engine':1})
 def test_internal_profile_and_holdout(self):
  rows=[record(i) for i in range(1,33)];fit=fit_cost(rows,{})
  self.assertEqual(fit['status'],'accepted');self.assertLess(abs(predict(fit['profile'],record(40)['features'])/record(40)['duration_ns']-1),.02)
  self.assertFalse(set(fit['profile']['training_groups'])&set(fit['profile']['validation_groups']))
  bad=record(40);bad['contract']=dict(CONTRACT,end_bound='upper_bound')
  self.assertEqual(fit_cost([bad],{})['status'],'collecting')
 def test_measurements_change_selection_and_zero_llm(self):
  fitted=fit_cost([record(i) for i in range(1,33)],{})['profile']
  cs=[{'id':str(i),'features':record(i)['features'],'legal':True,'implementation_available':True,'group':str(i)} for i in (2,50,100)]
  rows=[record(1)]
  self.assertEqual(choose(cs,rows,None,1)[0]['id'],'100')
  self.assertEqual(choose(cs,rows,fitted,1)[0]['id'],'2')
  r=run(cs,lambda c:record(int(c['id'])),environment={},budget={'max_trials':2,'wall_s':10,'compile_s':10,'npu_s':10,'host_bytes':1000,'llm_calls':0},baseline='2')
  self.assertEqual(len(r['history']),2);self.assertEqual(r['llm_calls'],0)
  self.assertFalse(r['deployable'])

class PhaseTests(unittest.TestCase):
 def test_dma_overlap_bandwidth_and_buffer_consumers(self):
  from tplmachine.stages import simulate_phases
  ops=[{'id':'dma','duration':8,'resources':{'link':60}}, {'id':'compute','duration':8,'resources':{'engine':1}}]
  self.assertEqual(simulate_phases(ops,{'link':100,'engine':1})['makespan'],8)
  ops[1]['resources']={'link':60}
  self.assertEqual(simulate_phases(ops,{'link':100})['makespan'],16)
  ops=[{'id':'consume','duration':8,'resources':{'engine':1}}, {'id':'reuse-buffer','duration':2,'resources':{'link':1},'deps':['consume']}]
  self.assertEqual(simulate_phases(ops,{'engine':1,'link':1})['makespan'],10)
 def test_fitted_profile_is_used_in_simulator(self):
  from tplmachine.costmodel import simulate_cost
  profile=fit_cost([record(i) for i in range(1,33)],{})['profile']
  predicted=simulate_cost(profile,[record(40)['features']])
  self.assertEqual(predicted['profile_version'],profile['version'])
  self.assertEqual(predicted['makespan'],predict(profile,record(40)['features']))

class LegalityTests(unittest.TestCase):
 def test_adapter_cannot_claim_unsupported_cache_placement(self):
  from tplmachine.semantics import legal_mapping
  f=gemm(4,4,4,reuse_b=True)
  self.assertFalse(legal_mapping(f,{'families':['gemm']})['legal'])

class ActionAndNativeTests(unittest.TestCase):
 def test_action_counts_are_separate_from_unknown_prices(self):
  from tplmachine.semantics import action_estimate
  f=reduction(2,8);self.assertIsNone(action_estimate(f,{})['cost'])
  p={k:1 for k in ('flops','logical_transfer_bytes','transfers','kernel_calls')}
  self.assertEqual(action_estimate(f,p)['cost'],sum(action_estimate(f,p)['actions'].values()))
 def test_pipeline_native_differential_when_toolchain_provided(self):
  import os
  native=os.environ.get('TPLMACHINE_NATIVE')
  if not native:self.skipTest('explicit trusted native scheduler executable not configured')
  tasks=[PipelineTask(str(i),10,2,'engine',pipeline_evidence='synthetic fixture',queue_capacity=3) for i in range(10)]
  self.assertEqual(simulate_pipeline(tasks,{'engine':1})['makespan'],simulate_pipeline(tasks,{'engine':1},native=native)['makespan'])

class ProfilePersistenceTests(unittest.TestCase):
 def test_updated_internal_profiles_are_versioned_and_reusable(self):
  from pathlib import Path
  import tempfile
  cs=[{'id':str(i),'features':record(i)['features'],'legal':True,'implementation_available':True,'group':str(i)} for i in range(1,17)]
  with tempfile.TemporaryDirectory() as directory:
   output=Path(directory)/'progress.json'
   result=run(cs,lambda c:record(int(c['id'])),environment={},budget={'max_trials':12,'wall_s':10,'compile_s':10,'npu_s':10,'host_bytes':1000,'llm_calls':0},output=output,baseline='1')
   self.assertIsNotNone(result['profile']);self.assertTrue(list((output.parent/'profiles').glob('*.json')))
   self.assertTrue(any(h['parameter_changes'] for h in result['history']))
