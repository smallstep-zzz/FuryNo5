"""CPU control-flow fixtures only; mocked labels are not NPU evidence."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from tplmachine.io import read_json
from tplmachine.workflow import optimize

class Workflow(unittest.TestCase):
 def test_model_workload_target_registry_and_runner_are_connected(self):
  with tempfile.TemporaryDirectory() as d:
   root=Path(d);spec={'family':'gemm','shapes':[[2,8,8]],'chunks':[8],'registry':str(root/'registry.json')}
   environment={'backend':'torch_runnable','packages':{'furiosa-tcc':'test'},'devices':[{'uuid':'fixture'}],
                'implementation_sha256':'a'*64,'measurement_scope':'fixture_only'}
   from tplmachine.evidence import coverage
   (root/'source').mkdir();(root/'trace.json').write_text('{}')
   from tplmachine.io import file_digest
   label={'environment':dict(environment,family='gemm'),'samples_ns':[10000]*5,'compiler_calls':0,'completion_confirmed':True,
          'coverage':{'expected_invocations':1,'observed_task_uid_groups':1,'unknown_graphs':0},
          'source_path':str(root/'source'),'proof_files':{'trace.json':file_digest(root/'trace.json')},'source':'hardware','duration_ns':10000,'numerical_passed':True,'npu_tasks':1,'cpu_routes':0,'unknown_graphs':0,
          'contract':{'unit':'ns','clock_domain':'host_monotonic','end_bound':'exact','completion_confirmed':True,'profiling_enabled':False}}
   with patch('tplmachine.workflow.environment',return_value=environment),patch('tplmachine.workflow.ProcessRunner',return_value=lambda c:label):
    result=optimize(spec,root/'run',dict(max_trials=1,wall_s=5,compile_s=5,npu_s=5,host_bytes=1024**2,llm_calls=0))
   analysis=read_json(root/'run/analysis.json')
   self.assertFalse(analysis['fha_required']);self.assertTrue(analysis['model_id']);self.assertTrue(analysis['workloads']);self.assertTrue(analysis['target_id'])
   self.assertEqual(len(read_json(root/'registry.json')),1);self.assertFalse(result['deployable'])
