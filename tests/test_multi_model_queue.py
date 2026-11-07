import json
import tempfile
import threading
import time
import unittest
from collections import deque
from pathlib import Path
from unittest.mock import patch
from tplmachine.research import pipeline
from tplmachine.research.multi_model_queue import preparation_wave


class SharedModelQueueTests(unittest.TestCase):
    def test_preparation_memory_backpressure(self):
        with tempfile.TemporaryDirectory() as temp:
            todo=deque([{'repo':'unit/a','expected_download_bytes':32*1024**2},
                        {'repo':'unit/b','expected_download_bytes':32*1024**2}])
            with patch('tplmachine.research.multi_model_queue.memory_budget',return_value={
                    'available_bytes':2*1024**3,'reserve_bytes':1024**3}):
                wave=preparation_wave(todo,temp)
            self.assertEqual(len(wave),1)
            self.assertEqual(len(todo),1)

    def exercise(self,stop_after_first=False):
        try:
            import fxbex.settings
        except ImportError:self.skipTest('optional FXBEX unavailable')
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);destinations={m:str(root/m) for m in ('A','B')}
            workloads=[{'model':m,'query_id':m} for m in ('A','B')]
            active=[0,0];mutex=threading.Lock();started=[];measured=[];stopped=[False]
            def jobs(workload,destination,*args):
                return [{'candidate_id':'same' if i==0 else workload['model']+str(i),
                         'output':str(Path(destination)/'prepared'/str(i)),
                         'plan':{},'workload':dict(workload,contract={'family':'test_only'})}
                        for i in range(20)]
            def compile_job(job):
                with mutex:
                    active[0]+=1;active[1]=max(active);started.append(job['workload']['model'])
                time.sleep(.005)
                Path(job['output'],'candidate.runnable').write_bytes(b'test-only')
                with mutex:active[0]-=1
                return dict(job,compile_pid=0,artifact_sha256=job['candidate_id'],
                            input_binding_sha256='identical-binding',features={'artifact_bytes':9})
            def device(path,*args,**kwargs):
                self.assertEqual(active[0],0)
                self.assertEqual(len(started),40)
                artifacts=json.loads(Path(path).read_text())['artifacts']
                self.assertEqual(len(artifacts),1)
                meta=artifacts[0];measured.append(meta['workload']['model'])
                if stop_after_first:stopped[0]=True
                # No invented measurement labels. Exercise failure attribution too.
                return {'records':[{'status':'failed','candidate_id':meta['candidate_id']}]}
            with patch.object(pipeline,'scope',return_value={}), \
                 patch.object(pipeline,'candidate_jobs',side_effect=jobs), \
                 patch.object(pipeline,'cpu_budget',return_value={'compile_workers':4,'compile_threads':5,'torch_threads':1}), \
                 patch.object(pipeline,'memory_budget',return_value={'available_bytes':2**40,'reserve_bytes':0,'per_compile_worker_bytes':1}), \
                 patch.object(pipeline,'compile_isolated',side_effect=compile_job), \
                 patch.object(pipeline,'device_batch',side_effect=device), \
                 patch.object(pipeline.subprocess,'check_output',return_value=''), \
                 patch('tplmachine.research.storage.admit',return_value={}), \
                 patch('fxbex.settings.lock_path',return_value=root/'npu.lock'):
                accepted,failed=pipeline.run_queries(workloads,root/'shared',{
                    'model_roots':destinations,'prepared_queue_jobs':40,'device_batch_jobs':1,
                    'prepared_queue_bytes':1024},stop=lambda:stopped[0])
            self.assertFalse(accepted)
            self.assertEqual(set(started[:8]),{'A','B'})
            self.assertLessEqual(active[1],4)
            results=[json.loads((Path(d)/'pilot-result.json').read_text()) for d in destinations.values()]
            self.assertEqual(sum(r['remaining'] for r in results),39 if stop_after_first else 0)
            self.assertEqual(len(failed),1 if stop_after_first else 40)
            if not stop_after_first:
                self.assertEqual(measured.count('A'),20)
                self.assertEqual(measured.count('B'),20)
                self.assertTrue(all(r['model']==m for m,d in destinations.items()
                                    for r in json.loads((Path(d)/'pilot-result.json').read_text())['failures']))
            accounts=[json.loads(p.read_text()) for p in (root/'shared/batches').glob('*.accounting.json')]
            self.assertEqual(sum(a['compile_window_s']>0 for a in accounts),1)

    def test_shared_compile_pool_and_no_cross_model_artifact_collapse(self):
        self.exercise()

    def test_stop_preserves_both_models_pending_jobs(self):
        self.exercise(stop_after_first=True)
