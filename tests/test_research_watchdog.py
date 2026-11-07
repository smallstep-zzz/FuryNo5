import json,signal,tempfile,unittest
from pathlib import Path
from unittest.mock import patch,MagicMock
from tplmachine.io import write_json
from tplmachine.research.watchdog import cpu_budget,memory_budget,device_batch,device_health

class WatchdogTests(unittest.TestCase):
 def test_user_requested_compiler_limits_respect_worker_affinity(self):
  for cores in (1,8,30,80,128):
   b=cpu_budget(cores)
   self.assertEqual(b['compile_workers'],min(4,max(1,cores//2)))
   self.assertEqual(b['compile_threads'],5)
  self.assertEqual(cpu_budget(128)['cpu_total'],115)
 def test_memory_respects_container_limit(self):
  data={'/proc/meminfo':'MemTotal: 16777216 kB\nMemAvailable: 12582912 kB\n','/sys/fs/cgroup/memory.max':str(8*1024**3),'/sys/fs/cgroup/memory.current':str(6*1024**3)}
  with patch.object(Path,'read_text',lambda p:data[str(p)]),patch.object(Path,'exists',return_value=True):
   b=memory_budget()
  self.assertEqual(b['effective_limit_bytes'],8*1024**3)
  self.assertEqual(b['available_bytes'],2*1024**3)
 def test_health_rejects_mapped_pid(self):
  def run(args,**kw):
   return MagicMock(stdout='123 npu2' if args[1]=='ps' else json.dumps([{'device':'npu2','liveness':'alive'}]))
  with patch('tplmachine.research.watchdog.subprocess.run',side_effect=run):
   self.assertFalse(device_health(123)['safe_to_admit_next'])
   self.assertTrue(device_health(456)['safe_to_admit_next'])
 def test_crashing_batch_isolated_then_next_candidate_passes(self):
  with tempfile.TemporaryDirectory() as tmp:
   root=Path(tmp);path=root/'batches'/'test.json';metas=[]
   for name in ('bad','good'):
    out=root/'prepared'/name;out.mkdir(parents=True)
    metas.append({'candidate_id':name,'query_id':name,'output':str(out)})
   write_json(path,{'artifacts':metas,'expected_environment':{}})
   def observe(command,log,**kw):
    p=Path(command[-1]);a=json.loads(p.read_text())['artifacts'];ok=len(a)==1 and a[0]['candidate_id']=='good'
    if ok:write_json(p.with_suffix('.result.json'),{'records':[{'status':'measured','candidate_id':'good'}]})
    return {'pid':42,'returncode':0 if ok else -11,'status':'passed' if ok else 'crashed','signal':None if ok else 'SIGSEGV','command':command,'log':str(log)}
   with (root/'lock').open('a') as fd,patch('tplmachine.research.watchdog.observe',side_effect=observe),patch('tplmachine.research.watchdog.device_health',return_value={'safe_to_admit_next':True}):
    result=device_batch(path,fd,{})
   self.assertEqual([r['status'] for r in result['records']],['crashed','measured'])
   self.assertEqual(len((root/'worker_failures.jsonl').read_text().splitlines()),2)
   self.assertEqual(json.loads((root/'prepared/bad/failure.json').read_text())['signal'],'SIGSEGV')
 def test_unhealthy_device_stops_queue(self):
  with tempfile.TemporaryDirectory() as tmp:
   root=Path(tmp);path=root/'batches/test.json';write_json(path,{'artifacts':[{'candidate_id':'x'}]})
   with (root/'lock').open('a') as fd,patch('tplmachine.research.watchdog.observe',return_value={'pid':1,'returncode':-11}),patch('tplmachine.research.watchdog.device_health',return_value={'safe_to_admit_next':False}):
    with self.assertRaisesRegex(ValueError,'unhealthy'):device_batch(path,fd,{})

if __name__=='__main__':unittest.main()

class StorageTests(unittest.TestCase):
 def test_quota_excludes_symlinks_and_refuses_admission(self):
  from tplmachine.research.storage import usage,admit
  with tempfile.TemporaryDirectory() as tmp:
   root=Path(tmp)/'data';root.mkdir();(root/'fixture').write_bytes(b'abc');(root/'alias').symlink_to(root/'fixture')
   self.assertEqual(usage(root)['logical_file_bytes'],3)
   with patch('tplmachine.research.storage.LIMIT_BYTES',10),patch('tplmachine.research.storage.RESERVE_BYTES',2),patch('tplmachine.research.storage.subprocess.check_output',side_effect=OSError('test exact scanner fallback')):
    self.assertEqual(admit(root,5)['limit_bytes'],10)
    with self.assertRaises(ValueError):admit(root,6)
