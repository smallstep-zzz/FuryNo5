import unittest,tempfile
from pathlib import Path
from dataclasses import replace
from tplmachine.research.collection_policy import POLICY,statistics_for,select_plans,StopControl
from tplmachine.research.rules import SchedulePlan
from tplmachine.io import write_json

class CollectionPolicyTests(unittest.TestCase):
 def test_weighted_mean_not_mean_of_means(self):
  s=statistics_for([{'elapsed_ns':100,'execution_count':1},{'elapsed_ns':900,'execution_count':9}])
  self.assertEqual(s['duration_mean_ns'],100);self.assertEqual(s['main_execution_count'],10)
  s=statistics_for([{'elapsed_ns':100,'execution_count':1},{'elapsed_ns':1800,'execution_count':9}])
  self.assertEqual(s['duration_mean_ns'],190)
 def test_candidate_sampling_reproducible_and_baseline(self):
  plans=[SchedulePlan(),SchedulePlan(split=2),SchedulePlan(split=4),SchedulePlan(separate_bias=True),SchedulePlan(flatten=True)]
  a,report=select_plans(plans,3,'q');b,_=select_plans(plans,3,'q')
  self.assertEqual(a,b);self.assertEqual(a[0],0);self.assertEqual(len(a),3);self.assertEqual(len(report['space']),5)
  self.assertNotIn('source_op_count',report['reason'])
 def test_stop_check_is_cached_machine_side(self):
  with tempfile.TemporaryDirectory() as tmp:
   c=StopControl(tmp,interval=0);self.assertFalse(c());write_json(Path(tmp)/'STOP.json',{'stop':True});self.assertTrue(c())
 def test_policy_is_collection_only_30_blocks(self):
  self.assertEqual(POLICY['blocks_min'],30);self.assertEqual(POLICY['blocks_max'],60);self.assertEqual(POLICY['pilot'],5)

class FixtureTests(unittest.TestCase):
 def test_cas_dedup_and_cache_independent_values(self):
  import torch
  from tplmachine.research.fixtures import store_tensor,save_fixture,load_fixture
  with tempfile.TemporaryDirectory() as tmp:
   root=Path(tmp);v=torch.arange(12,dtype=torch.bfloat16).reshape(3,4).t()
   a=store_tensor(v,root);b=store_tensor(v.clone(),root);self.assertEqual(a,b)
   path=root/'fixture.pt';save_fixture([v],torch.tensor(3.),path,root)
   data=load_fixture(path);torch.testing.assert_close(data['args'][0],v)
   self.assertEqual(data['args'][0].stride(),v.stride());self.assertEqual(data['reference'].item(),3.)
 def test_bad_cache_owner_refused(self):
  from tplmachine.research.collection_cache import ModelCache
  with tempfile.TemporaryDirectory() as tmp:
   root=Path(tmp);base=root/'model_cache';base.mkdir();(base/'unrelated').touch()
   with self.assertRaises(ValueError):ModelCache(root)
 def test_cache_cleanup_rejects_unexpected_targets(self):
  from unittest.mock import patch
  from tplmachine.research.collection_cache import ModelCache
  with tempfile.TemporaryDirectory() as tmp:
   c=ModelCache(tmp)
   with patch('tplmachine.research.collection_cache.subprocess.check_output',return_value='dataset/something\n'),patch('tplmachine.research.collection_cache.shutil.disk_usage',return_value=type('Disk',(),{'total':100,'used':95,'free':5})()):
    with self.assertRaises(ValueError):c.cleanup('test')

class Conv1dTests(unittest.TestCase):
 def test_public_conv1d_plans_preserve_cpu_semantics(self):
  import torch
  from tplmachine.research.rules import propose,build
  from tplmachine.research.features import extract
  for groups in (1,4):
   x=torch.randn(1,4,13);w=torch.randn(8,4//groups,3);bias=torch.randn(8)
   y=torch.nn.functional.conv1d(x,w,bias,padding=1,groups=groups)
   c={'family':'conv1d','attributes':{'in_channels':4,'out_channels':8,'kernel_size':[3],'stride':[1],'padding':[1],'dilation':[1],'groups':groups,'bias':True},
   'inputs':[{'shape':list(v.shape),'dtype':'float32','stride':list(v.stride())} for v in (x,w,bias)],'outputs':[{'shape':list(y.shape),'dtype':'float32'}]}
   for p in propose(c):
    torch.testing.assert_close(build(c,p)(x,w,bias),y)
    self.assertGreater(extract(c,p)['useful_flops'],0)

class SessionTests(unittest.TestCase):
 def test_rechecks_preserve_executable_and_do_not_inflate_candidates(self):
  import sys,types,time,json
  from unittest.mock import patch
  from tplmachine.research.session_recheck import recheck
  with tempfile.TemporaryDirectory() as tmp:
   root=Path(tmp);rows=[]
   for i in range(2):
    p=root/'primary'/str(i);p.mkdir(parents=True);(p/'source').mkdir();(p/'replay').mkdir();(p/'replay/cache').write_text('immutable')
    for name in ['candidate.runnable','graph.json','source_graph.py','compiler_input_graph.py']:(p/name).write_text('same program')
    write_json(p/'prepare.json',{'candidate_id':str(i),'output':str(p),'input_binding_sha256':'binding'})
    rows.append({'candidate_id':str(i),'query_id':'q','duration_ns':100+i,'source_path':str(p/'source'),'expected_environment':{},'input_binding_sha256':'binding'})
   fake=types.ModuleType('fxbex.settings');fake.lock_path=lambda:root/'npu.lock'
   with patch.dict(sys.modules,{'fxbex.settings':fake}),patch('tplmachine.research.session_recheck.device_batch',return_value={'records':[]}):
    recheck(root,'model',rows,{'deadline_unix':time.time()+300,'measurement_policy':POLICY},lambda:False)
   results=list((root/'dataset/rechecks').glob('model/*/session-*/result.json'));self.assertEqual(len(results),2)
   self.assertTrue(all(json.loads(p.read_text())['new_candidates']==0 for p in results))
   target=next((root/'dataset/rechecks/model').glob('*/session-2/0/candidate.runnable'))
   self.assertEqual(target.stat().st_ino,(root/'primary/0/candidate.runnable').stat().st_ino)

class ExtractorTests(unittest.TestCase):
 def test_real_forward_sampling_without_network_or_training(self):
  import torch
  from unittest.mock import patch
  from tplmachine.research.model_rotation import extract
  from tplmachine.io import read_json
  class Config:
   vocab_size=32
   def to_dict(self):return {'vocab_size':32}
  class Tiny(torch.nn.Module):
   def __init__(self):
    super().__init__();self.config=Config();self.embedding=torch.nn.Embedding(32,8)
    self.mlp=torch.nn.Sequential(torch.nn.Linear(8,16),torch.nn.GELU(),torch.nn.Linear(16,8));self.norm=torch.nn.LayerNorm(8)
   def forward(self,input_ids,attention_mask):return self.norm(self.mlp(self.embedding(input_ids)))
  item={'repo':'test/tiny','loader':'text','split':'train','structure':'encoder','revision':'fixed','license':'mit'}
  with tempfile.TemporaryDirectory() as tmp,patch('tplmachine.research.model_rotation.load_model',return_value=Tiny()),patch('importlib.metadata.version',return_value='test'):
   out=extract(item,tmp,Path(tmp)/'cache',limit=24)
   rows=read_json(out/'fixtures.json');summary=read_json(out/'extraction.json')
   self.assertGreater(len(rows),2);self.assertEqual(summary['failures'],0)
   self.assertEqual({r['contract']['inputs'][0]['dtype'] for r in rows},{'float32','bfloat16'})
   self.assertTrue((out/'module_hierarchy.json').exists())

class CacheSymlinkTests(unittest.TestCase):
 def test_symlink_rejected_before_external_permissions_change(self):
  import stat
  from tplmachine.research.collection_cache import ModelCache
  with tempfile.TemporaryDirectory() as tmp:
   root=Path(tmp);external=root/'external';external.mkdir();external.chmod(0o755)
   campaign=root/'campaign';campaign.mkdir();(campaign/'model_cache').symlink_to(external,target_is_directory=True)
   before=stat.S_IMODE(external.stat().st_mode)
   with self.assertRaises(ValueError):ModelCache(campaign)
   self.assertEqual(stat.S_IMODE(external.stat().st_mode),before)
