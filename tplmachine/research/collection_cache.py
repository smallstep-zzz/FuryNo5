"""Owned campaign-only HF/Xet lifecycle; no shared caches, tokens or datasets deleted."""
import fcntl,os,shutil,subprocess,time,json
from pathlib import Path
from contextlib import contextmanager
from ..io import read_json,write_json,InputError


def append(path,row):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
 with path.open('a') as stream:stream.write(json.dumps(row)+'\n');stream.flush();os.fsync(stream.fileno())

class ModelCache:
 def __init__(self,root):
  self.root=Path(root).resolve();self.base=self.root/'model_cache';self.hub=self.base/'hub';self.xet=self.base/'xet';self.marker=self.base/'OWNER.json'
  for p in (self.base,self.hub,self.xet,self.marker):
   if p.is_symlink():raise InputError('model cache symlink refused before mutation')
  self.base.mkdir(parents=True,exist_ok=True)
  expected={'owner':'TPLMachine collection-only','campaign':str(self.root)}
  if self.marker.exists():
   if read_json(self.marker)!=expected:raise InputError('model cache ownership differs')
  elif any(self.base.iterdir()):raise InputError('unowned nonempty cache; refuse adoption')
  else:write_json(self.marker,expected)
  for p in (self.base,self.hub,self.xet,self.marker):
   if p.is_symlink():raise InputError('model cache symlink refused')
  self.base.chmod(0o700);self.hub.mkdir(exist_ok=True);self.xet.mkdir(exist_ok=True)
 def environment(self):
  return {'HF_HUB_CACHE':str(self.hub),'HF_XET_CACHE':str(self.xet),'HF_XET_CHUNK_CACHE_SIZE_BYTES':'0',
          'HF_XET_SHARD_CACHE_SIZE_LIMIT':str(64*1024**2),'HF_HUB_DISABLE_PROGRESS_BARS':'1'}
 @contextmanager
 def lock(self):
  path=self.base/'lifecycle.lock'
  if path.is_symlink():raise InputError('cache lock symlink refused')
  with path.open('a') as stream:
   fcntl.flock(stream,fcntl.LOCK_EX);yield stream.fileno()
 def preflight(self):
  for args,required in [(['hf','cache','rm','--help'],['--cache-dir','--yes']),(['hf','cache','ls','--help'],['--cache-dir','--filter','--quiet'])]:
   out=subprocess.check_output(args,text=True,timeout=30)
   if any(flag not in out for flag in required):raise InputError('installed hf CLI lacks required safe cache options')
 def cleanup(self,reason):
  try:return self._cleanup(reason)
  except Exception as exc:
   append(self.root/'reports/cache_cleanup.jsonl',{'time':time.time(),'status':'cleanup_failed','reason':reason,'error':str(exc)[:1000],'hub':str(self.hub),'next_download_allowed':False});raise
 def _cleanup(self,reason):
  if read_json(self.marker).get('campaign')!=str(self.root):raise InputError('cache ownership changed')
  for p in (self.base,self.hub,self.xet):
   if p.is_symlink() or not p.resolve().is_relative_to(self.root):raise InputError('cache escaped owned campaign')
  started=time.monotonic();before=shutil.disk_usage(self.base).free
  listed=subprocess.check_output(['hf','cache','ls','--cache-dir',str(self.hub),'--filter','type=model','-q'],text=True,timeout=60)
  targets=[line.strip() for line in listed.splitlines() if line.strip()]
  if any(not t.startswith('model/') for t in targets):raise InputError('unexpected hf cache target; refuse removal')
  for start in range(0,len(targets),32):
   subprocess.run(['hf','cache','rm','--cache-dir',str(self.hub),'--yes',*targets[start:start+32]],check=True,stdout=subprocess.DEVNULL,timeout=120)
  left=subprocess.check_output(['hf','cache','ls','--cache-dir',str(self.hub),'--filter','type=model','-q'],text=True,timeout=60)
  if left.strip():raise InputError('cleanup_failed: models remain; no next download')
  leftovers=[str(p) for folder in self.hub.glob('models--*') for p in folder.rglob('*') if p.is_file()]
  if leftovers:raise InputError('cleanup_failed: untracked/incomplete model files remain; no next download: '+str(leftovers[:3]))
  # Called only under lifecycle lock, after the extraction reader process exited.
  shutil.rmtree(self.xet);self.xet.mkdir()
  append(self.root/'reports/cache_cleanup.jsonl',{'time':time.time(),'reason':reason,'targets':targets,'hub':str(self.hub),'xet':str(self.xet),
    'readers_exited':True,'wall_s':time.monotonic()-started,'free_before_bytes':before,'free_after_bytes':shutil.disk_usage(self.base).free,'untracked_model_snapshots':[p.name for p in self.hub.glob('models--*')]})
