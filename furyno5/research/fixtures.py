"""Content-addressed tensors outside model download caches; legacy fixture compatibility."""
import hashlib,os,tempfile
from functools import lru_cache
from pathlib import Path
from ..io import digest,file_digest,InputError

@lru_cache(maxsize=1024)
def stored_digest(path,device,inode,size,mtime,ctime):
 return file_digest(path)

def tensor_digest(value):
 import torch
 h=hashlib.sha256();h.update(str((str(value.dtype),list(value.shape),list(value.stride()))).encode());h.update(value.contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
 return h.hexdigest()

def atomic_save(value,path,*,immutable=False):
 import torch
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
 fd,name=tempfile.mkstemp(prefix='.tensor-',dir=path.parent)
 try:
  with os.fdopen(fd,'wb') as stream:torch.save(value,stream)
  if immutable:
   try:os.link(name,path)
   except FileExistsError:pass
  else:os.replace(name,path)
 finally:
  if os.path.exists(name):os.unlink(name)

def store_tensor(tensor,root):
 import torch
 value=tensor.detach().cpu().clone(memory_format=torch.preserve_format);identity=tensor_digest(value)
 from .bulk_paths import bulk_directory
 path=bulk_directory(root,'tensors')/identity[:2]/(identity+'.pt');path.parent.mkdir(parents=True,exist_ok=True)
 if path.is_symlink():raise InputError('fixture tensor path is a symlink')
 if not path.exists():atomic_save(value,path,immutable=True)
 stat=path.stat();sha=stored_digest(str(path.resolve()),stat.st_dev,stat.st_ino,stat.st_size,stat.st_mtime_ns,stat.st_ctime_ns)
 return {'path':str(path.resolve()),'sha256':sha,'content_sha256':identity}

def save_fixture(values,reference,path,root,extras=None):
 atomic_save({'args_refs':[store_tensor(v,root) for v in values],'reference_ref':store_tensor(reference,root),'extra_refs':{k:store_tensor(v,root) for k,v in (extras or {}).items()}},path)

def load_fixture(path):
 import torch
 data=torch.load(path,map_location='cpu',weights_only=True)
 if 'args_refs' not in data:return data
 def load(ref):
  p=Path(ref['path'])
  if p.is_symlink() or file_digest(p)!=ref['sha256']:raise InputError('fixture tensor integrity failure')
  value=torch.load(p,map_location='cpu',weights_only=True)
  if ref.get('content_sha256') and tensor_digest(value)!=ref['content_sha256']:raise InputError('fixture tensor content integrity failure')
  return value
 return {'args':[load(v) for v in data['args_refs']],'reference':load(data['reference_ref']),'extras':{k:load(v) for k,v in data.get('extra_refs',{}).items()}}
