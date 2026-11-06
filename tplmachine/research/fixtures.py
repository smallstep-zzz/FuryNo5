"""Content-addressed tensors outside model download caches; legacy fixture compatibility."""
import hashlib
from pathlib import Path
from ..io import digest,file_digest,InputError

def store_tensor(tensor,root):
 import torch
 value=tensor.detach().cpu().clone(memory_format=torch.preserve_format)
 h=hashlib.sha256();h.update(str((str(value.dtype),list(value.shape),list(value.stride()))).encode());h.update(value.contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
 path=Path(root)/'tensors'/h.hexdigest()[:2]/(h.hexdigest()+'.pt');path.parent.mkdir(parents=True,exist_ok=True)
 if not path.exists():torch.save(value,path)
 return {'path':str(path.resolve()),'sha256':file_digest(path)}

def save_fixture(values,reference,path,root,extras=None):
 import torch
 torch.save({'args_refs':[store_tensor(v,root) for v in values],'reference_ref':store_tensor(reference,root),'extra_refs':{k:store_tensor(v,root) for k,v in (extras or {}).items()}},path)

def load_fixture(path):
 import torch
 data=torch.load(path,map_location='cpu',weights_only=True)
 if 'args_refs' not in data:return data
 def load(ref):
  p=Path(ref['path'])
  if p.is_symlink() or file_digest(p)!=ref['sha256']:raise InputError('fixture tensor integrity failure')
  return torch.load(p,map_location='cpu',weights_only=True)
 return {'args':[load(v) for v in data['args_refs']],'reference':load(data['reference_ref']),'extras':{k:load(v) for k,v in data.get('extra_refs',{}).items()}}
