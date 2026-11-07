"""Optional disposable-data root; reports, recipes and source stay with campaign."""
import hashlib,os
from pathlib import Path


def bulk_directory(owner,kind):
 root=os.environ.get('TPL_BULK_DATA_ROOT')
 if not root:return Path(owner)/kind
 owner=Path(owner).resolve();key=hashlib.sha256(str(owner).encode()).hexdigest()[:16]
 return Path(root).resolve()/kind/key

def compiler_cache():
 explicit=os.environ.get('TPL_COMPILER_CACHE')
 if explicit:return explicit
 root=os.environ.get('TPL_BULK_DATA_ROOT')
 return str(Path(root).resolve()/'compiler_cache/shared') if root else None

def replay_directory(owner):
 source=Path(owner)/'replay'
 if not os.environ.get('TPL_BULK_DATA_ROOT'):return source
 target=bulk_directory(owner,'replay')
 if source.is_symlink():
  if source.resolve()!=target.resolve():raise ValueError('unexpected replay cache alias')
 elif not source.exists():
  target.mkdir(parents=True,exist_ok=True);source.parent.mkdir(parents=True,exist_ok=True);source.symlink_to(target,target_is_directory=True)
 return source
