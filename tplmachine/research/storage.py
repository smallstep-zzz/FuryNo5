"""Conservative private-data admission; retain raw evidence, never follow model symlinks."""
import os
from pathlib import Path
from ..io import InputError

LIMIT_BYTES=30_000_000_000
RESERVE_BYTES=2*1024**3

def usage(path):
 path=Path(path).resolve();configured=os.environ.get('TPL_DATA_ROOT')
 root=Path(configured).resolve() if configured else next((p for p in [path,*path.parents] if p.name=='data'),path)
 total=0;files=0
 for folder,dirs,names in os.walk(root,followlinks=False):
  dirs[:]=[d for d in dirs if not (Path(folder)/d).is_symlink()]
  for name in names:
   p=Path(folder)/name
   try:
    if not p.is_symlink():total+=p.stat().st_size;files+=1
   except FileNotFoundError:pass
 return {'root':str(root),'logical_file_bytes':total,'files':files,'limit_bytes':LIMIT_BYTES,'reserve_bytes':RESERVE_BYTES}

def admit(path,additional_bytes=0):
 report=usage(path)
 if report['logical_file_bytes']+additional_bytes+RESERVE_BYTES>LIMIT_BYTES:
  raise InputError('30 GB private-data admission limit reached; preserve raw data and stop new work')
 return report
