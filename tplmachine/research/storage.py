"""Conservative private-data admission; retain raw evidence, never follow model symlinks."""
import os,json,shutil
from pathlib import Path
from ..io import InputError

LIMIT_BYTES=30_000_000_000
RESERVE_BYTES=2*1024**3

def physical_guard(path,additional_bytes=0):
 policies=json.loads(os.environ.get('TPL_DISK_GUARDS','{}'));rows=[]
 target=Path(path).resolve()
 while not target.exists():target=target.parent
 device=target.stat().st_dev
 for location,reserve in policies.items():
  base=Path(location);disk=shutil.disk_usage(base);incoming=additional_bytes if base.stat().st_dev==device else 0
  row={'path':location,'free_bytes':disk.free,'reserve_bytes':int(reserve),'incoming_bytes':incoming};rows.append(row)
  if disk.free<int(reserve)+incoming:raise InputError('Physical disk reserve reached: '+json.dumps(row))
 return rows

def usage(path):
 path=Path(path).resolve();configured=os.environ.get('TPL_DATA_ROOT')
 root=Path(configured).resolve() if configured else next((p for p in [path,*path.parents] if p.name=='data'),path)
 total=0;files=0
 roots=[root]+[Path(p).resolve() for p in os.environ.get('TPL_EXTRA_DATA_ROOTS','').split(os.pathsep) if p]
 visited=set()
 for base in roots:
  for folder,dirs,names in os.walk(base,followlinks=False):
   dirs[:]=[d for d in dirs if not (Path(folder)/d).is_symlink()]
   for name in names:
    p=Path(folder)/name
    try:
     if not p.is_symlink():
      st=p.stat();key=(st.st_dev,st.st_ino)
      if key not in visited:visited.add(key);total+=st.st_size;files+=1
    except FileNotFoundError:pass
 return {'root':str(root),'logical_file_bytes':total,'files':files,'limit_bytes':int(os.environ.get('TPL_DATA_LIMIT_BYTES',LIMIT_BYTES)),'reserve_bytes':RESERVE_BYTES}

def admit(path,additional_bytes=0):
 physical_guard(path,additional_bytes)
 report=usage(path)
 if report['logical_file_bytes']+additional_bytes+RESERVE_BYTES>report['limit_bytes']:
  raise InputError('Private-data admission limit reached; preserve raw data and stop new work')
 return report
