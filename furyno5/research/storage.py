"""Conservative private-data admission; retain raw evidence, never follow model symlinks."""
import os,json,shutil,subprocess,sys
from pathlib import Path
from ..io import InputError

LIMIT_BYTES=30_000_000_000
RESERVE_BYTES=2*1024**3

def split_budgets(totals):
 if 'TPL_PROJECT_DATA_LIMIT_BYTES' not in os.environ:return None
 cache=Path(os.environ.get('TPL_CACHE_ROOT','/root/.cache')).resolve()
 result={'cache':{'used_bytes':0,'limit_bytes':int(os.environ['TPL_DATA_LIMIT_BYTES'])},
         'project':{'used_bytes':0,'limit_bytes':int(os.environ['TPL_PROJECT_DATA_LIMIT_BYTES'])}}
 for base,size in totals:
  key='cache' if Path(base).resolve().is_relative_to(cache) else 'project'
  result[key]['used_bytes']+=size
 return result


def enforce_limits(report,path,additional_bytes):
 budgets=report.get('budgets')
 if budgets:
  cache=Path(os.environ.get('TPL_CACHE_ROOT','/root/.cache')).resolve()
  target='cache' if Path(os.environ.get('TPL_BULK_DATA_ROOT',str(path))).resolve().is_relative_to(cache) else 'project'
  for key,row in budgets.items():
   incoming=additional_bytes if key==target else 0
   if row['used_bytes']+incoming+RESERVE_BYTES>row['limit_bytes']:
    raise InputError(key+' data admission limit reached; preserve data and stop new work')
 elif report['logical_file_bytes']+additional_bytes+RESERVE_BYTES>report['limit_bytes']:
  raise InputError('Private-data admission limit reached; preserve raw data and stop new work')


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
 visited=set();totals=[]
 for base in roots:
  before=total
  for folder,dirs,names in os.walk(base,followlinks=False):
   dirs[:]=[d for d in dirs if not (Path(folder)/d).is_symlink()]
   for name in names:
    p=Path(folder)/name
    try:
     if not p.is_symlink():
      st=p.stat();key=(st.st_dev,st.st_ino)
      if key not in visited:visited.add(key);total+=st.st_size;files+=1
    except FileNotFoundError:pass
  totals.append((base,total-before))
 return {'budgets':split_budgets(totals),'root':str(root),'logical_file_bytes':total,'files':files,'limit_bytes':int(os.environ.get('TPL_DATA_LIMIT_BYTES',LIMIT_BYTES)),'reserve_bytes':RESERVE_BYTES}

def admit(path,additional_bytes=0):
 physical_guard(os.environ.get('TPL_BULK_DATA_ROOT',str(path)),additional_bytes)
 report=None
 if sys.platform=='linux':
  p=Path(path).resolve();configured=os.environ.get('TPL_DATA_ROOT');root=Path(configured).resolve() if configured else next((v for v in [p,*p.parents] if v.name=='data'),p)
  roots=[root]+[Path(v).resolve() for v in os.environ.get('TPL_EXTRA_DATA_ROOTS','').split(os.pathsep) if v]
  try:
   out=subprocess.check_output(['du','-sb','--',*[str(v) for v in roots]],text=True,stderr=subprocess.DEVNULL,timeout=30)
   totals=[(base,int(row.split('\t',1)[0])) for base,row in zip(roots,out.splitlines())]
   if len(totals)!=len(roots):raise ValueError('incomplete disk accounting')
   total=sum(size for _,size in totals)
   report={'budgets':split_budgets(totals),'root':str(root),'logical_file_bytes':total,'files':None,'limit_bytes':int(os.environ.get('TPL_DATA_LIMIT_BYTES',LIMIT_BYTES)),'reserve_bytes':RESERVE_BYTES,'accounting':'conservative GNU du bound; includes directory/symlink metadata, hardlinks counted once'}
  except (OSError,subprocess.SubprocessError,ValueError):pass
 if report is None:report=usage(path)
 enforce_limits(report,path,additional_bytes)
 return report
