"""Detached five-minute disk/data-cap watch; writes owned stop flags, never deletes."""
import argparse,time,threading
from pathlib import Path
from ..io import write_json
from .storage import physical_guard,usage


def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('root');p.add_argument('--stop-root',action='append',required=True);p.add_argument('--job',action='append',required=True);a=p.parse_args();root=Path(a.root);root.mkdir(parents=True,exist_ok=True);until=time.time()+16*3600
 while time.time()<until:
  try:
   disks=physical_guard(root);data=usage(root)
   if data['logical_file_bytes']+data['reserve_bytes']>data['limit_bytes']:raise RuntimeError('Global private-data cap reached')
   write_json(root/'resource_watch.json',{'time':time.time(),'status':'within_limits','disks':disks,'data':data,'interval_s':300})
  except Exception as exc:
   reason={'stop':True,'reason':'resource_watch: '+str(exc)[:1000],'time':time.time()}
   for path in a.stop_root:write_json(Path(path)/'STOP.json',reason)
   write_json(root/'resource_watch.json',dict(reason,status='stop_requested'));return 2
  if all((Path(job)/'result.json').exists() for job in a.job):return 0
  threading.Event().wait(300)
 return 0

if __name__=='__main__':raise SystemExit(main())
