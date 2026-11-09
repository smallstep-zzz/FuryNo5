"""Catalog-driven intake only; no model-name-dependent compilation or runtime."""
import argparse,json,time
from pathlib import Path
from hf_librarian import Catalog,Librarian

def main():
 p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--after-job');p.add_argument('models',nargs='+');a=p.parse_args()
 root=Path(a.out);root.mkdir(parents=True,exist_ok=False)
 if a.after_job:
  from tplmachine.research.jobs import wait
  wait(a.after_job)
 started=time.monotonic();rows=[]
 with Librarian(Catalog(),max_concurrent=2) as library:
  futures=[(name,library.request_async(model_id=name,profile='weights')) for name in a.models]
  for name,future in futures:
   try:rows.append({'model':name,'status':'prepared','receipt':future.result()})
   except Exception as exc:rows.append({'model':name,'status':'failed','error':str(exc)[:1000]})
   (root/'results.json').write_text(json.dumps({'models':rows,'seconds':time.monotonic()-started},indent=2))
 print(json.dumps(rows))
if __name__=='__main__':main()
