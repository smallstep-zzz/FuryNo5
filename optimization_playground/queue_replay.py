"""Event-chained CPU-only experiments; reuse data, never repeat NPU collection."""
import argparse
from pathlib import Path
import subprocess
import sys
import time
from tplmachine.io import write_json


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--after');p.add_argument('--input',required=True);p.add_argument('--data',required=True)
    p.add_argument('--models',required=True);p.add_argument('--report',required=True)
    a=p.parse_args();root=Path(a.report)
    if root.exists():p.error('preserve existing report; choose new output')
    root.mkdir(parents=True);started=time.monotonic();stage='wait'
    try:
        previous=None
        if a.after:
            from tplmachine.research.jobs import wait
            write_json(root/'phase.json',{'phase':'waiting_predecessor','job':a.after})
            previous=wait(a.after)
        commands=[('dataset',['prepare','--input',a.input,'--output',a.data]),
                  ('training',['train','--data',a.data,'--output',a.models]),
                  ('result',['compare','--data',a.data,'--models',a.models,'--output',str(root/'comparison.json')]),
                  ('diagnostic-summary',['diagnose','--input',a.input,'--comparison',str(root/'comparison.json'),'--output',str(root/'diagnostics.json')])]
        for stage,argv in commands:
            write_json(root/'phase.json',{'phase':stage})
            with (root/(stage+'.json')).open('w') as stream:
                subprocess.run([sys.executable,'-m','optimization_playground',*argv],stdout=stream,check=True)
        result={'status':'completed','wall_s':time.monotonic()-started,'report':str(root),
                'predecessor_status':previous.get('status') if previous else None,'runtime_promotion':False}
    except Exception as exc:
        result={'status':'failed','phase':stage,'error':str(exc)[:1000],'runtime_promotion':False}
    write_json(root/'phase.json',result);print(__import__('json').dumps(result),flush=True)
    return 0 if result['status']=='completed' else 1


if __name__=='__main__':raise SystemExit(main())
