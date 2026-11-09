"""Bounded JSON acceptance summary from receipts; raw traces are never printed."""
import argparse
import json
from pathlib import Path
from fxbex.execution_fxb import read_execution_plan


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',default='/root/fxbx_tclmachine_test');p.add_argument('--out',required=True)
    a=p.parse_args();root=Path(a.root);rows=[];edfs=set();failures=[]
    for directory in ('execution-owner-v2','batched-execution-owner','embedding-execution-owner'):
        source=root/directory;receipt=source/'summary.json'
        if not receipt.exists():failures.append({'phase':directory,'status':'missing_receipt'});continue
        results=json.loads(receipt.read_text())
        for result in results:
            if result['status']!='passed':failures.append(result);continue
            name=result.get('case',result.get('model'))
            plan=read_execution_plan(source/(name+'.fxb'))
            edfs.update(k['edf_sha256'] for k in plan['kernels'].values())
            trace=source/(name+'-trace.json');events=json.loads(trace.read_text())['traceEvents']
            steps={e['name'] for e in events if e.get('name','').startswith('execution_plan::')}
            observed={e['name'].split('::Task::',1)[1] for e in events if '::Task::execution_plan::' in e.get('name','')}
            cpu=sum(e.get('name')=='run_by_cpu' for e in events)
            unknown=steps-observed
            if unknown or cpu:failures.append({'case':name,'unconfirmed_steps':sorted(unknown),'cpu_routes':cpu})
            rows.append({'case':name,'package':str(source/(name+'.fxb')),'status':result['status'],
                         'steps':len(steps),'npu_confirmed_steps':len(steps&observed),
                         'unknown_steps':len(unknown),'cpu_model_routes':cpu,'trace':str(trace)})
    summary={'schema':1,'scope':'small generic native FXB plans; not whole-model acceptance',
             'status':'passed' if not failures else 'incomplete','cases':rows,'unique_edfs':len(edfs),
             'npu_confirmed_steps':sum(r['npu_confirmed_steps'] for r in rows),
             'unknown_steps':sum(r['unknown_steps'] for r in rows),'failures':failures}
    Path(a.out).write_text(json.dumps(summary,indent=2));print(json.dumps({k:v for k,v in summary.items() if k!='cases'}))


if __name__=='__main__':main()
