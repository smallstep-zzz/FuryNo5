"""NPU-free official whole-MLP TCL cost screen; no ns conversion or promotion."""
import argparse
from pathlib import Path
import time
from tplmachine.io import read_json,write_json,InputError,file_digest


def run(retained,output,cache):
    import furiosa.tcl as tcl
    from .official_mlp_kernels import baseline,packed
    from .live_opening_league import compatible
    from tplmachine.cost_provider import CostEstimator
    from fxbex.settings import npu_lock
    metas=[read_json(p) for p in (Path(retained)/'prepared').glob('*/prepare.json')]
    compatible(metas)
    root=Path(output);root.mkdir(parents=True,exist_ok=False)
    a=metas[0]['workload']['contract']['attributes'];m,h,n=a['rows'],a['hidden'],a['intermediate']
    provider=CostEstimator(cache);rows=[];started=time.monotonic()
    # This lock prevents CPU estimator work from contaminating our NPU timing window.
    # It does not allocate or execute an NPU program.
    with npu_lock():
        for name,kernel in (('baseline',baseline),('packed',packed)):
            try:
                shape={'M':m,'H':h,'N':n}
                if name=='packed':shape['NN']=2*n
                source=tcl.specialize_kernel(kernel,shape).dsl
                path=root/(name+'.tc');path.write_text(source)
                begin=time.monotonic()
                result=provider.evaluate(path,operator='gated_mlp',dtype='bfloat16')
                rows.append({'candidate':name,'source_sha256':file_digest(path),
                             'evaluation_wall_s':time.monotonic()-begin,**result})
            except Exception as exc:
                rows.append({'candidate':name,'estimated_cycles':None,'value_origin':'unknown',
                             'error':type(exc).__name__+': '+str(exc)[:1200]})
    valid=[r for r in rows if r.get('value_origin')=='official_estimator']
    report={'status':'estimated' if len(valid)==2 else 'partial_or_failed',
        'scope':'single whole gated-MLP TCL expression; not previous Torch artifact or two-block request',
        'shape':{'rows':m,'hidden':h,'intermediate':n},'dtype':'bfloat16',
        'tool':provider.tool,'results':rows,'wall_s':time.monotonic()-started,
        'npu_calls':0,'hardware_measured':False,'numerical_validated':False,
        'runtime_promotion':False,'unit':'cycles',
        'unsupported_candidates':'partitioned and split variants are not estimated by summing partial costs',
        'limitation':'official cost excludes Python dispatch and host launch overhead; no conversion to request latency'}
    if len(valid)==2:
        values={r['candidate']:r['estimated_cycles'] for r in valid}
        report['estimated_packed_cycle_reduction']=1-values['packed']/values['baseline']
    write_json(root/'result.json',report)
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('retained','output','cache'):p.add_argument('--'+name,required=True)
    a=p.parse_args();r=run(a.retained,a.output,a.cache)
    print({k:v for k,v in r.items() if k!='tool'})
    raise SystemExit(0 if r['status']=='estimated' else 2)
