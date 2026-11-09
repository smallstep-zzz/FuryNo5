"""Bounded, serial hardware comparison driven by librarian model configurations."""
import argparse,json,os,re,subprocess,sys,time
from pathlib import Path
from ..io import read_json,write_json,digest,file_digest
from .jobs import wait_process


def candidates(wave,limit):
    from ..region_families import admit_shape
    cases=[];seen=set()
    wave=Path(wave)
    waves=[wave]+sorted((p for p in wave.parent.iterdir() if p.is_dir() and p!=wave),key=lambda p:int(p.name) if p.name.isdigit() else -1,reverse=True)[:30]
    for p in [p for w in waves for p in sorted(w.glob('models/*/cpu/prepared_probe.json'))]:
        try:row=read_json(p);source=Path(row['source_config']['path']);cfg=read_json(source)
        except (OSError,ValueError,KeyError):continue
        sizes=re.findall(r'(?:^|[-_/])(\d+(?:\.\d+)?)b(?:[-_/]|$)',row['model'],re.I)
        if any(float(size)>20 for size in sizes):continue
        c=cfg.get('text_config',cfg)
        h,n=c.get('hidden_size'),c.get('intermediate_size');heads=c.get('num_attention_heads');d=c.get('head_dim')
        if not d and isinstance(h,int) and isinstance(heads,int) and heads>0:d=h//heads
        proposals=[]
        if isinstance(d,int) and 0<d<=256:proposals.extend([('attention_qkv',[1,16,d]),('attention_qkv',[1,64,d])])
        if c.get('hidden_act',c.get('hidden_activation'))=='silu' and isinstance(h,int) and isinstance(n,int):proposals.append(('residual_gated_mlp',[1,h,n]))
        if 'layer_norm_eps' in c and isinstance(h,int):proposals.append(('residual_layer_norm',[1,h,h]))
        for family,shape in proposals:
            key=(family,tuple(shape))
            if key in seen:continue
            try:admit_shape(family,shape)
            except ValueError:continue
            seen.add(key);cases.append({'family':family,'shape':shape,'model':row['model'],'config_sha256':file_digest(source)})
    # Round-robin families; a common attention signature cannot hide MLP failures.
    ordered=[]
    while cases:
        for family in list(dict.fromkeys(c['family'] for c in cases)):
            i=next(i for i,c in enumerate(cases) if c['family']==family);ordered.append(cases.pop(i))
    return ordered[:limit]


def command(argv,folder,timeout=240):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True);started=time.monotonic()
    with (folder/'worker.log').open('w') as log:
        p=subprocess.Popen([sys.executable,*argv],stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        try:code=wait_process(p,timeout)
        except TimeoutError:
            import signal
            os.killpg(p.pid,signal.SIGKILL);p.wait();code=124
    return {'returncode':code,'wall_s':time.monotonic()-started}


def run(wave,service,output,limit=6):
    from .adaptive_sdk import make_spec,source_identity
    from .portfolio_binding import observed_environment
    root=Path(output);root.mkdir(parents=True,exist_ok=False);rows=[]
    for i,case in enumerate(candidates(wave,limit)):
        folder=root/str(i);folder.mkdir();write_json(folder/'case.json',case)
        try:
            spec=make_spec(case['family'],case['shape'],folder/'artifacts',service,budget_s=120)
            write_json(folder/'spec.json',spec)
            steps={}
            steps['fixed']=command(['-m','tplmachine.research.region_race','--family',case['family'],'--shape',*map(str,case['shape']),'--output',str(folder/'fixed'),'--isolated'],folder/'fixed-job')
            for name in ('cold','cached'):
                args=['-m','tplmachine','adaptive-optimize','--spec',str(folder/'spec.json'),'--output',str(folder/name)]
                if name=='cached':args+=['--cache',str(folder/'cold/compile-cache.json')]
                steps[name]=command(args,folder/(name+'-job'))
            fixed=read_json(folder/'fixed/result.json')
            trials=[read_json(folder/n/'result.json')['results'][0] for n in ('cold','cached')]
            base=fixed.get('baseline');best=fixed.get('selected');means=fixed.get('mean_ns',{})
            selections=[t.get('winner',{}).get('candidate',{}).get('id') for t in trials]
            ratios=[means[s]/means[best] for s in selections] if best in means and all(s in means for s in selections) else []
            quality=bool(ratios) and max(ratios)<=1.03
            gates=all(t.get('winner',{}).get('gate',{}).get('npu_verified') is True for t in trials)
            faster=steps['cached']['wall_s']<steps['fixed']['wall_s']*.8
            row=dict(case,status='hold',worst_selected_ratio=max(ratios) if ratios else None,steps=steps,selections=selections,fixed_selected=best,selection_quality=quality,fresh_gates=gates,cached_turnaround_gain=faster,source=source_identity('official'),environment=observed_environment('frontier-paired-v1'))
            from .optimization_goals import decide,safety_verified
            safety=safety_verified(os.environ.get('TCL_OPTIMIZER_SAFETY_EVIDENCE','/nonexistent'))
            row['decision']=decide(row,safety)
            row['status']='adopt' if row['decision']['eligible'] else 'hold'
            if row['status']=='adopt':
                code="import sys,json; from tplmachine.research.adaptive_sdk import run_region; run_region(sys.argv[1],json.loads(sys.argv[2]),sys.argv[3],sys.argv[4],sys.argv[5])"
                delivery=command(['-c',code,case['family'],json.dumps(case['shape']),str(folder/'integrated'),str(service),str(folder/'integration-cache')],folder/'integration-job')
                if delivery['returncode']==0:
                    delivery['binding']=command(['-m','tplmachine.research.portfolio_binding','--measurement',str(folder/'integrated'),'--output',str(folder/'bound-runtime')],folder/'binding-job',120)
                row['integration']=delivery
                if delivery['returncode'] or delivery.get('binding',{}).get('returncode',1):row['status']='hold'
        except Exception as exc:row=dict(case,status='hold',error=type(exc).__name__+': '+str(exc)[:500])
        rows.append(row);write_json(root/'progress.json',{'completed':len(rows),'cases':rows})
    other=[]
    for case in (0,1):
        folder=root/('closed-mlp-'+str(case))
        step=command(['-m','tplmachine.research.portfolio_mlp','--case',str(case),'--output',str(folder)],root/('closed-mlp-job-'+str(case)),300)
        row={'method':'existing joint/split Torch/TCL portfolio','case':case,**step}
        if (folder/'result.json').is_file():
            r=read_json(folder/'result.json');row.update(status=r['status'],selected=r.get('selected'),reduction=r.get('reduction_vs_split_deferred'),shape=r.get('shape'))
        else:row['status']='hold'
        other.append(row)
    result={'schema':'tclmachine.adaptive-validation.v1','cases':rows,'other_optimizations':other,'scope':'HF-config-derived stateless regions, not whole-model inference','llm_calls':0}
    write_json(root/'result.json',result);return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--wave',required=True);p.add_argument('--service',required=True);p.add_argument('--output',required=True);p.add_argument('--limit',type=int,default=6);a=p.parse_args()
    if not 1<=a.limit<=12:p.error('limit must be 1..12')
    r=run(a.wave,a.service,a.output,a.limit);print(json.dumps({'counts':{s:sum(c['status']==s for c in r['cases']) for s in ('adopt','hold')},'output':a.output}))
if __name__=='__main__':main()
