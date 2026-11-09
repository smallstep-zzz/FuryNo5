"""Paired warmed request timing for identical baseline and fused tiny graphs."""
import json,os,statistics,sys,time
from pathlib import Path
import torch
from fxbx import GraphFXB

os.environ.pop('FXBX_TRACE_STEPS',None)

def main():
    root=Path(sys.argv[1]);after=sys.argv[2]
    from tplmachine.research.jobs import wait
    assert wait(after)['status']=='completed'
    torch.set_num_threads(1);torch.manual_seed(93)
    x=torch.randn(4,8,dtype=torch.bfloat16);weights={}
    for name,width in [('mlp',12),('cell',12),('reused',8)]:
        a=torch.nn.Linear(8,width);b=torch.nn.Linear(width,8)
        weights[name]={'a.weight':a.weight.detach().bfloat16(),'a.bias':a.bias.detach().bfloat16(),
                       'b.weight':b.weight.detach().bfloat16(),'b.bias':b.bias.detach().bfloat16()}
    result=[]
    for name in ('mlp','reused'):
        trials={'baseline':[],'fused':[]};outputs={}
        for variant in ('baseline','fused','baseline','fused'):
            directory='execution-owner-v2' if variant=='baseline' else 'execution-owner-fused'
            with GraphFXB(root/directory/(name+'.fxb'),weights=weights[name]) as runtime:
                for _ in range(10):runtime.predict((x,))
                samples=[]
                for _ in range(100):
                    start=time.perf_counter();actual,=runtime.predict((x,));samples.append(time.perf_counter()-start)
                trials[variant].append(statistics.median(samples));outputs[variant]=actual
        torch.testing.assert_close(outputs['baseline'],outputs['fused'],atol=.02,rtol=.02)
        baseline=statistics.median(trials['baseline']);fused=statistics.median(trials['fused'])
        result.append({'case':name,'baseline_median_s':baseline,'fused_median_s':fused,'speedup':baseline/fused,
                       'paired_trial_medians_s':trials,'calls_per_trial':100,'warmup_calls':10,
                       'timing_scope':'warmed host H2D/dispatch/sync/D2H, excluding load/compiler/CPU reference/trace'})
    (root/'fusion-comparison.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)

if __name__=='__main__':main()
