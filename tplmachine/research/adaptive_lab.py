"""Explicit opt-in composition: progressive racing + candidate-local fault domains."""
import argparse,json,time
from pathlib import Path
from tplmachine.io import read_json,write_json,file_digest
from .adaptive_race import exact_key,race,_verified
from .fault_domains import FaultScope,FaultDomains,PersistentWorker


class ProtectedEvaluator:
    def __init__(self,context,callback,domains,options=None):
        self.context,self.callback,self.domains=context,callback,domains
        self.options=options or {}
        self.phases={}

    def __call__(self,stage,candidate,state,remaining_s):
        prerequisite={'compile':state.get('stages',{}).get('compile'),
                      'incumbent_compile':state.get('incumbent',{}).get('compile'),
                      'options':self.options}
        # Timings/deadlines/history are deliberately outside the stable failure key.
        for name in ('compile','incumbent_compile'):
            value=prerequisite[name]
            if isinstance(value,dict):prerequisite[name]={k:v for k,v in value.items() if k not in ('charged_s','cost_s','attempts','cache_hit')}
        scope=FaultScope(self.context['environment'],candidate['source'],self.context['contract'],candidate['id'],stage,prerequisite)
        payload={'stage':stage,'candidate':candidate,'state':state,'context':self.context,'remaining_s':remaining_s,'options':self.options}
        started=time.monotonic()
        r=self.domains.run(scope,self.callback,payload,timeout_s=remaining_s,incumbent=state.get('incumbent'))
        row=self.phases.setdefault(stage,{'calls':0,'wall_s':0.,'failed':0})
        row['calls']+=1;row['wall_s']+=time.monotonic()-started;row['failed']+=r.get('status')=='failed'
        return r


def sanitize_compile_cache(cache):
    """Missing/corrupt local artifacts cannot pin the race to an unusable cache hit."""
    invalid=[]
    for key,record in cache.items():
        compiled=record.get('stages',{}).get('compile',{})
        if compiled.get('artifact_path'):
            path=Path(compiled['artifact_path'])
            if not path.is_file() or file_digest(path)!=compiled.get('artifact_sha256'):
                record['stages'].pop('compile',None);invalid.append(key)
    return invalid


def run_graph(graph,callback,worker,cache,budget_s,domains=None):
    started=time.monotonic();context=graph['context'];base=graph['baseline']
    evaluator=ProtectedEvaluator(context,callback,domains if domains is not None else FaultDomains(runner=worker),graph.get('options'))
    key=exact_key(context,base);state={'key':key,'stages':{}};incumbent={'candidate':base,'key':key}
    def pending(reason,receipt=None):
        return {'status':'pending','reason':reason,'receipt':receipt,'retained_baseline':base,'runtime_promotion':False,'phase_times':evaluator.phases}
    # Even an unchanged baseline needs fresh execution/numerical evidence for this race.
    for stage in ('legality','compile','gate'):
        remaining=budget_s-(time.monotonic()-started)
        if remaining<=0:return pending('baseline_budget_exhausted')
        cached=cache.get(key,{}).get('stages',{}).get(stage)
        r=cached if stage in ('legality','compile') and cached else evaluator(stage,base,state,remaining)
        state['stages'][stage]=r
        if r.get('status')!='passed':return pending('baseline_unverified',r)
        if stage!='gate':cache.setdefault(key,{'key':key,'stages':{}})['stages'][stage]=r
    if not _verified(state['stages']['gate'],key):return pending('fresh_baseline_evidence_required')
    incumbent.update(compile=state['stages']['compile'],gate=state['stages']['gate'])
    baseline_prepare_s=time.monotonic()-started
    result=race(graph['candidates'],incumbent,context,evaluator,budget_s=max(0,budget_s-(time.monotonic()-started)),cache=cache)
    result.pop('cache',None);result.update(status='proposal',baseline_prepare_s=baseline_prepare_s,phase_times=evaluator.phases)
    return result


def run(spec,output,*,cache=None):
    """One reusable serial worker; native candidate crashes cannot kill the coordinator."""
    output=Path(output);output.mkdir(parents=True,exist_ok=False);cache={} if cache is None else cache
    invalid=sanitize_compile_cache(cache);results=[]
    with PersistentWorker() as worker:
        domains=FaultDomains(runner=worker)
        for index,graph in enumerate(spec['graphs']):
            try:result=run_graph(graph,spec['callback'],worker,cache,float(spec.get('budget_s_per_graph',60)),domains)
            except Exception as exc:result={'status':'failed','reason':type(exc).__name__+': '+str(exc)[:400],'runtime_promotion':False}
            finally:worker.close()  # Keep SDK/NPU residency only within one graph race.
            result['graph_id']=graph.get('id','graph-'+str(index)) if isinstance(graph,dict) else 'graph-'+str(index);results.append(result)
            write_json(output/'progress.json',{'completed':len(results),'results':results,'runtime_promotion':False})
    summary={'schema':'tclmachine.adaptive-lab.v1','results':results,'invalidated_compile_keys':invalid,
             'runtime_promotion':False,'production_integration':False,
             'scope':'experimental candidate recommendations; no full-model speedup or calibrated-confidence claim'}
    phases={}
    for result in results:
        for name,row in result.get('phase_times',{}).items():phases[name]=phases.get(name,0)+row['wall_s']
    summary['bottlenecks']=[{'stage':k,'wall_s':v,'scope':'child work including SDK startup; not kernel latency'} for k,v in sorted(phases.items(),key=lambda x:-x[1])]
    write_json(output/'result.json',summary);write_json(output/'compile-cache.json',cache);return summary


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--spec',required=True);p.add_argument('--output',required=True);p.add_argument('--cache');a=p.parse_args()
    r=run(read_json(a.spec),a.output,cache=read_json(a.cache) if a.cache else None)
    print(json.dumps({'output':a.output,'statuses':[x['status'] for x in r['results']],'runtime_promotion':False}))
if __name__=='__main__':main()
