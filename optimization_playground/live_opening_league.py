"""Concrete RNGD opening league: prepared stateless gated-MLP blocks.

Registered executable opening: BF16 gated_mlp only. Other families fail closed.
Repeated blocks share a tactic gene; ablations can override one instance.
No hypothetical speedup or replay value can promote a live plan.
"""
import argparse
from collections import defaultdict
from dataclasses import asdict
import math
from pathlib import Path
import statistics
import time

from tplmachine.io import read_json,write_json,digest,InputError,file_digest
from tplmachine.research.rules import SchedulePlan


def bracket_upper(values):
    if len(values)<8:return float('inf')
    logs=[math.log(v) for v in values]
    return math.exp(statistics.fmean(logs)+2.576*statistics.stdev(logs)/math.sqrt(len(logs)))


def compatible(metas):
    if not metas:raise InputError('no prepared opening implementations')
    scopes={digest({k:m['workload'][k] for k in ('contract','fixture_sha256','model')}) for m in metas}
    if len(scopes)!=1:raise InputError('different weights/contracts cannot share an executable opening')
    contract=metas[0]['workload']['contract']
    if contract['family']!='gated_mlp':raise InputError('no executable adapter registered for this opening family')
    if contract.get('state')!='stateless':raise InputError('stateful opening is not supported')
    if contract['inputs'][0]['dtype']!='bfloat16':raise InputError('live league currently requires BF16')


def choose_winner(baseline, ratios):
    """The unchanged compiler path remains a competing plan."""
    choices=[(statistics.fmean(values), plan) for plan,values in ratios.items() if values]
    if not choices:return baseline
    score,plan=min(choices)
    return plan if score<1 else baseline


def plan_beam(orders, blocks=2, width=8):
    """Each expert supplies an ordered opening repertoire, not all layer products."""
    if not 1<=blocks<=8 or width<1:raise InputError('bounded composition requires1..8 blocks and positive width')
    pools=defaultdict(list)
    for expert,order in orders.items():
        for candidate in order:
            pools[expert].append(tuple([candidate]*blocks))
    result=[];seen=set()
    while len(result)<width:
        changed=False
        for expert in pools:
            while pools[expert] and pools[expert][0] in seen:pools[expert].pop(0)
            if pools[expert]:
                plan=pools[expert].pop(0);result.append((expert,plan));seen.add(plan);changed=True
            if len(result)>=width:break
        if not changed:break
    return result


class MlpNpuBackend:
    """Fully bound public SDK adapter; no CPU inference replacement."""
    def __init__(self,metas,rows,environment):
        compatible(metas)
        from tplmachine.torch_backend import setup
        from tplmachine.research.selection import select_measured_plan
        self.torch,self.ft=setup();self.environment=environment
        self.metas={m['candidate_id']:m for m in metas};self.decisions={}
        for candidate,meta in self.metas.items():
            row=next(r for r in rows if r['candidate_id']==candidate)
            self.decisions[candidate]=select_measured_plan([meta],[row],environment,baseline_id=candidate)
        self.workload=metas[0]['workload'];self.contract=self.workload['contract']
        self.instances={};self.input=None;self.reference=None

    def prepare(self,plans):
        if not plans or not plans[0] or any(len(p)!=len(plans[0]) for p in plans):
            raise InputError('compositions must have the same positive depth')
        if any(c not in self.metas for p in plans for c in p):raise InputError('unsealed candidate in composition')
        from tplmachine.research.fixtures import load_fixture
        from tplmachine.research.l2_rules import runtime_args,oracle
        from tplmachine.research.selected_runtime import prepare_selected
        args=tuple(load_fixture(self.workload['fixture'])['args'])
        packed_args={candidate:runtime_args(self.contract,SchedulePlan(**self.metas[candidate]['plan']),args)
                     for candidate in {c for plan in plans for c in plan}}
        logical=sum(t.numel()*t.element_size() for packed in packed_args.values() for t in packed[1:])
        if logical>64*1024**2:raise InputError('opening experiment logical residency budget exceeded')
        self.input=args[0].to('furiosa:0');self.reference=args[0]
        count=len(plans[0])
        for _ in range(count):self.reference=oracle(self.contract,(self.reference,*args[1:]))[0]
        # One shared runtime/weight binding per tactic, not per graph occurrence.
        for candidate in sorted({c for plan in plans for c in plan}):
            meta=self.metas[candidate]
            packed=packed_args[candidate]
            weights=tuple(t.to('furiosa:0') for t in packed[1:])
            self.instances[candidate]=(prepare_selected(self.decisions[candidate],meta,self.environment),weights)
        self.ft.current_stream(self.torch.device('furiosa:0')).synchronize()
        return logical

    def call(self,plan):
        x=self.input
        for candidate in plan:
            runtime,weights=self.instances[candidate];x=runtime(x,*weights)
        return x

    def audit(self,plan,root):
        from tplmachine.research.l2_rules import compare
        root=Path(root);root.mkdir(parents=True,exist_ok=False)
        attempts=[]
        for attempt in range(3):
            x=self.input;audits=[]
            for index,candidate in enumerate(plan):
                runtime,weights=self.instances[candidate]
                x,audit=runtime.profile_call(x,*weights,trace_dir=root/str(attempt)/str(index))
                audits.append(audit)
            numerical=compare(x,self.reference,self.contract['precision'])
            report={'numerical':numerical,'stages':audits,'attempt':attempt}
            attempts.append({'numerical':numerical,'trace_statuses':[a['status'] for a in audits]})
            write_json(root/'audit.json',{'attempts':attempts,'outside_timing':True})
            # Retry absent trace evidence only; never cherry-pick numerical/CPU failures.
            if not numerical['passed'] or any(a['status']=='cpu_model_route_observed' for a in audits):break
            if all(a['status']=='npu_trace_observed' for a in audits):return report
        raise InputError('composition rejected: '+str(attempts[-1]))

    def block(self,plan,repeats=32):
        start=time.perf_counter_ns()
        for _ in range(repeats):self.call(plan)
        return (time.perf_counter_ns()-start)/repeats

    def close(self):
        for runtime,_ in self.instances.values():runtime.close()
        self.instances.clear();self.input=None


def execute(retained,models,output):
    from .methods import extraction,learned,nearest
    from .data import features
    from tplmachine.research.backend import scope
    from fxbex.settings import npu_lock
    root=Path(output);root.mkdir(parents=True,exist_ok=False);retained=Path(retained)
    metas=[read_json(p) for p in (retained/'prepared').glob('*/prepare.json')]
    compatible(metas)
    environment=read_json(retained/'expected_environment.json')
    if scope(environment['measurement_protocol_version'])!=environment:raise InputError('prepared SDK environment no longer matches')
    measurements=[read_json(p) for p in (retained/'prepared').glob('*/measurement.json')]
    contract=metas[0]['workload']['contract'];lookup={digest(m['plan']):m['candidate_id'] for m in metas}
    visible=[{'candidate':digest(m['plan']),'group':digest(contract),'contract':contract,'plan':m['plan'],
              'features':features(contract,m['plan']),'environment':digest(environment)} for m in metas]
    basemeta=next(m for m in metas if m['plan']==asdict(SchedulePlan()))
    base=tuple([basemeta['candidate_id']]*2)
    methods={'structural':(extraction,{}),'learned':(learned,read_json(Path(models)/'learned.json')),
             'transfer':(nearest,read_json(Path(models)/'nearest.json'))}
    orders={name:[lookup[c] for c in method.rank(visible,model,len(visible))] for name,(method,model) in methods.items()}
    orders['anti_fusion']=[m['candidate_id'] for m in sorted(metas,key=lambda m:(not m['plan']['partitioned'],m['candidate_id']))]
    plans=plan_beam(orders);old=tuple([lookup[extraction.rank(visible,{},2)[1]]]*2)
    backend=MlpNpuBackend(metas,measurements,environment)
    audits={};ratios=defaultdict(list);elapsed=time.monotonic()
    with npu_lock(),backend.torch.inference_mode():
        try:
            logical=backend.prepare([base,old]+[p for _,p in plans])
            active=[p for _,p in plans if p!=base]
            rejected=[]
            for plan in dict.fromkeys([base,old]+active):
                try:audits[digest(plan)]=backend.audit(plan,root/'traces'/digest(plan)[:12])
                except InputError as exc:
                    if plan in (base,old):raise
                    rejected.append({'plan':plan,'reason':str(exc)[:1000]})
                    active.remove(plan)
                    continue
                for _ in range(10):backend.call(plan)
            # All CPU preparation is over; performance windows contain only resident calls.
            for rounds in (3,9,21):
                for block in range(rounds):
                    order=active if block%2 else list(reversed(active))
                    for plan in order:
                        before=backend.block(base);value=backend.block(plan);after=backend.block(base)
                        ratios[plan].append(value/math.sqrt(before*after))
                active=sorted(active,key=lambda p:statistics.fmean(ratios[p]))[:max(1,math.ceil(len(active)/2))]
            winner=choose_winner(base,{p:ratios[p] for p in active})
            # Counterfactual overrides isolate each repeated opening's contribution.
            ablations=[winner[:i]+(base[i],)+winner[i+1:] for i in range(len(winner))]
            credit=[]
            for plan in ablations:
                if plan==winner:continue
                if digest(plan) not in audits:
                    try:audits[digest(plan)]=backend.audit(plan,root/'traces'/digest(plan)[:12])
                    except InputError as exc:
                        rejected.append({'plan':plan,'reason':str(exc)[:1000]});continue
                for _ in range(10):backend.call(plan)
                samples=[]
                for i in range(8):
                    first,second=(winner,plan) if i%2 else (plan,winner)
                    values={first:backend.block(first),second:backend.block(second)}
                    samples.append(values[winner]/values[plan])
                credit.append({'removed_plan':plan,'contextual_ratio':statistics.fmean(samples),'scope':'whole-composition ablation, not additive per-layer credit'})
            # A beneficial ablation may itself enter the final race. No additive timing assumption.
            improved=[c for c in credit if c['contextual_ratio']>1]
            if improved:winner=tuple(max(improved,key=lambda c:c['contextual_ratio'])['removed_plan'])
            # Fresh paired comparison against the previous best, never the search samples.
            paired=[];old_ns=[];new_ns=[];baseline_ns=[]
            for i in range(30):
                first,second=(old,winner) if i%2 else (winner,old)
                timings={first:backend.block(first),second:backend.block(second)}
                # Identical plans deliberately remain equal; timing noise is not a gain.
                a=timings[old];b=timings[winner];old_ns.append(a);new_ns.append(b);paired.append(b/a)
                baseline_ns.append(timings[base] if base in timings else backend.block(base))
            same=old==winner
            gain=1-statistics.fmean(new_ns)/statistics.fmean(old_ns)
            result={'status':'passed','scope':'complete two-block stateless BF16 gated MLP',
                'executable_openings':['gated_mlp'],'unsupported_families':'no registered executable adapter; not validated',
                'experiment_source_sha256':file_digest(Path(__file__)),
                'confirmed_compositions':len(audits),
                'trace_confirmed_graph_invocations':sum(len(stage['links']) for a in audits.values() for stage in a['stages']),
                'cpu_model_routes':sum(link['cpu_routes'] for a in audits.values() for stage in a['stages'] for link in stage['links']),
                'unknown_graphs':sum(link['coverage']['unknown_graphs'] for a in audits.values() for stage in a['stages'] for link in stage['links']),
                'experts':list(orders),'candidate_plans':len(plans),'winner':winner,'previous_best':old,
                'same_implementation':same,'previous_mean_ns':statistics.fmean(old_ns),
                'league_mean_ns':statistics.fmean(new_ns),'latency_reduction':gain,'baseline_mean_ns':statistics.fmean(baseline_ns),
                'reduction_from_unmodified':1-statistics.fmean(new_ns)/statistics.fmean(baseline_ns),
                'fresh_paired_blocks':30,'calls_per_timing_block':32,
                'timing_scope':'resident completed two-block calls; excludes preparation, trace and lock wait',
                'statistical_note':'log-ratio upper bound is a screening heuristic, not a formal sequential confidence guarantee',
                'heuristic_upper_ratio':bracket_upper(paired),'counterfactual_credit':credit,
                'logical_weight_bytes':logical,'audits':audits,'rejected_plans':rejected,'wall_s':time.monotonic()-elapsed,
                'adopt':not same and bracket_upper(paired)<=.95,'runtime_promotion':False,
                'full_original_proposal_validated':False,
                'remaining_scope':'heterogeneous whole-model adapters and stateful openings are explicitly unsupported'}
        finally:backend.close()
    write_json(root/'result.json',result);return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('retained','models','output'):p.add_argument('--'+key,required=True)
    p.add_argument('--background-job');p.add_argument('--background-state');a=p.parse_args()
    if bool(a.background_job)!=bool(a.background_state):p.error('supply both background paths')
    if Path(a.output).exists():p.error('preserve previous output; choose a fresh directory')
    try:
        if a.background_job:
            from .runtime import owned_window
            with owned_window(a.background_job,a.background_state):r=execute(a.retained,a.models,a.output)
        else:r=execute(a.retained,a.models,a.output)
        print({k:v for k,v in r.items() if k not in ('audits','counterfactual_credit')});return 0
    except Exception as exc:
        write_json(Path(a.output)/'failure.json',{'status':'failed','error':type(exc).__name__,'message':str(exc)[:2000]});raise

if __name__=='__main__':raise SystemExit(main())
