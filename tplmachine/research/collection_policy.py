"""Versioned collection-only policy, weighted block statistics and unbiased plan sampling."""
import math,random,statistics,time,os
from pathlib import Path
from dataclasses import asdict
from ..io import digest,read_json

POLICY={'protocol_version':'resident-single-request-mean-v3-b30','warmup_min':10,'warmup_max':50,'pilot':5,
 'blocks_min':30,'blocks_max':60,'extend_blocks':10,'target_block_ns':20_000_000,'repeat_max':1024,
 'candidate_timed_budget_s':120,'relative_error_target':.03,'drift_threshold':.10,'seed':1937,
 'precision':{'atol':.02,'rtol':.02},'stopping_diagnostics':'heuristics; no guaranteed confidence coverage'}


def statistics_for(blocks):
 count=sum(b['execution_count'] for b in blocks);elapsed=sum(b['elapsed_ns'] for b in blocks)
 means=[b['elapsed_ns']/b['execution_count'] for b in blocks];mean=elapsed/count
 median=statistics.median(means);std=statistics.stdev(means) if len(means)>1 else 0
 mad=statistics.median(abs(v-median) for v in means);half=max(1,len(means)//2)
 drift=abs(statistics.fmean(means[-half:])-statistics.fmean(means[:half]))/mean
 ordered=sorted(means)
 return {'duration_mean_ns':mean,'duration_median_ns':median,'duration_std_ns':std,'duration_mad_ns':mad,
 'block_mean_cv':std/mean,'relative_mean_error_estimate':std/math.sqrt(len(means))/mean,'relative_half_drift':drift,
 'block_mean_quantiles_ns':{str(q):ordered[min(len(ordered)-1,int((len(ordered)-1)*q))] for q in (.05,.5,.95)},
 'main_execution_count':count,'block_count':len(blocks),'quantile_scope':'block means, not per-call latency'}


def select_plans(plans,limit,query_id,seed=1937):
 """Baseline + round-robin rule-family strata with seeded within-stratum sampling."""
 if limit<1:raise ValueError('candidate limit must be positive')
 rng=random.Random(str(seed)+query_id);groups={}
 for i,p in enumerate(plans[1:],1):
  keys=tuple(k for k,v in asdict(p).items() if v not in (False,1) or (k!='split' and bool(v)))
  groups.setdefault(keys,[]).append(i)
 for values in groups.values():rng.shuffle(values)
 keys=list(groups);rng.shuffle(keys);chosen=[0]
 while len(chosen)<min(limit,len(plans)):
  for key in keys:
   if groups[key]:chosen.append(groups[key].pop())
   if len(chosen)>=min(limit,len(plans)):break
 selected=set(chosen)
 return chosen,{'version':'baseline-stratified-seeded-v1','seed':seed,'baseline_index':0,
 'space':[{'index':i,'plan':asdict(p),'selected':i in selected,'selection_probability':None} for i,p in enumerate(plans)],
 'reason':'round-robin active-transform strata; seeded uniform within stratum, no latency/op-count sorting'}

class StopControl:
 def __init__(self,root,interval=300):self.path=Path(os.environ.get('TPL_COLLECTION_STOP_FILE',str(Path(root)/'STOP.json')));self.interval=interval;self.next=0;self.stopped=False
 def __call__(self):
  if self.stopped:return True
  if time.monotonic()<self.next:return False
  self.next=time.monotonic()+self.interval
  if self.path.exists():self.stopped=read_json(self.path).get('stop') is True
  return self.stopped
