"""CPU-only preparation and leased NPU batch worker; no LLM and no hidden CPU model fallback."""
import json,os,time,math,statistics,traceback,sys
from pathlib import Path
from dataclasses import asdict
from ..io import read_json,write_json,digest,file_digest,InputError
from .rules import SchedulePlan,propose,build
from .features import extract


def precision_options(contract,plan,route):
 strict=(any(v['dtype']=='float32' for v in contract['inputs']) or plan.decomposition
         or route=='public_fp32_normalization_decomposition_v1')
 return {'implicit_type_casting':False,'implicit_type_casting_all_activation':False} if strict else {}


def profile_graph(execute,root,profiler,max_attempts=3):
 from ..evidence import coverage
 import shutil
 root=Path(root);attempts=[]
 for attempt in range(max_attempts):
  path=root/f'attempt{attempt}_single_trace.json'
  with profiler(str(path)):actual=execute()
  events=read_json(path).get('traceEvents',[]);cov=coverage(events,1)
  cpu=sum(e.get('name')=='run_by_cpu' for e in events)
  attempts.append({'attempt':attempt,'coverage':cov,'cpu_routes':cpu})
  if cpu or not cov['unknown_graphs']:break
 shutil.copyfile(path,root/'trace.json')
 write_json(root/'trace_attempts.json',{'attempts':attempts,'outside_timing':True})
 return actual,events,cov


def scope(protocol=None):
 from ..torch_backend import environment
 result=environment();result.pop('family',None)
 result.update(measurement_scope='resident_inputs_to_completed_resident_outputs',measurement_protocol_version=protocol or 'legacy-mean-b7',
               source_closure={str(p.name):file_digest(p) for p in Path(__file__).parent.glob('*.py') if p.name in ('backend.py','rules.py','features.py','fixtures.py','collection_policy.py','l2_rules.py','l2_runtime.py','lowering.py','tcl_linear.py')},
               isolation='CPU_compile_and_training_idle_window',profiling_enabled=False)
 return result


def compile_job(job):
 os.environ['RAYON_NUM_THREADS']=str(job.get('threads',24))
 import torch
 import furiosa.torch as ft
 from ..export import normalize_metadata_assertions
 from ..contracts import graph_links
 from tplmachine.fxb_export.capture import capture
 os.environ['RAYON_NUM_THREADS']=str(job.get('threads',24));torch.set_num_threads(job.get('torch_threads',1))
 ft.set_fusion(8);ft.set_mesh_kind(ft.MeshKind.Single());ft.config.set_cpu_fallback(False)
 root=Path(job['output']);root.mkdir(parents=True,exist_ok=True)
 if (root/'prepare.json').exists():
  meta=read_json(root/'prepare.json')
  from .l2_runtime import verify
  if verify(meta):return meta
  raise InputError('prepared artifact hash changed; preserve failed evidence')
 start=time.monotonic();fixture=job['workload'];plan=SchedulePlan(**job['plan'])
 if file_digest(fixture['fixture'])!=fixture['fixture_sha256']:raise InputError('input fixture modified')
 data=__import__('tplmachine.research.fixtures',fromlist=['load_fixture']).load_fixture(fixture['fixture'])
 if fixture['contract']['family'] in ('gated_mlp','conv_bn_relu'):
  from .l2_runtime import compile_job as compile_l2
  return compile_l2(job,fixture,data,plan,root)
 args=tuple(data['args']);model=build(fixture['contract'],plan).eval()
 with torch.no_grad():reference=model(*args)
 if not torch.allclose(reference.float(),data['reference'].float(),atol=.02,rtol=.02):raise InputError('candidate CPU semantics failed immutable oracle')
 from .lowering import lower
 original,exported,route=lower(model,args,fixture['contract'],plan)
 (root/'source_graph.py').write_text(original.graph_module.code)
 checked=normalize_metadata_assertions(exported)
 (root/'compiler_input_graph.py').write_text(exported.graph_module.code)
 write_json(root/'graph.json',{'workload_contract':fixture['contract'],'transform_plan':asdict(plan),'nodes':[{'name':n.name,'op':n.op,'target':str(n.target),'inputs':[v.name for v in n.all_input_nodes],'tensor_meta':str(n.meta.get('val'))[:600]} for n in exported.graph.nodes], 'boundary':'explicit tensor inputs/constants; stateless result','source':fixture['source']})
 torch.export.save(original,root/'source_graph.pt2')
 import contextlib
 from .bulk_paths import compiler_cache,replay_directory
 cache_dir=compiler_cache()
 with (ft.config.context(cache_dir=cache_dir) if cache_dir else contextlib.nullcontext()),capture(replay_directory(root)):
  options=precision_options(fixture['contract'],plan,route)
  compiled=ft.compiler.compile(exported,ft.config.CompilerConfig(tactic_hint=ft.config.TacticHintConfig.ForVisionModel,**options))
 (root/'candidate.runnable').write_bytes(bytes(compiled.serialize()));(root/'source').mkdir(exist_ok=True)
 features=extract(fixture['contract'],plan);features.update(export_ir_op_count=sum(n.op=='call_function' for n in exported.graph.nodes),artifact_bytes=(root/'candidate.runnable').stat().st_size)
 meta={'schema':'tplmachine.prepared.v2','candidate_id':job['candidate_id'],'query_id':fixture['query_id'],'workload':fixture,'plan':asdict(plan),
       'features':features,'artifact_sha256':file_digest(root/'candidate.runnable'),'fixture_sha256':fixture['fixture_sha256'],
       'input_binding_sha256':digest({'fixture':fixture['fixture_sha256'],'inputs':fixture['contract']['inputs'],'outputs':fixture['contract']['outputs']}),
       'compiler_call_s':time.monotonic()-start,'compile_pid':os.getpid(),'output':str(root),'checked_metadata':checked,
       'cpu_oracle_passed':True,'npu_requested':False,'compiled_task_count':None,'compatibility_route':route,'compiler_options':options,
       'representation':fixture.get('representation',{'inputs':fixture['contract']['inputs'],'outputs':fixture['contract']['outputs']}),'graph_links':graph_links(exported,'rule-composition',file_digest(root/'candidate.runnable'))}
 write_json(root/'prepare.json',meta);return meta


def measure_batch(request_path):
 import torch
 import furiosa.torch as ft
 from furiosa.torch.profiler import Profiler
 from fxbex.replay import replay
 from fxbex.settings import npu_lock
 from ..evidence import coverage
 torch.set_num_threads(4);ft.set_fusion(8);ft.set_mesh_kind(ft.MeshKind.Single());ft.config.set_cpu_fallback(False)
 if ft.config.get_cpu_fallback():raise InputError('cannot disable CPU fallback')
 request=read_json(request_path);observed=scope(request['expected_environment'].get('measurement_protocol_version'));records=[];loaded=[]
 policy=request.get('measurement_policy')
 if observed!=request['expected_environment']:raise InputError('observed environment differs from frozen expected scope')
 lease_start=time.monotonic()
 with npu_lock(),torch.inference_mode():
  for meta in request['artifacts']:
   root=Path(meta['output'])
   try:
    from .l2_runtime import verify
    if not verify(meta) or file_digest(meta['workload']['fixture'])!=meta['fixture_sha256']:raise InputError('artifact/input hash mismatch')
    load_start=time.monotonic();data=__import__('tplmachine.research.fixtures',fromlist=['load_fixture']).load_fixture(meta['workload']['fixture'])
    original_data=data
    if meta.get('runtime_fixture'):
     if file_digest(meta['runtime_fixture'])!=meta['runtime_fixture_sha256']:raise InputError('runtime binding modified')
     data=__import__('tplmachine.research.fixtures',fromlist=['load_fixture']).load_fixture(meta['runtime_fixture'])
    h2d_start=time.monotonic();args=[v.to('furiosa:0') for v in data['args']];ft.current_stream(torch.device('furiosa:0')).synchronize();h2d_s=time.monotonic()-h2d_start
    device_load_start=time.monotonic();runnable=None
    if not meta.get('execution_dag'):runnable=ft.Runnable(ft.ir.Runnable.deserialize((root/'candidate.runnable').read_bytes())).to('furiosa:0')
    stream=ft.current_stream(torch.device('furiosa:0'));sync=getattr(stream,'synchronize',None)
    if not callable(sync):raise InputError('public completion API unavailable')
    sync();device_load_s=time.monotonic()-device_load_start
    def execute(runnable=runnable,args=args,sync=sync):
     value=runnable(*args);sync();return value[0] if isinstance(value,(tuple,list)) else value
    if meta.get('execution_dag'):
     from .l2_runtime import load as load_l2
     runnable,execute=load_l2(meta,ft,args,sync)
     sync();device_load_s=time.monotonic()-device_load_start
    with replay(root/'replay') as guard:
     trace_path=root/'trace.json'
     if meta.get('execution_dag'):
      # SDK task UIDs restart for each independently loaded Runnable. Profile
      # each stage separately rather than treating UID as globally unique.
      from .l2_runtime import profile_execution
      device_actual,events,cov=profile_execution(execute,root,len(meta['execution_dag']),Profiler)
     else:
      device_actual,events,cov=profile_graph(execute,root,Profiler)
     d2h_start=time.monotonic();actual=device_actual.cpu();d2h_s=time.monotonic()-d2h_start
     cpu=sum(e.get('name')=='run_by_cpu' for e in events)
     tolerance=meta['workload']['contract'].get('precision',{'atol':.02,'rtol':.02})
     from .l2_rules import compare
     diagnostics={'final':compare(actual,original_data['reference'],tolerance),'intermediates':{}}
     write_json(root/'numerical_diagnostics.json',diagnostics)
     exact=diagnostics['final']['passed']
     node_checks={}
     if meta.get('execution_dag') and len(meta['execution_dag'])>1:
      audited=execute(audit=True)
      if 'v' in audited and 'g' in original_data.get('extras',{}) and 'u' in original_data['extras']:
       width=original_data['extras']['g'].shape[-1];packed=audited['v'].cpu()
       audited.update(g=packed[...,:width],u=packed[...,width:])
      for name,expected in original_data.get('extras',{}).items():
       if name in audited:
        diagnostics['intermediates'][name]=compare(audited[name],expected,tolerance);node_checks[name]=diagnostics['intermediates'][name]['passed']
      write_json(root/'numerical_diagnostics.json',diagnostics)
      if not all(node_checks.values()):raise InputError('L2 intermediate numerical check failed')
     if not exact:raise InputError('NPU numerical oracle failed')
     write_json(root/'numerical_diagnostics.json',diagnostics)
     write_json(root/'execution_diagnostics.json',{'coverage':cov,'cpu_routes':cpu,'cpu_fallback_enabled':ft.config.get_cpu_fallback()})
     if cpu:raise InputError('CPU model route observed')
     if cov['unknown_graphs']:raise InputError('NPU execution trace incomplete; CPU model route not observed')
     warm_start=time.monotonic();warm_samples=[];warm_unstable=False
     warm_min=policy['warmup_min'] if policy else 1;warm_max=policy['warmup_max'] if policy else 1
     while len(warm_samples)<warm_max:
      for _ in range(min(10,warm_max-len(warm_samples)) if policy else 1):
       t=time.perf_counter_ns();execute();warm_samples.append(time.perf_counter_ns()-t)
      if len(warm_samples)<warm_min:continue
      recent=warm_samples[-10:];mid=max(1,len(recent)//2)
      warm_unstable=abs(statistics.fmean(recent[:mid])-statistics.fmean(recent[mid:]))/statistics.fmean(recent)>.10 if len(recent)>1 else False
      if not warm_unstable:break
     pilot_samples=[]
     for _ in range(policy['pilot'] if policy else 1):
      pilot=time.perf_counter_ns();execute();pilot_samples.append(time.perf_counter_ns()-pilot)
     pilot_ns=statistics.median(pilot_samples)
     repeats=max(1,min(policy['repeat_max'] if policy else 128,math.ceil((policy['target_block_ns'] if policy else 8_000_000)/max(1,pilot_ns))))
    loaded.append({'meta':meta,'execute':execute,'args':args,'runnable':runnable,'sync':sync,'samples':[],
          'device_load_s':device_load_s,'d2h_s':d2h_s,'node_checks':node_checks,'h2d_s':h2d_s,'blocks':[],'warmup_calls':len(warm_samples),'warmup_unstable':warm_unstable,'pilot_samples_ns':pilot_samples,'timing_started_unix':None,'timed_budget_used_s':0,'repeats':repeats,'load_s':warm_start-load_start,'warm_s':time.monotonic()-warm_start,'coverage':cov,'cpu_routes':cpu,'trace_path':trace_path})
   except Exception as exc:
    failure={'status':'failed','stage':'load_accuracy_trace','candidate_id':meta['candidate_id'],'query_id':meta['query_id'],
             'error':type(exc).__name__,'message':str(exc)[:1200],'traceback':traceback.format_exc()[-4000:]}
    write_json(root/'failure.json',failure);records.append(failure)
  # Alternate group candidate order by block. State is stateless and input identical.
  timing_start=time.monotonic()
  from .collection_policy import statistics_for
  import random
  order=list(loaded);random.Random(policy['seed'] if policy else 1937).shuffle(order)
  for block in range(policy['blocks_max'] if policy else 7):
   active=[item for item in order if not item.get('finished')]
   if not active:break
   offset=block%len(active);active=active[offset:]+active[:offset]
   if block%2:active=list(reversed(active))
   for item in active:
    root=Path(item['meta']['output'])
    if policy and item['timed_budget_used_s']>=policy['candidate_timed_budget_s']:
     item['finished']=True;continue
    with replay(root/'replay') as guard:
     item['sync']()
     if item['timing_started_unix'] is None:item['timing_started_unix']=time.time()
     start=time.perf_counter_ns()
     executed=0
     for _ in range(item['repeats']):
      value=item['execute']();executed+=1
      if policy and executed%16==0 and item['timed_budget_used_s']+(time.perf_counter_ns()-start)/1e9>=policy['candidate_timed_budget_s']:break
     elapsed=time.perf_counter_ns()-start
     if guard.compile_calls or guard.replay_hits:raise InputError('unprepared compiler invocation during timing')
    item['blocks'].append({'elapsed_ns':elapsed,'execution_count':executed,'normalized_mean_ns':elapsed/executed,'start_unix':item['timing_started_unix'] if not item['samples'] else time.time()-elapsed/1e9,'end_unix':time.time()})
    item['samples'].append(elapsed/executed);item['timed_budget_used_s']+=elapsed/1e9
    if policy and len(item['blocks'])>=policy['blocks_min'] and (len(item['blocks'])-policy['blocks_min'])%policy['extend_blocks']==0:
     stats=statistics_for(item['blocks'])
     item['finished']=stats['relative_mean_error_estimate']<=policy['relative_error_target'] and stats['relative_half_drift']<=policy['drift_threshold']
  measurement_s=time.monotonic()-timing_start
  for item in loaded:
   meta=item['meta'];root=Path(meta['output']);cov=item['coverage']
   stats=statistics_for(item['blocks']) if item['blocks'] else {}
   insufficient=bool(policy and (len(item['blocks'])<policy['blocks_min'] or any(b['execution_count']!=item['repeats'] for b in item['blocks'])))
   unstable=bool(policy and (item['warmup_unstable'] or stats.get('relative_mean_error_estimate',1)>policy['relative_error_target'] or stats.get('relative_half_drift',1)>policy['drift_threshold']))
   proof={**meta.get('artifact_files',{'candidate.runnable':meta['artifact_sha256']}),'prepare.json':file_digest(root/'prepare.json'),'trace.json':file_digest(item['trace_path']),'graph.json':file_digest(root/'graph.json'),'source_graph.py':file_digest(root/'source_graph.py'),'compiler_input_graph.py':file_digest(root/'compiler_input_graph.py')}
   proof.update({name:file_digest(root/name) for name in meta.get('source_files',[])})
   proof.update({f'stage{i}_trace.json':file_digest(root/f'stage{i}_trace.json') for i in range(len(meta.get('execution_dag',[])))})
   proof.update({p.name:file_digest(p) for p in root.glob('attempt*_stage*_trace.json')})
   proof.update({p.name:file_digest(p) for p in root.glob('attempt*_single_trace.json')})
   if (root/'trace_attempts.json').exists():proof['trace_attempts.json']=file_digest(root/'trace_attempts.json')
   proof['numerical_diagnostics.json']=file_digest(root/'numerical_diagnostics.json')
   proof['execution_diagnostics.json']=file_digest(root/'execution_diagnostics.json')
   result={'schema':'tplmachine.observation.v2','status':'insufficient_repetitions' if insufficient else ('unstable' if unstable else 'measured'),'source':'hardware','candidate_id':meta['candidate_id'],'query_id':meta['query_id'],'group':meta['query_id'],
    'leakage_group':meta['workload']['leakage_group'],'split':meta['workload']['split'],'model':meta['workload']['model'],
    'contract':{'unit':'ns','clock_domain':'host_monotonic','end_bound':'exact','completion_confirmed':True,'profiling_enabled':False,'statistic':'arithmetic_mean_of_equal_repeat_blocks','includes_host_dispatch_and_completion':True,'excludes':['compile','load','H2D','warmup','profiling','D2H','serialization','cleanup']},
    'expected_environment':request['expected_environment'],'observed_environment':observed,'environment':observed,
    'features':meta['features'],'samples_ns':item['samples'],'duration_ns':stats['duration_mean_ns'],'mean_ns':stats['duration_mean_ns'],'duration_mean_ns':stats['duration_mean_ns'],'median_ns':statistics.median(item['samples']),'stdev_ns':statistics.stdev(item['samples']),'execution_count':stats['main_execution_count'],'measurement_protocol_version':observed['measurement_protocol_version'],'measurement_policy':policy,'blocks':item['blocks'],'timing_statistics':stats,'warmup_calls':item['warmup_calls'],'warmup_unstable':item['warmup_unstable'],'pilot_samples_ns':item['pilot_samples_ns'],'timer_limited':bool(policy and item['repeats']==policy['repeat_max'] and statistics.median(item['pilot_samples_ns'])*item['repeats']<policy['target_block_ns']),
    'numerical_passed':True,'intermediate_numerical_checks':item.get('node_checks',{}),'program_invocations':len(meta.get('execution_dag',[None])),'completion_confirmed':True,'npu_tasks':cov['npu_tasks'],'cpu_routes':item['cpu_routes'],'unknown_graphs':cov['unknown_graphs'],'coverage':cov,
    'compiler_calls':0,'compiler_call_s':meta['compiler_call_s'],'h2d_s':item['h2d_s'],'preparation_total_s':item['load_s'],'load_s':item['device_load_s'],'d2h_s':item['d2h_s'],'d2h_scope':'one separate numerical-oracle transfer, excluded from timer','warm_s':item['warm_s'],
    'timing_sample_s':sum(b['elapsed_ns'] for b in item['blocks'])/1e9,'batch_steady_s':measurement_s,'device_lease_s':time.monotonic()-lease_start,
    'repeats_per_block':item['repeats'],'source_path':str(root/'source'),'proof_files':proof,'artifact_sha256':meta['artifact_sha256'],
    'input_binding_sha256':meta['input_binding_sha256'],'novel_contract':meta['workload']['novel_contract'],'worker_pid':os.getpid()}
   write_json(root/'measurement.json',result);records.append(result)
  for item in loaded:item['sync']()
 write_json(Path(request_path).with_suffix('.result.json'),{'records':records,'pid':os.getpid(),'elapsed_s':time.monotonic()-lease_start})
 return records

if __name__=='__main__':
 if sys.argv[1]=='prepare':print(json.dumps(compile_job(read_json(sys.argv[2]))))
 else:measure_batch(sys.argv[1])
