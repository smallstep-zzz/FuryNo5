"""CPU-only preparation and leased NPU batch worker; no LLM and no hidden CPU model fallback."""
import json,os,time,math,statistics,traceback,sys
from pathlib import Path
from dataclasses import asdict
from ..io import read_json,write_json,digest,file_digest,InputError
from .rules import SchedulePlan,propose,build
from .features import extract


def scope():
 from ..torch_backend import environment
 result=environment();result.pop('family',None)
 result.update(measurement_scope='resident_inputs_to_completed_resident_outputs',
               source_closure={str(p.name):file_digest(p) for p in Path(__file__).parent.glob('*.py') if p.name in ('backend.py','rules.py','features.py')},
               isolation='CPU_compile_and_training_idle_window',profiling_enabled=False)
 return result


def compile_job(job):
 os.environ['RAYON_NUM_THREADS']=str(job.get('threads',24))
 import torch
 import furiosa.torch as ft
 from ..export import normalize_metadata_assertions
 from ..contracts import graph_links
 from fxbex.replay import capture
 os.environ['RAYON_NUM_THREADS']=str(job.get('threads',24));torch.set_num_threads(job.get('torch_threads',1))
 ft.set_fusion(8);ft.set_mesh_kind(ft.MeshKind.Single());ft.config.set_cpu_fallback(False)
 root=Path(job['output']);root.mkdir(parents=True,exist_ok=True)
 if (root/'prepare.json').exists():
  meta=read_json(root/'prepare.json')
  if file_digest(root/'candidate.runnable')==meta['artifact_sha256']:return meta
  raise InputError('prepared artifact hash changed; preserve failed evidence')
 start=time.monotonic();fixture=job['workload'];plan=SchedulePlan(**job['plan'])
 if file_digest(fixture['fixture'])!=fixture['fixture_sha256']:raise InputError('input fixture modified')
 data=torch.load(fixture['fixture'],map_location='cpu',weights_only=True);args=tuple(data['args']);model=build(fixture['contract'],plan).eval()
 with torch.no_grad():reference=model(*args)
 if not torch.allclose(reference.float(),data['reference'].float(),atol=.02,rtol=.02):raise InputError('candidate CPU semantics failed immutable oracle')
 exported=torch.export.export(model,args,strict=False).run_decompositions();checked=normalize_metadata_assertions(exported)
 with capture(root/'replay'):
  compiled=ft.compiler.compile(exported,ft.config.CompilerConfig(tactic_hint=ft.config.TacticHintConfig.ForVisionModel))
 (root/'candidate.runnable').write_bytes(bytes(compiled.serialize()));(root/'source').mkdir(exist_ok=True)
 features=extract(fixture['contract'],plan);features.update(export_ir_op_count=sum(n.op=='call_function' for n in exported.graph.nodes),artifact_bytes=(root/'candidate.runnable').stat().st_size)
 meta={'schema':'tplmachine.prepared.v2','candidate_id':job['candidate_id'],'query_id':fixture['query_id'],'workload':fixture,'plan':asdict(plan),
       'features':features,'artifact_sha256':file_digest(root/'candidate.runnable'),'fixture_sha256':fixture['fixture_sha256'],
       'input_binding_sha256':digest({'fixture':fixture['fixture_sha256'],'inputs':fixture['contract']['inputs'],'outputs':fixture['contract']['outputs']}),
       'compiler_call_s':time.monotonic()-start,'compile_pid':os.getpid(),'output':str(root),'checked_metadata':checked,
       'cpu_oracle_passed':True,'npu_requested':False,'compiled_task_count':None,
       'graph_links':graph_links(exported,'rule-composition',file_digest(root/'candidate.runnable'))}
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
 request=read_json(request_path);observed=scope();records=[];loaded=[]
 if observed!=request['expected_environment']:raise InputError('observed environment differs from frozen expected scope')
 lease_start=time.monotonic()
 with npu_lock(),torch.inference_mode():
  for meta in request['artifacts']:
   root=Path(meta['output'])
   try:
    if file_digest(root/'candidate.runnable')!=meta['artifact_sha256'] or file_digest(meta['workload']['fixture'])!=meta['fixture_sha256']:raise InputError('artifact/input hash mismatch')
    load_start=time.monotonic();data=torch.load(meta['workload']['fixture'],map_location='cpu',weights_only=True)
    args=[v.to('furiosa:0') for v in data['args']]
    runnable=ft.Runnable(ft.ir.Runnable.deserialize((root/'candidate.runnable').read_bytes())).to('furiosa:0')
    stream=ft.current_stream(torch.device('furiosa:0'));sync=getattr(stream,'synchronize',None)
    if not callable(sync):raise InputError('public completion API unavailable')
    def execute(runnable=runnable,args=args,sync=sync):
     value=runnable(*args);sync();return value[0] if isinstance(value,(tuple,list)) else value
    with replay(root/'replay') as guard:
     trace_path=root/'trace.json'
     with Profiler(str(trace_path)):actual=execute().cpu()
     events=read_json(trace_path).get('traceEvents',[]);cov=coverage(events,1);cpu=sum(e.get('name')=='run_by_cpu' for e in events)
     exact=bool(torch.allclose(actual.float(),data['reference'].float(),atol=.02,rtol=.02))
     if not exact:raise InputError('NPU numerical oracle failed')
     if cov['unknown_graphs'] or cpu:raise InputError('NPU coverage missing or CPU model route observed')
     warm_start=time.monotonic();execute();pilot=time.perf_counter_ns();execute();pilot_ns=time.perf_counter_ns()-pilot
     repeats=max(1,min(128,int(8_000_000/max(1,pilot_ns))))
    loaded.append({'meta':meta,'execute':execute,'args':args,'runnable':runnable,'sync':sync,'samples':[],
          'repeats':repeats,'load_s':warm_start-load_start,'warm_s':time.monotonic()-warm_start,'coverage':cov,'cpu_routes':cpu,'trace_path':trace_path})
   except Exception as exc:
    failure={'status':'failed','stage':'load_accuracy_trace','candidate_id':meta['candidate_id'],'query_id':meta['query_id'],
             'error':type(exc).__name__,'message':str(exc)[:1200],'traceback':traceback.format_exc()[-4000:]}
    write_json(root/'failure.json',failure);records.append(failure)
  # Alternate group candidate order by block. State is stateless and input identical.
  timing_start=time.monotonic()
  for block in range(7):
   for item in loaded if block%2==0 else list(reversed(loaded)):
    root=Path(item['meta']['output'])
    with replay(root/'replay') as guard:
     item['sync']()
     start=time.perf_counter_ns()
     for _ in range(item['repeats']):value=item['execute']()
     elapsed=time.perf_counter_ns()-start
     if guard.compile_calls or guard.replay_hits:raise InputError('unprepared compiler invocation during timing')
    item['samples'].append(elapsed/item['repeats'])
  measurement_s=time.monotonic()-timing_start
  for item in loaded:
   meta=item['meta'];root=Path(meta['output']);cov=item['coverage']
   proof={'candidate.runnable':meta['artifact_sha256'],'prepare.json':file_digest(root/'prepare.json'),'trace.json':file_digest(item['trace_path'])}
   result={'schema':'tplmachine.observation.v2','status':'measured','source':'hardware','candidate_id':meta['candidate_id'],'query_id':meta['query_id'],'group':meta['query_id'],
    'leakage_group':meta['workload']['leakage_group'],'split':meta['workload']['split'],'model':meta['workload']['model'],
    'contract':{'unit':'ns','clock_domain':'host_monotonic','end_bound':'exact','completion_confirmed':True,'profiling_enabled':False,'statistic':'arithmetic_mean_of_equal_repeat_blocks','includes_host_dispatch_and_completion':True,'excludes':['compile','load','H2D','warmup','profiling','D2H','serialization','cleanup']},
    'expected_environment':request['expected_environment'],'observed_environment':observed,'environment':observed,
    'features':meta['features'],'samples_ns':item['samples'],'duration_ns':statistics.fmean(item['samples']),'mean_ns':statistics.fmean(item['samples']),'median_ns':statistics.median(item['samples']),'stdev_ns':statistics.stdev(item['samples']),'execution_count':7*item['repeats'],
    'numerical_passed':True,'completion_confirmed':True,'npu_tasks':cov['npu_tasks'],'cpu_routes':item['cpu_routes'],'unknown_graphs':cov['unknown_graphs'],'coverage':cov,
    'compiler_calls':0,'compiler_call_s':meta['compiler_call_s'],'load_s':item['load_s'],'warm_s':item['warm_s'],
    'timing_sample_s':sum(item['samples'])*item['repeats']/1e9,'batch_steady_s':measurement_s,'device_lease_s':time.monotonic()-lease_start,
    'repeats_per_block':item['repeats'],'source_path':str(root/'source'),'proof_files':proof,'artifact_sha256':meta['artifact_sha256'],
    'input_binding_sha256':meta['input_binding_sha256'],'novel_contract':meta['workload']['novel_contract'],'worker_pid':os.getpid()}
   write_json(root/'measurement.json',result);records.append(result)
  for item in loaded:item['sync']()
 write_json(Path(request_path).with_suffix('.result.json'),{'records':records,'pid':os.getpid(),'elapsed_s':time.monotonic()-lease_start})
 return records

if __name__=='__main__':
 if sys.argv[1]=='prepare':print(json.dumps(compile_job(read_json(sys.argv[2]))))
 else:measure_batch(sys.argv[1])
