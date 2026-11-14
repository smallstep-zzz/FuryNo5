"""Compile/load typed L2 DAGs through the installed public Furiosa Torch API."""
import contextlib,os,time,shutil
from pathlib import Path
from dataclasses import asdict
from ..io import write_json,read_json,file_digest,digest,InputError
from . import l2_rules
from .fixtures import save_fixture,load_fixture


def verify(meta):
 root=Path(meta['output']);files=meta.get('artifact_files') or {'candidate.runnable':meta['artifact_sha256']}
 if meta.get('execution_dag') and digest({'files':files,'dag':meta['execution_dag']})!=meta['artifact_sha256']:return False
 return all(Path(name).name==name and (root/name).is_file() and not (root/name).is_symlink() and file_digest(root/name)==sha for name,sha in files.items())


def compile_job(job,fixture,data,plan,root):
 import torch
 import furiosa.torch as ft
 from tplmachine.fxb_export.capture import capture
 from ..export import normalize_metadata_assertions
 from ..contracts import graph_links
 root=Path(root);start=time.monotonic();args=tuple(data['args']);bundle=l2_rules.RuleBundle(fixture['contract']['family']);runtime=bundle.validate(fixture['contract'],plan,args,data['reference']);lowered=bundle.lower(fixture['contract'],plan,args,runtime=runtime)
 cache_root=Path(os.environ.get('TPL_L2_DATASET_ROOT',str(root)))
 save_fixture(runtime,data['reference'],root/'runtime_inputs.pt',cache_root,extras=data.get('extras'))
 values={f'i{i}':v for i,v in enumerate(runtime)};artifacts={};dag=[];sources=[];links=[];nodes=[];compiler_s=0
 from .bulk_paths import compiler_cache,replay_directory
 cache_dir=compiler_cache()
 with (ft.config.context(cache_dir=cache_dir) if cache_dir else contextlib.nullcontext()),capture(replay_directory(root)):
  for index,(module,inputs,outputs) in enumerate(lowered['stages']):
   stage_args=tuple(values[n] for n in inputs)
   with torch.no_grad():out=module(*stage_args)
   out=list(out) if isinstance(out,(tuple,list)) else [out];values.update(zip(outputs,out))
   prefix='' if index==0 else f'stage{index}_'
   original=torch.export.export(module.eval(),stage_args,strict=False);exported=original.run_decompositions();normalize_metadata_assertions(exported)
   for name,text in [(prefix+'source_graph.py',original.graph_module.code),(prefix+'compiler_input_graph.py',exported.graph_module.code)]:
    (root/name).write_text(text);sources.append(name)
   torch.export.save(original,root/(prefix+'source_graph.pt2'));sources.append(prefix+'source_graph.pt2')
   # Keep the known BF16 route, but do not silently reduce declared FP32 compute.
   strict=fixture['contract']['inputs'][0]['dtype']=='float32' or plan.fold_bn
   options={'implicit_type_casting':False,'implicit_type_casting_all_activation':False} if strict else {}
   if fixture['contract']['family']=='gated_mlp':hint='ForLlmModelIOBound' if fixture['contract']['attributes']['rows']==1 else 'ForLlmModelComputeIOBalanced'
   else:hint='ForMiscModel' if strict else 'ForVisionModel'
   t=time.monotonic();compiled=ft.compiler.compile(exported,ft.config.CompilerConfig(tactic_hint=getattr(ft.config.TacticHintConfig,hint),**options));compiler_s+=time.monotonic()-t
   name='candidate.runnable' if index==0 else f'stage{index}.runnable';(root/name).write_bytes(bytes(compiled.serialize()));artifacts[name]=file_digest(root/name)
   dag.append({'artifact':name,'inputs':inputs,'outputs':outputs})
   links.extend(graph_links(exported,bundle.version,artifacts[name]));nodes.extend({'stage':index,'name':n.name,'op':n.op,'target':str(n.target),'inputs':[v.name for v in n.all_input_nodes],'tensor_meta':str(n.meta.get('val'))[:600]} for n in exported.graph.nodes)
 write_json(root/'graph.json',{'contract':fixture['contract'],'plan':asdict(plan),'nodes':nodes,'execution_dag':dag,'physical_schedule':'unknown; public graph lowering only','source':fixture['source']})
 (root/'source').mkdir(exist_ok=True);features=l2_rules.features(fixture['contract'],plan)
 features.update(export_ir_op_count=sum(n['op']=='call_function' for n in nodes),artifact_bytes=sum((root/n).stat().st_size for n in artifacts))
 meta={'schema':'tplmachine.prepared.l2.v1','candidate_id':job['candidate_id'],'query_id':fixture['query_id'],'workload':fixture,'plan':asdict(plan),'features':features,
       'artifact_sha256':digest({'files':artifacts,'dag':dag}),'artifact_files':artifacts,'execution_dag':dag,'source_files':sources,
       'runtime_fixture':str(root/'runtime_inputs.pt'),'runtime_fixture_sha256':file_digest(root/'runtime_inputs.pt'),
       'fixture_sha256':fixture['fixture_sha256'],'input_binding_sha256':digest({'fixture':fixture['fixture_sha256'],'inputs':fixture['contract']['inputs'],'outputs':fixture['contract']['outputs']}),
       'runtime_binding_sha256':file_digest(root/'runtime_inputs.pt'),'runtime_input_specs':[{'shape':list(v.shape),'stride':list(v.stride()),'dtype':str(v.dtype).removeprefix('torch.')} for v in runtime],
       'compiler_call_s':compiler_s,'preparation_total_s':time.monotonic()-start,'compile_pid':os.getpid(),'output':str(root),'cpu_oracle_passed':True,
       'npu_requested':False,'compiled_task_count':None,'graph_links':links,'boundary':'whole L2 resident inputs to completed resident output; no L1 timing summation'}
 meta['precision_policy']={'input_dtypes':[str(v.dtype).removeprefix('torch.') for v in runtime],'output_dtype':str(data['reference'].dtype).removeprefix('torch.'),'implicit_type_casting':False if strict else None,'implicit_type_casting_all_activation':False if strict else None,'compiler_default_for_bfloat16':not strict,'accumulator_dtype':None,'compute_engine':None,'unknown_reason':'accumulator dtype and execution engine are not exposed by this graph API; tensor dtype is insufficient evidence'}
 meta['features']['runtime_logical_read_bytes']=sum(v.numel()*v.element_size() for v in runtime)
 meta['compiler_options']={**options,'tactic_hint':hint}
 meta['features']['graph_submission_count']=len(dag)
 write_json(root/'prepare.json',meta);return meta


def load(meta,ft,args,sync):
 import torch
 root=Path(meta['output']);programs=[ft.Runnable(ft.ir.Runnable.deserialize((root/s['artifact']).read_bytes())).to('furiosa:0') for s in meta['execution_dag']]
 def run(audit=False,profile_stage=None,stage_observer=None):
  values={f'i{i}':v for i,v in enumerate(args)}
  for index,(stage,program) in enumerate(zip(meta['execution_dag'],programs)):
   if stage_observer:
    def invoke():
     output=program(*[values[n] for n in stage['inputs']]);sync();return output
    output=stage_observer(index,invoke)
   else:
    with profile_stage(index) if profile_stage else contextlib.nullcontext():
     output=program(*[values[n] for n in stage['inputs']]);sync() if profile_stage else None
   output=list(output) if isinstance(output,(tuple,list)) else [output]
   if len(output)!=len(stage['outputs']):raise InputError('L2 stage output arity changed')
   values.update(zip(stage['outputs'],output))
  sync()
  return {k:v for k,v in values.items() if not k.startswith('i')} if audit else values['y']
 return programs,run


def profile_execution(execute,root,stage_count,profiler,max_attempts=3):
 """Bounded fresh trace attempts for stateless DAGs; never accept a CPU route."""
 from ..evidence import coverage
 root=Path(root);attempts=[];groups=[];stages=[]
 def observe(index,invoke):
  for attempt in range(max_attempts):
   path=root/f'attempt{attempt}_stage{index}_trace.json'
   with profiler(str(path)):output=invoke()
   events=read_json(path).get('traceEvents',[]);cov=coverage(events,1);cpu=sum(e.get('name')=='run_by_cpu' for e in events)
   attempts.append({'stage':index,'attempt':attempt,'coverage':cov,'cpu_routes':cpu})
   if cpu or not cov['unknown_graphs']:break
  groups.append(events);stages.append(cov);shutil.copyfile(path,root/f'stage{index}_trace.json')
  if cpu:
   write_json(root/'trace.json',{'traceEvents':[e for group in groups for e in group],'stage_coverage':stages,'collection_attempts':attempts})
   raise InputError('CPU model route observed during profiling')
  return output
 actual=execute(stage_observer=observe);events=[e for group in groups for e in group]
 if len(stages)!=stage_count:raise InputError('profiled stage count changed')
 cov={'method':'separate public profiler per L2 Runnable; local UID scope','stages':stages,
      **{key:sum(row[key] for row in stages) for key in ('expected_invocations','observed_task_uid_groups','npu_tasks','unknown_graphs','uid_metadata_missing')}}
 write_json(root/'trace.json',{'traceEvents':events,'stage_coverage':stages,'collection_attempts':attempts,'note':'retries are outside measurement; each selected stage contains one invocation'})
 return actual,events,cov
