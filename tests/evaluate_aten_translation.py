"""Evaluate actual emitted TCL, separately from official SDK/decomposition support.

CPU compile may overlap collection; NPU correctness uses the canonical lease.
No latency samples from this overlapped run become hardware training labels.
"""
import argparse,importlib.util,json,os,sys,time,traceback
from pathlib import Path


def isolated_integration_evidence(rows, expected_nodes, numerical):
    nodes=[r['node'] for r in rows]
    proved=(len(nodes)==len(expected_nodes) and set(nodes)==set(expected_nodes)
            and all(r['coverage'].get('expected_invocations')==1
                    and r['coverage'].get('unknown_graphs')==0
                    and r['coverage'].get('npu_tasks',0)>0 and r['cpu_routes']==0 for r in rows))
    return {'status':'passed' if proved and numerical else 'failed',
            'numerical_passed':bool(numerical),'method':'one isolated trace per prepared graph invocation',
            'uid_scope':'program-local; UID values need not differ across programs',
            'confirmed_graph_calls':len(rows) if proved else 0,'expected_graph_calls':len(expected_nodes),
            'cpu_routes':sum(r['cpu_routes'] for r in rows),'graphs':rows}


def main():
 p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--after-job');p.add_argument('--reuse-matrix');a=p.parse_args()
 root=Path(a.output).resolve();root.mkdir(parents=True,exist_ok=False)
 report={'scope':'finite ATen candidate source + NPU correctness; not all ATen or model support','cases':[],
         'cpu_fallback':False,'performance_label':False,'llm_calls':0}
 def save(phase):report['phase']=phase;(root/'summary.json').write_text(json.dumps(report,indent=2,default=str)+'\n')
 save('cpu_setup')
 import torch,furiosa.torch as ft
 from tplmachine.aten import plan_aten_call,Unsupported,plan_exported
 from tplmachine.aten_runtime import _runtime_supported
 from tplmachine.export import normalize_metadata_assertions
 from tplmachine.evidence import coverage
 from tplmachine.research.campaign_worker import cpu_routes
 from tplmachine.io import file_digest
 torch.set_num_threads(1);torch.manual_seed(20261108)
 ft.config.set_cpu_fallback(False);ft.set_fusion(8);ft.set_mesh_kind(ft.MeshKind.Single())
 t=lambda *shape:torch.randn(*shape,dtype=torch.bfloat16)
 positives=[
  ('mm_square','aten.mm.default',(t(8,8),t(8,8))),
  ('mm_rect','aten.mm.default',(t(3,7),t(7,5))),
  ('mm_reduce1','aten.mm.default',(t(2,1),t(1,3))),
  ('matmul_2d','aten.matmul.default',(t(4,16),t(16,6))),
  ('matmul_3d','aten.matmul.default',(t(2,3,7),t(2,7,5))),
  ('bmm_rect','aten.bmm.default',(t(2,3,7),t(2,7,5))),
  ('linear_2d_no_bias','aten.linear.default',(t(3,7),t(5,7))),
  ('linear_2d_none_bias','aten.linear.default',(t(3,7),t(5,7),None)),
  ('linear_2d_bias','aten.linear.default',(t(3,7),t(5,7),t(5))),
  ('linear_3d_no_bias','aten.linear.default',(t(2,3,7),t(5,7))),
  ('linear_3d_bias','aten.linear.default',(t(2,3,7),t(5,7),t(5))),
  ('linear_bias_rounding','aten.linear.default',(torch.full((2,1),32.25,dtype=torch.bfloat16),torch.full((3,1),32.25,dtype=torch.bfloat16),torch.full((3,),-1040.,dtype=torch.bfloat16))),
  ('batch_linear_bias_rounding','aten.linear.default',(torch.full((2,2,1),32.25,dtype=torch.bfloat16),torch.full((3,1),32.25,dtype=torch.bfloat16),torch.full((3,),-1040.,dtype=torch.bfloat16))) ]
 negatives=[('fp32','aten.mm.default',(torch.randn(3,7),torch.randn(7,5)),{},'DTYPE_UNSUPPORTED'),
  ('transpose','aten.mm.default',(t(7,3).T,t(7,5)),{},'NONCONTIGUOUS'),
  ('mismatch','aten.mm.default',(t(3,7),t(8,5)),{},'DIM_MISMATCH'),
  ('vector','aten.matmul.default',(t(7),t(7,5)),{},'RANK_UNSUPPORTED'),
  ('broadcast','aten.matmul.default',(t(1,3,7),t(2,7,5)),{},'DIM_MISMATCH'),
  ('empty','aten.mm.default',(t(0,7),t(7,5)),{},'DYNAMIC_SHAPE'),
  ('bias_shape','aten.linear.default',(t(3,7),t(5,7),t(6)),{},'DIM_MISMATCH')]
 for name,target,args,kwargs,expected in negatives:
  row={'name':name,'target':target,'expected_rejection':expected}
  try:plan_aten_call(target,args,kwargs);row.update(status='incorrectly_admitted')
  except Unsupported as exc:row.update(status='correctly_rejected' if exc.code==expected else 'wrong_rejection',actual_code=exc.code)
  report['cases'].append(row)
 targets=['aten.add.Tensor','aten.mul.Tensor','aten.relu.default','aten.gelu.default','aten.conv2d.default',
  'aten.convolution.default','aten.layer_norm.default','aten.native_layer_norm.default','aten._softmax.default',
  'aten.embedding.default','aten.slice.Tensor','aten.view.default','aten.permute.default','aten.cat.default',
  'aten.sum.dim_IntList','aten.scaled_dot_product_attention.default','aten.max_pool2d.default',
  'aten.upsample_nearest2d.default','aten.where.self']
 report['unimplemented_targets']=[]
 for target in targets:
  try:plan_aten_call(target,(t(2,3),))
  except Unsupported as exc:report['unimplemented_targets'].append({'target':target,'code':exc.code})
 ready=[]
 if a.reuse_matrix:
  previous_path=Path(a.reuse_matrix);previous=json.loads(previous_path.read_text())
  old=[c for c in previous['cases'] if 'expected_rejection' not in c]
  if {c['name'] for c in old}!={c[0] for c in positives}:raise ValueError('reused matrix case set differs')
  for row in old:
   if row['status']!='passed' or not row['numerical_passed'] or row['cpu_routes']:raise ValueError('matrix was not accepted')
   if file_digest(previous_path.parent/(row['name']+'.py'))!=row['source_sha256']:raise ValueError('TCL source changed')
   events=json.loads(Path(row['trace']).read_text())['traceEvents']
   if coverage(events,1)['unknown_graphs'] or cpu_routes(events):raise ValueError('reused NPU evidence invalid')
   report['cases'].append(dict(row,evidence_reused=True))
  report['reuse_matrix']={'path':str(previous_path),'sha256':file_digest(previous_path)}
 for name,target,args in ([] if a.reuse_matrix else positives):
  row={'name':name,'target':target,'status':'planning'};report['cases'].append(row);save('cpu_compile')
  try:
   candidate=plan_aten_call(target,args,name=name)
   row.update(kind=candidate.kind,shape=candidate.output_shape,runtime_adapter=_runtime_supported(candidate))
   path=root/(name+'.py');path.write_text(candidate.source);row['source_sha256']=file_digest(path)
   module_name='aten_eval_'+name;spec=importlib.util.spec_from_file_location(module_name,path);module=importlib.util.module_from_spec(spec);sys.modules[module_name]=module;spec.loader.exec_module(module)
   kernel=getattr(module,candidate.kernel_name)
   class Module(torch.nn.Module):
    def __init__(self):super().__init__();self.kernel=ft.TclModule(kernel)
    def forward(self,*values):return self.kernel(*values)[0]
   operands=tuple(v for v in args if v is not None)
   with torch.inference_mode():
    reference=getattr(getattr(torch.ops.aten,target.split('.')[1]),'default')(*args)
    ep=torch.export.export(Module(),operands,strict=False).run_decompositions();normalize_metadata_assertions(ep)
    started=time.monotonic();compiled=ft.compiler.compile(ep);row['compile_s']=time.monotonic()-started
   row['status']='compiled';ready.append((row,compiled,operands,reference))
  except BaseException as exc:row.update(status='compile_failed',error_type=type(exc).__name__,error=str(exc)[-1400:])
  save('cpu_compile')
 if a.after_job:
  save('waiting_for_current_batch_completion')
  from tplmachine.research.jobs import wait
  report['predecessor']=wait(a.after_job)
 save('waiting_for_npu_lease')
 from fxbex.settings import lock_path,npu_lock
 import fcntl
 lock=lock_path();lock.parent.mkdir(parents=True,exist_ok=True)
 with lock.open('a') as lease:
  started=time.monotonic();fcntl.flock(lease,fcntl.LOCK_EX);report['lease_wait_s']=time.monotonic()-started
  os.environ['FXBEX_NPU_LOCK_FD']=str(lease.fileno());os.environ['FXBEX_NPU_LOCK']=str(lock)
  with torch.inference_mode(),npu_lock():
   stream=ft.current_stream(torch.device('furiosa:0'))
   from furiosa.torch.profiler import Profiler
   for row,compiled,args,reference in ready:
    save('npu_correctness')
    try:
     run=ft.Runnable(compiled).to('furiosa:0');values=[v.to('furiosa:0') for v in args]
     events=[]
     for attempt in range(3):
      trace=root/(row['name']+f'-trace-{attempt}.json')
      with Profiler(str(trace)):actual=run(*values)[0];stream.synchronize()
      events=json.loads(trace.read_text())['traceEvents']
      if not coverage(events,1)['unknown_graphs']:break
     actual=actual.cpu();numerical=bool(torch.allclose(actual,reference,atol=.02,rtol=.02))
     row.update(status='passed' if numerical and not coverage(events,1)['unknown_graphs'] and not cpu_routes(events) else 'failed',
                numerical_passed=numerical,max_abs=float((actual.float()-reference.float()).abs().max()),coverage=coverage(events,1),cpu_routes=cpu_routes(events),trace=str(trace))
     if 'rounding' in row['name']:row['expected_distinguishing_value']=.0625;row['observed_value']=float(actual.flatten()[0])
     del run,values,actual;stream.synchronize()
    except BaseException as exc:row.update(status='execute_failed',error_type=type(exc).__name__,error=str(exc)[-1400:])
    save('npu_correctness')
   good=all(r['status']=='passed' for r in report['cases'] if 'expected_rejection' not in r)
   good=good and all(r['status']=='correctly_rejected' for r in report['cases'] if 'expected_rejection' in r)
   report['integration']={'status':'not_run','reason':'candidate suite failed'}
   if good:
    from tclmachine import optimize
    model=torch.nn.Sequential(torch.nn.Linear(8,6),torch.nn.Linear(6,4)).bfloat16().eval().requires_grad_(False)
    x=t(3,8);expected=model(x)
    with optimize(model,example_inputs=(x,)) as model:
     value=x.to('furiosa:0');out=model(value);stream.synchronize()
     expected_nodes=[n['node'] for n in model.report['nodes']];audits=[]
     class AuditedInterpreter(torch.fx.Interpreter):
      def run_node(self,node):
       if node.op!='call_function':return super().run_node(node)
       if node.name not in expected_nodes:raise ValueError('Unexpected model operation in integration')
       for attempt in range(3):
        trace=root/f'integration-{node.name}-{attempt}.json'
        with Profiler(str(trace)):result=super().run_node(node);stream.synchronize()
        events=json.loads(trace.read_text())['traceEvents']
        if not coverage(events,1)['unknown_graphs']:break
       audits.append({'node':node.name,'target':str(node.target),'coverage':coverage(events,1),
                      'cpu_routes':cpu_routes(events),'trace':str(trace),'trace_sha256':file_digest(trace)})
       return result
     out=AuditedInterpreter(model.module).run(value);stream.synchronize()
     report['integration']=isolated_integration_evidence(audits,expected_nodes,
         torch.allclose(out.cpu(),expected,atol=.02,rtol=.02))
     report['integration']['shape']=list(out.shape)
 report['supported_targets']=4
 report['selected_unimplemented_targets']=len(report['unimplemented_targets'])
 report['positive_passed']=sum(r['status']=='passed' for r in report['cases'])
 report['positive_total']=len(positives)
 report['rejection_passed']=sum(r['status']=='correctly_rejected' for r in report['cases'])
 report['rejection_total']=len(negatives)
 report['status']='passed' if good and report['integration']['status']=='passed' else 'failed'
 save('finished');print(json.dumps({k:v for k,v in report.items() if k not in ('cases','unimplemented_targets')},default=str));return 0 if report['status']=='passed' else 1
if __name__=='__main__':raise SystemExit(main())
