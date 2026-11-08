"""Queued operator diversity probes; SDK/decomposition route, not emitted TCL."""
import argparse,json,os,time
from pathlib import Path

def main():
 p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--after-job');p.add_argument('--require-report',required=True);a=p.parse_args()
 root=Path(a.output);root.mkdir(parents=True,exist_ok=False)
 report={'route':'official compiler with explicit public decompositions','not_direct_aten_to_tcl':True,'cases':[],'cpu_fallback':False,'performance_label':False}
 def save(phase):report['phase']=phase;(root/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
 save('waiting_for_prerequisite')
 from tplmachine.research.jobs import wait
 if a.after_job:wait(a.after_job)
 if json.loads(Path(a.require_report).read_text()).get('status')!='passed':
  report.update(status='blocked',reason='ATen translation acceptance did not pass');save('finished');return 2
 import torch,furiosa.torch as ft
 from tclmachine import inference_decompositions
 from tplmachine.export import normalize_metadata_assertions
 from tplmachine.evidence import coverage
 from tplmachine.research.campaign_worker import cpu_routes
 from fxbex.settings import lock_path,npu_lock
 from furiosa.torch.profiler import Profiler
 import fcntl
 torch.set_num_threads(1);torch.manual_seed(1937);ft.config.set_cpu_fallback(False);ft.set_fusion(8);ft.set_mesh_kind(ft.MeshKind.Single())
 t=lambda *shape:torch.randn(*shape,dtype=torch.bfloat16)
 F=torch.nn.functional
 class Probe(torch.nn.Module):
  def __init__(self,fn):super().__init__();self.fn=fn
  def forward(self,*args):return self.fn(*args)
 cases=[('conv2d',lambda x,w,b:F.conv2d(x,w,b,padding=1),(t(1,3,16,16),t(8,3,3,3),t(8))),
  ('depthwise_conv2d',lambda x,w:F.conv2d(x,w,padding=1,groups=4),(t(1,4,16,16),t(4,1,3,3))),
  ('conv1d',lambda x,w:F.conv1d(x,w,padding=1),(t(1,4,32),t(8,4,3))),
  ('relu',lambda x:F.relu(x),(t(1,8,16,16),)),
  ('gelu',lambda x:F.gelu(x),(t(1,16,128),)),
  ('softmax',lambda x:F.softmax(x,dim=-1),(t(1,4,16,16),)),
  ('upsample_nearest',lambda x:F.interpolate(x,scale_factor=2,mode='nearest'),(t(1,4,8,8),)),
  ('max_pool2d',lambda x:F.max_pool2d(x,2),(t(1,4,16,16),)),
  ('concat',lambda x,y:torch.cat((x,y),dim=1),(t(1,4,8,8),t(1,4,8,8)))]
 for name,fn,args in cases:
  row={'name':name};report['cases'].append(row);save('cpu_compile')
  try:
   model=Probe(fn)
   with torch.inference_mode():
    reference=model(*args);ep=torch.export.export(model,args,strict=False).run_decompositions(inference_decompositions());normalize_metadata_assertions(ep)
    row['targets']=sorted({str(n.target) for n in ep.graph.nodes if n.op=='call_function'})
    start=time.monotonic();compiled=ft.compiler.compile(ep);row['compile_s']=time.monotonic()-start
    save('waiting_for_npu_lease')
    with lock_path().open('a') as lease:
     start=time.monotonic();fcntl.flock(lease,fcntl.LOCK_EX);row['lease_wait_s']=time.monotonic()-start
     os.environ['FXBEX_NPU_LOCK_FD']=str(lease.fileno());os.environ['FXBEX_NPU_LOCK']=str(lock_path())
     with npu_lock():
      save('npu_prepare_execute')
      r=ft.Runnable(compiled).to('furiosa:0');values=[x.to('furiosa:0') for x in args];stream=ft.current_stream(torch.device('furiosa:0'))
      for attempt in range(3):
       trace=root/(name+f'-{attempt}.json')
       with Profiler(str(trace)):actual=r(*values)[0];stream.synchronize()
       events=json.loads(trace.read_text())['traceEvents']
       if not coverage(events,1)['unknown_graphs']:break
      numerical=torch.allclose(actual.cpu(),reference,atol=.02,rtol=.02)
      row.update(status='passed' if numerical and not coverage(events,1)['unknown_graphs'] and not cpu_routes(events) else 'not_accepted',numerical_passed=numerical,coverage=coverage(events,1),cpu_routes=cpu_routes(events),trace=str(trace))
      del r,values,actual;stream.synchronize()
  except BaseException as exc:
   row.update(status='route_failed',failed_phase=report['phase'],error_type=type(exc).__name__,error=str(exc)[-1600:],meaning='this tested route failed; not proof all SDK/TCL routes are unsupported')
  save('case_recorded')
 report['passed']=sum(c['status']=='passed' for c in report['cases']);report['total']=len(cases);report['status']='completed' if report['passed']==len(cases) else 'completed_with_issues'
 save('finished');print(json.dumps({'status':report['status'],'passed':report['passed'],'total':report['total']}));return 0
if __name__=='__main__':raise SystemExit(main())
