"""Compare a retained pure region through native No5 EDFs instead of SDK fusion."""
import argparse,fcntl,json,os,time
from pathlib import Path
from contextlib import ExitStack,contextmanager
from unittest.mock import patch
import torch
from torch.utils import _pytree
from tplmachine.execution_plan import export_model
from tplmachine.evidence import execution_plan_coverage
from tplmachine.checkpoint_binding import model_values
from fxbex.graph_fxb import GraphFXB
from fxbex.settings import npu_lock, delegate_npu_lock

@contextmanager
def npu_turn():
 path=Path('/root/.cache/fxbex/npu-queue.lock');path.parent.mkdir(parents=True,exist_ok=True)
 with path.open('a') as queue:
  fcntl.flock(queue,fcntl.LOCK_EX)
  yield

p=argparse.ArgumentParser(description=__doc__);p.add_argument('--part',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--source',type=Path,required=True);a=p.parse_args()
a.output.mkdir(parents=True,exist_ok=False);torch.set_num_threads(2)
report=dict(state='running',scope='actual pure region, not whole model',atol=.05,rtol=.02,cpu_fallback=False)
def save():(a.output/'result.json').write_text(json.dumps(report,indent=2)+'\n')
try:
 with torch.no_grad():
  ep=torch.export.load(a.part/'model.pt2')
  inputs=tuple(torch.load(a.part/'inputs.pt',map_location='cpu',weights_only=True))
  inputs=tuple(t if t.is_contiguous() else t.contiguous() for t in inputs)
  cases=[inputs,tuple(t+.125 if t.is_floating_point() else t for t in inputs)]
  refs=[_pytree.tree_flatten(ep.module()(*xs))[0] for xs in cases]
  report['phase']='native_compile';save();start=time.perf_counter()
  package=a.output/'region.fxbx'
  source=json.loads(a.source.read_text())
  config=json.loads((Path(source['snapshot'])/'config.json').read_text())
  metadata=dict(architecture=config['architectures'][0],model=source['model'],revision=source['revision'],scope='retained actual-checkpoint region',region=str(a.part))
  weights={}
  def retain_prepared_weights(prepared):
   weights.update(model_values(prepared))
   return dict(bound_values=len(weights),source='prepared actual-checkpoint state')
  result=export_model(ep,inputs,package,compile_workers=1,region_fusion='whole',source_metadata=metadata,
                      prepared_validator=retain_prepared_weights)
  report.update(compile_seconds=time.perf_counter()-start,compiled=result,phase='native_npu');save()
  import furiosa.torch as sdk
  from furiosa.torch.profiler import Profiler
  sdk.set_fusion(8);sdk.set_mesh_kind(sdk.MeshKind.Single());sdk.config.set_cpu_fallback(False)
  os.environ['FXBX_TRACE_STEPS']='1'
  def forbidden(*args,**kwargs):raise RuntimeError('No compiler permitted during native reload')
  with npu_turn(),npu_lock() as lease,delegate_npu_lock(lease),ExitStack() as guards:
   guards.enter_context(patch.object(sdk.compiler,'compile',forbidden))
   native=__import__('furiosa.torch._C',fromlist=['compiler'])
   for name in ('compile','compile_raw_dfg'):
    if hasattr(native.compiler,name):guards.enter_context(patch.object(native.compiler,name,forbidden))
   with GraphFXB(package,weights=weights) as model:
    report['steps']=len(model.plan['entries']['forward']['steps']);report['calls']=[]
    for i,xs in enumerate(cases):
     with Profiler(str(a.output/f'trace-{i}.json')):out=model.run('forward',xs)
     metrics=[]
     for got,want in zip(out,refs[i],strict=True):
      delta=torch.where(got==want,0.,(got.float()-want.float()).abs())
      metrics.append(dict(max_abs=float(delta.max()),outside_tolerance=int((~torch.isclose(got,want,atol=.05,rtol=.02)).sum())))
     events=json.loads((a.output/f'trace-{i}.json').read_text())['traceEvents']
     tasks=sum('::Task' in e.get('name','') for e in events);cpu=sum(e.get('name')=='run_by_cpu' for e in events)
     coverage=execution_plan_coverage(model.plan,events)
     report['calls'].append(dict(case=i,errors=metrics,npu_tasks=tasks,cpu_routes=cpu,coverage=coverage));save()
     if not tasks or cpu or coverage['unknown_graphs'] or coverage['npu_compute_status']!='confirmed' or any(m['outside_tolerance'] for m in metrics):raise ValueError('Native numerical/trace gate failed')
  report['state']='native_region_validated';report['consumer_compile_calls']=0
except BaseException as error:
 report.update(state='failed',error_type=type(error).__name__,error=str(error));save();raise
save();print(json.dumps(report))
