"""Try the installed official eager update path before custom-kernel escalation."""
import argparse,json,time
from pathlib import Path
import torch
import furiosa.torch as sdk
from furiosa.torch.config import set_cpu_fallback
from furiosa.torch.profiler import Profiler
from fxbex.settings import npu_lock

def main():
 p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--operation');p.add_argument('--index',type=int);a=p.parse_args()
 root=Path(a.out);root.mkdir(parents=True,exist_ok=False);rows=[]
 sdk.set_fusion(8);sdk.set_mesh_kind(sdk.MeshKind.Single());set_cpu_fallback(False)
 with npu_lock():
  x=torch.arange(16*64*64,dtype=torch.float32).reshape(1,16,1,64,64)/1024
  device=x.to('furiosa:0')
  cases=[('select_scatter',0),('slice_scatter',0)]+[('select_via_slice_scatter',i) for i in (0,31,-1)]
  if a.operation:cases=[c for c in cases if c[0]==a.operation]
  if a.index is not None:cases=[c for c in cases if c[1]==a.index]
  if not cases:raise ValueError('no matching diagnostic contract')
  for name,index in cases:
   selected=name!='slice_scatter';src=torch.ones((1,16,1,64) if selected else (1,16,1,1,64))
   position=index%x.shape[3]
   if name=='select_scatter':op=lambda z,v:torch.select_scatter(z,v,dim=3,index=index)
   elif name=='slice_scatter':op=lambda z,v:torch.slice_scatter(z,v,dim=3,start=position,end=position+1)
   else:op=lambda z,v:torch.slice_scatter(z,v.unsqueeze(3),dim=3,start=position,end=position+1)
   expected=torch.select_scatter(x,src,dim=3,index=index) if selected else op(x,src)
   resident=src.to('furiosa:0');r={'operation':name,'index':index,'status':'failed','dtype':'float32','shape':list(x.shape)};start=time.perf_counter()
   try:
    trace=root/(name+'_'+str(index)+'.trace.json')
    with Profiler(str(trace)):actual=op(device,resident).cpu()
    torch.testing.assert_close(actual,expected,atol=0,rtol=0)
    r['numerically_exact']=True
    events=json.loads(trace.read_text())['traceEvents']
    tasks=sum('::Task' in e.get('name','') for e in events);cpu=sum('run_by_cpu' in e.get('name','') for e in events)
    assert tasks>0 and cpu==0,'missing NPU task or SDK CPU route'
    r.update(status='passed',npu_tasks=tasks,cpu_routes=cpu,numerically_exact=True)
   except Exception as error:r.update(error_type=type(error).__name__,error=str(error)[-1800:])
   r['seconds']=time.perf_counter()-start;rows.append(r)
   (root/'summary.json').write_text(json.dumps(rows,indent=2));print(json.dumps(r),flush=True)
  del resident,device
if __name__=='__main__':main()
