"""Representative shared layout/tuple/functional-update contracts."""
import argparse
import torch
from feature_acceptance import run_cases

class View(torch.nn.Module):
 def forward(self,x):return torch.ops.aten._unsafe_view.default(x,[2,12])*2
class Squeeze(torch.nn.Module):
 def forward(self,x):return x.squeeze(1)*2
class Split(torch.nn.Module):
 def forward(self,x):
  a,b=x.split([3,5],dim=-1)
  return a*2,b*2
class AlignedSplit(torch.nn.Module):
 def forward(self,x):
  a,b=x.split([4,4],dim=-1)
  return a*2,b*2
class Update(torch.nn.Module):
 def __init__(self,op):super().__init__();self.op=op
 def forward(self,x,y):
  if self.op=='copy':return torch.ops.aten.copy.default(x,y)
  if self.op=='select':return torch.select_scatter(x,y,dim=1,index=1)
  return torch.slice_scatter(x,y,dim=1,start=1,end=3)

def main():
 p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--cases',nargs='+');p.add_argument('--compile-workers',type=int,default=4);a=p.parse_args();torch.manual_seed(73)
 cases=[]
 for dtype in (torch.bfloat16,torch.float32):
  for name,model,shapes in [('view',View(),[(2,3,4)]),('squeeze',Squeeze(),[(2,1,3,4)]),
    ('split',Split(),[(2,8)]),('split_aligned',AlignedSplit(),[(2,8)]),('copy',Update('copy'),[(2,3,7),(2,3,7)]),
    ('select',Update('select'),[(2,3,7),(2,7)]),('slice',Update('slice'),[(2,5,7),(2,2,7)])]:
   cases.append({'name':name+'_'+str(dtype).split('.')[-1],'model':model,
    'inputs':tuple(torch.randn(s,dtype=dtype) for s in shapes),'tolerance':{'atol':0,'rtol':0}})
 if a.cases:cases=[c for c in cases if c['name'] in a.cases]
 assert cases
 rows=run_cases(cases,a.out,compile_workers=a.compile_workers)
 raise SystemExit(0 if all(r['status']=='passed' for r in rows) else 1)
if __name__=='__main__':main()
