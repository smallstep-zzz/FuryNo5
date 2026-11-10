"""Shared padding-mask and guarded static-index graph acceptance."""
import argparse,torch
from feature_acceptance import run_cases
class Mask(torch.nn.Module):
 def __init__(self,dtype):super().__init__();self.dtype=dtype
 def forward(self,mask):
  b,k=mask.shape;boolean=mask.to(torch.bool)
  batch=torch.arange(b).view(b,1,1,1);key=torch.arange(k).view(1,1,1,k);query=torch.arange(k).view(1,1,k,1)
  guard=query.new_ones([],dtype=torch.bool)&(query>=0)
  condition=(guard&boolean[batch,key]).expand(b,-1,k,k)
  return torch.ops.aten.where.ScalarOther(condition,torch.zeros([],dtype=self.dtype),torch.finfo(self.dtype).min)
class Lookup(torch.nn.Module):
 def __init__(self):
  super().__init__();self.words=torch.nn.Parameter(torch.randn(32,8,dtype=torch.bfloat16),requires_grad=False)
  self.positions=torch.nn.Parameter(torch.randn(32,8,dtype=torch.bfloat16),requires_grad=False)
  self.register_buffer('position_ids',torch.arange(32).view(1,32),persistent=False)
 def forward(self,ids):
  return torch.nn.functional.embedding(ids,self.words)+torch.nn.functional.embedding(self.position_ids[:,:ids.shape[1]],self.positions)
class Constant(torch.nn.Module):
 def forward(self,x):return x+1,torch.full([],7.,dtype=torch.float32)
def main():
 p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--cases',nargs='+');a=p.parse_args();torch.manual_seed(432);cases=[]
 mask=torch.tensor([[1,0,-1,2],[0,1,-2147483648,2147483647]],dtype=torch.int32)
 for dtype in (torch.bfloat16,torch.float32):
  variants=[(mask.roll(i,-1),) for i in range(5)]
  cases.append({'name':'mask_'+str(dtype).split('.')[-1],'model':Mask(dtype),'inputs':(mask,),'variants':variants,'tolerance':{'atol':0,'rtol':0}})
 ids=torch.arange(8,dtype=torch.int32).view(1,8)
 cases.append({'name':'guarded_embedding','model':Lookup(),'inputs':(ids,), 'variants':[((ids+i)%32,) for i in range(5)],'tolerance':{'atol':0,'rtol':0},'guard_target':'position_ids'})
 cases.append({'name':'scalar_preparation','model':Constant(),'inputs':(torch.ones(2,4),),'tolerance':{'atol':0,'rtol':0}})
 if a.cases:cases=[c for c in cases if c['name'] in a.cases]
 assert cases
 rows=run_cases(cases,a.out);raise SystemExit(0 if all(r['status']=='passed' for r in rows) else 1)
if __name__=='__main__':main()
