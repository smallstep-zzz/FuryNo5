"""Shared layout inheritance, literal integer preparation and static lookup."""
import argparse
import torch
from feature_acceptance import run_cases

class Layout(torch.nn.Module):
 def forward(self,x,b):return (x.transpose(1,2)+b)+b
class Lookup(torch.nn.Module):
 def __init__(self):
  super().__init__();self.weight=torch.nn.Parameter(torch.randn(16,8,dtype=torch.bfloat16),requires_grad=False)
 def forward(self,x):
  ids=torch.arange(4).unsqueeze(0).repeat(1,1)
  return self.weight[ids]+x
class StaticMask(torch.nn.Module):
 def forward(self,x):
  ids=torch.arange(x.shape[-1]).unsqueeze(0).repeat(1,1)
  groups=torch.cumsum(torch.diff(ids,prepend=ids[:,:1]-1)!=1,-1)
  condition=(ids[:,None,:,None]>=ids[:,None,None,:])&(groups[:,None,:,None]==groups[:,None,None,:])
  return x+torch.where(condition,torch.zeros((),dtype=x.dtype),-10000.)
def main():
 p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--cases',nargs='+');p.add_argument('--mask-length',type=int,default=1);a=p.parse_args();torch.manual_seed(19)
 cases=[('layout',Layout(),(torch.randn(2,8,4,dtype=torch.bfloat16),torch.randn(8,dtype=torch.bfloat16))),
        ('lookup',Lookup(),(torch.randn(1,4,8,dtype=torch.bfloat16),)),
        ('static_mask',StaticMask(),(torch.randn(1,1,a.mask_length,a.mask_length,dtype=torch.bfloat16),))]
 if a.cases:cases=[c for c in cases if c[0] in a.cases]
 assert cases
 rows=run_cases([{'name':n,'model':m,'inputs':v,'tolerance':{'atol':0,'rtol':0}} for n,m,v in cases],a.out)
 raise SystemExit(0 if all(r['status']=='passed' for r in rows) else 1)
if __name__=='__main__':main()
