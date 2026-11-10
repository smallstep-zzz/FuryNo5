"""Metadata-specialized high-rank contractions and stable softmax qualification."""
import argparse,torch
from feature_acceptance import run_cases
class Matmul(torch.nn.Module):
 def forward(self,a,b):return torch.matmul(a,b)
class Softmax(torch.nn.Module):
 def __init__(self,axis,dtype=None):super().__init__();self.axis=axis;self.dtype=dtype
 def forward(self,x):return torch.softmax(x,dim=self.axis,dtype=self.dtype)
def main():
 p=argparse.ArgumentParser();p.add_argument('--out',required=True);a=p.parse_args();torch.manual_seed(527);cases=[]
 for name,left,right in [('qk',(1,12,16,32),(1,12,32,16)),('av',(1,12,16,16),(1,12,16,32)),('rank5',(1,2,3,4,8),(1,2,3,8,6))]:
  args=tuple(torch.randn(s,dtype=torch.bfloat16) for s in (left,right))
  cases.append({'name':name,'model':Matmul(),'inputs':args,'tolerance':{'atol':.002,'rtol':.01}})
 for name,dtype,output,axis,shape in [('softmax_bf16',torch.bfloat16,None,-1,(1,12,16,16)),('softmax_to_fp32',torch.bfloat16,torch.float32,-1,(1,12,16,16)),('softmax_fp32',torch.float32,None,1,(2,4,8)),('softmax_rounding',torch.float32,torch.bfloat16,-1,(2,4,8))]:
  x=torch.randn(shape,dtype=dtype);variants=[]
  for i in range(5):
   v=x+i*.125
   if i==1:v[...,0]=float('-inf')
   if i==2:v.fill_(float('-inf'))
   if i==3:v[...,0]=70000;v[...,-1]=-70000
   if i==4:v[...,0]=float('nan')
   variants.append((v,))
  tolerance={'atol':.002,'rtol':.01} if (output or dtype)==torch.bfloat16 else {'atol':2e-6,'rtol':3e-5}
  cases.append({'name':name,'model':Softmax(axis,output),'inputs':(x,), 'variants':variants,'tolerance':tolerance})
 rows=run_cases(cases,a.out)
 raise SystemExit(0 if all(r['status']=='passed' for r in rows) else 1)
if __name__=='__main__':main()
