"""Internal singleton-axis strides are value-equivalent, not external ABI changes."""
import argparse
import torch
from feature_acceptance import run_cases

class Matmul(torch.nn.Module):
    def forward(self,a,b):return a.transpose(0,1)@b.transpose(0,1)

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);a=p.parse_args()
    torch.manual_seed(17)
    args=tuple(torch.randn(s,dtype=torch.bfloat16) for s in ((2,1,4,8),(2,1,8,4)))
    rows=run_cases([{'name':'internal_unit_axis_stride','model':Matmul(),'inputs':args,
                    'tolerance':{'atol':.002,'rtol':.01}}],a.out)
    raise SystemExit(0 if all(r['status']=='passed' for r in rows) else 1)

if __name__=='__main__':main()
