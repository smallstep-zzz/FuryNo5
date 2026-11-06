"""Two typed stateless L2 rules. No native/NKI/Triton execution is implied."""
from dataclasses import asdict
import math
from ..io import InputError

FAMILIES={'gated_mlp','conv_bn_relu'}

def supports(c,p=None):
 a=c['attributes'];f=c['family']
 if f not in FAMILIES:return False,'no typed L2 builder'
 if c.get('state')!='stateless':return False,'state restoration not implemented'
 if c['inputs'][0]['dtype'] not in ('bfloat16','float32'):return False,'precision contract not implemented'
 if a.get('residual') or a.get('norm'):return False,'residual/pre-norm is a separate query and builder'
 if p and (p.separate_bias or p.flatten or p.explicit_pad or p.decomposition):return False,'unimplemented transform for L2 rule'
 if p and (f=='gated_mlp' and p.fold_bn or f=='conv_bn_relu' and (p.pack_gate or p.split!=1 or p.fold_bn and p.partitioned)):return False,'incompatible L2 plan'
 if f=='gated_mlp':
  if a.get('activation')!='silu':return False,'activation must remain SiLU'
  if min(a['hidden'],a['intermediate'],a['rows'])<1:return False,'positive dimensions required'
 else:
  if a.get('training') or not a.get('running_statistics'):return False,'eval BN and running statistics required'
  if a['eps']<=0:return False,'positive epsilon required'
 return True,None


def propose(c):
 from .rules import SchedulePlan
 ok,why=supports(c)
 if not ok:raise InputError(why)
 if c['family']=='gated_mlp':
  return [SchedulePlan(),SchedulePlan(pack_gate=True),SchedulePlan(partitioned=True),
          SchedulePlan(pack_gate=True,partitioned=True),SchedulePlan(split=2),SchedulePlan(pack_gate=True,split=2)]
 return [SchedulePlan(),SchedulePlan(fold_bn=True),SchedulePlan(partitioned=True)]


def cnn_args(c,args):
 x,w,*rest=args
 if c['attributes']['bias']:bias=rest.pop(0)
 else:bias=None
 mean,var,gamma,beta=rest
 return x,w,bias,mean,var,gamma,beta


def oracle(c,args):
 """Independent high precision accumulation with declared intermediate I/O rounding."""
 import torch
 import torch.nn.functional as F
 dtype=args[0].dtype;a=c['attributes']
 if c['family']=='gated_mlp':
  x,wg,wu,wd=args;g=(x.double()@wg.double().t()).to(dtype);u=(x.double()@wu.double().t()).to(dtype)
  activated=(g.double()*torch.sigmoid(g.double())).to(dtype);p=(activated.double()*u.double()).to(dtype)
  y=(p.double()@wd.double().t()).to(dtype)
  return y,{'g':g,'u':u,'p':p,'y':y}
 x,w,b,mean,var,gamma,beta=cnn_args(c,args)
 z=F.conv2d(x.double(),w.double(),None if b is None else b.double(),stride=a['stride'],padding=a['padding'],groups=a['groups']).to(dtype)
 shape=(1,-1,1,1);y=((z.double()-mean.double().reshape(shape))*torch.rsqrt(var.double().reshape(shape)+a['eps'])*gamma.double().reshape(shape)+beta.double().reshape(shape)).to(dtype).relu()
 return y,{'z':z,'y':y}


def runtime_args(c,p,args):
 import torch
 if c['family']=='gated_mlp' and p.pack_gate:
  x,wg,wu,wd=args;return (x,torch.cat((wg,wu),dim=0),wd)
 if c['family']=='conv_bn_relu' and p.fold_bn:
  from torch.nn.utils.fusion import fuse_conv_bn_weights
  x,w,b,mean,var,gamma,beta=cnn_args(c,args)
  fw,fb=fuse_conv_bn_weights(w.float(),None if b is None else b.float(),mean.float(),var.float(),c['attributes']['eps'],gamma.float(),beta.float())
  return (x,fw.detach().to(w.dtype),fb.detach().to(w.dtype))
 return tuple(args)


def stages(c,p):
 import torch
 from torch import nn
 import torch.nn.functional as F
 a=c['attributes'];f=c['family']
 class Gate(nn.Module):
  def forward(self,*args):
   x=args[0]
   if p.pack_gate:
    v=F.linear(x,args[1]);return v[...,:a['intermediate']],v[...,a['intermediate']:]
   return F.linear(x,args[1]),F.linear(x,args[2])
 class Activate(nn.Module):
  def forward(self,g,u):return F.silu(g.float()).to(g.dtype)*u
 class Down(nn.Module):
  def forward(self,x,w):
   if p.split==1:return F.linear(x,w)
   step=math.ceil(a['hidden']/p.split)
   return torch.cat([F.linear(x,w[i:i+step]) for i in range(0,a['hidden'],step)],dim=-1)
 class Conv(nn.Module):
  def forward(self,*args):
   x,w=args[:2];b=args[2] if p.fold_bn or a['bias'] else None
   return F.conv2d(x,w,b,stride=a['stride'],padding=a['padding'],groups=a['groups'])
 class BNRelu(nn.Module):
  def forward(self,z,mean,var,gamma,beta):
   shape=(1,-1,1,1);v=(z.float()-mean.float().reshape(shape))*torch.rsqrt(var.float().reshape(shape)+a['eps'])
   return (v*gamma.float().reshape(shape)+beta.float().reshape(shape)).to(z.dtype).relu()
 class Whole(nn.Module):
  def __init__(self):
   super().__init__();self.gate=Gate();self.activate=Activate();self.down=Down();self.conv=Conv();self.bn=BNRelu()
  def forward(self,*args):
   if f=='gated_mlp':
    g,u=self.gate(*args[:2 if p.pack_gate else 3]);return self.down(self.activate(g,u),args[-1])
   z=self.conv(*args[:3 if p.fold_bn or a['bias'] else 2])
   if p.fold_bn:return z.relu()
   return self.bn(z,*args[3 if a['bias'] else 2:])
 if not p.partitioned:return [(Whole(),[f'i{i}' for i in range(3 if p.fold_bn or f=='gated_mlp' and p.pack_gate else (4 if f=='gated_mlp' else (7 if a['bias'] else 6)))],['y'])]
 if f=='gated_mlp':return [(Gate(),['i0','i1'] if p.pack_gate else ['i0','i1','i2'],['g','u']),
    (Activate(),['g','u'],['p']),(Down(),['p','i2' if p.pack_gate else 'i3'],['y'])]
 offset=3 if a['bias'] else 2
 return [(Conv(),[f'i{i}' for i in range(offset)],['z']),(BNRelu(),['z',*[f'i{i}' for i in range(offset,offset+4)]],['y'])]


def validate(c,p,args,expected):
 import torch
 ok,reason=supports(c,p)
 if not ok:raise InputError(reason)
 runtime=runtime_args(c,p,args);values={f'i{i}':v for i,v in enumerate(runtime)}
 for module,inputs,outputs in stages(c,p):
  value=module(*[values[n] for n in inputs]);value=list(value) if isinstance(value,(tuple,list)) else [value];values.update(zip(outputs,value))
 tolerance=c['precision']
 if not torch.allclose(values['y'].float(),expected.float(),atol=tolerance['atol'],rtol=tolerance['rtol']):raise InputError('L2 candidate violates independent oracle')
 return runtime


def features(c,p):
 from .features import FEATURES
 import math
 a=c['attributes'];x=c['inputs'][0];unit=2 if x['dtype']=='bfloat16' else 4;f=dict.fromkeys(FEATURES,0)
 f.update(input_rank=len(x['shape']),input_dtype_code=1 if unit==2 else 2,output_dtype_code=1 if unit==2 else 2,
          logical_read_bytes=sum(math.prod(v['shape'])*unit for v in c['inputs']),logical_write_bytes=math.prod(c['outputs'][0]['shape'])*unit,**{k:int(v) for k,v in asdict(p).items()})
 if c['family']=='gated_mlp':
  m,k,n=a['rows'],a['hidden'],a['intermediate'];f.update(family_code=10,m=m,k=k,n=n,batch=1,useful_flops=6*m*k*n+7*m*n,source_op_count=5+p.split-1,
   graph_submission_count=3 if p.partitioned else 1,materialize_bytes=6*m*n*unit if p.partitioned else 0,concat_bytes=2*m*k*unit if p.split>1 else 0)
 else:
  out=c['outputs'][0]['shape'];size=math.prod(out);conv=2*size*a['in_channels']*a['kernel']**2//a['groups']
  f.update(family_code=11,m=size//a['out_channels'],n=a['out_channels'],k=a['in_channels']*a['kernel']**2//a['groups'],batch=x['shape'][0],channels=a['in_channels'],height=x['shape'][2],width=x['shape'][3],groups=a['groups'],kernel_h=a['kernel'],kernel_w=a['kernel'],useful_flops=conv+6*size,source_op_count=2 if p.fold_bn else 9,graph_submission_count=2 if p.partitioned else 1,materialize_bytes=2*size*unit if p.partitioned else 0)
 f['scratch_bytes']=f['logical_write_bytes']+f['materialize_bytes']+f['concat_bytes'];return f

class RuleBundle:
 """Reusable semantic adapter; shape-specific NPU acceptance remains separate."""
 backend='torch_runnable'
 version='typed-L2-v1'
 def __init__(self,family):
  if family not in FAMILIES:raise InputError('No typed RuleBundle for family')
  self.family=family
  self.catalog_ids=['P01'] if family=='conv_bn_relu' else ['F04','G01']
 def supports(self,contract,plan=None):
  return (False,'family mismatch') if contract['family']!=self.family else supports(contract,plan)
 def propose(self,contract):return propose(contract)
 def validate(self,contract,plan,args,expected):
  ok,why=self.supports(contract,plan)
  if not ok:raise InputError(why)
  return validate(contract,plan,args,expected)
 def lower(self,contract,plan,args,*,runtime=None):
  ok,why=self.supports(contract,plan)
  if not ok:raise InputError(why)
  return {'args':runtime if runtime is not None else runtime_args(contract,plan,args),'stages':stages(contract,plan),'backend':self.backend,'native':False}
