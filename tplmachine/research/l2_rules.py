"""Two typed stateless L2 rules. No native/NKI/Triton execution is implied."""
from dataclasses import asdict
import math
from ..io import InputError

FAMILIES={'gated_mlp','conv_bn_relu'}

def compare(actual,expected,tolerance):
 import torch
 actual=actual.detach().cpu().float();expected=expected.detach().cpu().float()
 delta=(actual-expected).abs();bad=(~torch.isclose(actual,expected,atol=tolerance['atol'],rtol=tolerance['rtol']) | ~torch.isfinite(actual) | ~torch.isfinite(expected))
 indices=bad.flatten().nonzero().flatten();first=int(indices[0]) if len(indices) else None
 finite=torch.isfinite(delta);values=delta[finite]
 return {'passed':not bool(bad.any()),'mismatches':int(bad.sum()),'elements':actual.numel(),
         'max_abs':float(values.max()) if values.numel() else None,'rms':float(values.square().mean().sqrt()) if values.numel() else None,
         'nonfinite_errors':int((~finite).sum()),'first_flat_index':first,
         'first_actual':float(actual.flatten()[first]) if first is not None and bool(torch.isfinite(actual.flatten()[first])) else None,
         'first_expected':float(expected.flatten()[first]) if first is not None and bool(torch.isfinite(expected.flatten()[first])) else None,
         'tolerance':tolerance}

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
 if c['family']=='gated_mlp':
  x,wg,wu,wd=args;head=(x,torch.cat((wg,wu),dim=0)) if p.pack_gate else (x,wg,wu)
  if p.split>1:return (*head,*wd.split(math.ceil(c['attributes']['hidden']/p.split),dim=0))
  return (*head,wd)
 if c['family']=='conv_bn_relu' and (p.fold_bn or c['inputs'][0]['dtype']=='float32'):
  x,w,b,mean,var,gamma,beta=cnn_args(c,args)
  if p.fold_bn:
   from torch.nn.utils.fusion import fuse_conv_bn_weights
   w,b=fuse_conv_bn_weights(w.float(),None if b is None else b.float(),mean.float(),var.float(),c['attributes']['eps'],gamma.float(),beta.float())
  # Static weight packing only; dynamic image patches stay on the NPU.
  groups=c['attributes']['groups'];cout=w.shape[0]//groups
  planes=tuple(w[g*cout:(g+1)*cout,:,i,j].detach().float().contiguous() for g in range(groups) for i in range(w.shape[2]) for j in range(w.shape[3]))
  tail=(() if b is None else (b.detach().float(),))+(() if p.fold_bn else (mean,var,gamma,beta))
  return (x,*planes,*tail)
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
 class GatedProduct(nn.Module):
  def forward(self,x,wg,wu):
   g,u=Gate()(x,wg,wu);return Activate()(g,u)
 class PackedGatedProduct(nn.Module):
  def forward(self,x,w):
   g,u=Gate()(x,w);return Activate()(g,u)
 class LinearPart(nn.Module):
  def forward(self,x,w):return F.linear(x,w)
 class Join(nn.Module):
  def forward(self,*parts):return torch.cat(parts,dim=-1)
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
   if p.fold_bn:return z.to(args[0].dtype).relu()
   return self.bn(z,*args[3 if a['bias'] else 2:])
 if f=='conv_bn_relu' and (p.fold_bn or c['inputs'][0]['dtype']=='float32'):
  n,channels,h,width=c['inputs'][0]['shape'];kh=a['kernel'];groups=a['groups'];cin=channels//groups;cout=a['out_channels']//groups
  oh=(h+2*a['padding']-kh)//a['stride']+1;ow=(width+2*a['padding']-kh)//a['stride']+1;count=groups*kh*kh;has_bias=p.fold_bn or a['bias']
  class ConvPiece(nn.Module):
   def __init__(self,group,i,j):super().__init__();self.group=group;self.i=i;self.j=j
   def forward(self,x):
    padded=F.pad(x.float(),(a['padding'],)*4)
    patch=padded[:,self.group*cin:(self.group+1)*cin,self.i:self.i+oh*a['stride']:a['stride'],self.j:self.j+ow*a['stride']:a['stride']].permute(0,2,3,1).reshape(-1,cin)
    return patch
  class CastInput(nn.Module):
   def forward(self,x):return x.float()
  class SumConv(nn.Module):
   def forward(self,*args):
    parts=[]
    for group in range(groups):
     value=args[group*kh*kh]
     for i in range(1,kh*kh):value=value+args[group*kh*kh+i]
     parts.append(value)
    joined=parts[0] if groups==1 else torch.cat(parts,dim=-1)
    if has_bias:joined=joined+args[count]
    return joined.reshape(n,oh,ow,a['out_channels']).permute(0,3,1,2)
  class SumBN(nn.Module):
   def __init__(self):super().__init__();self.sum=SumConv();self.bn=BNRelu()
   def forward(self,*args):
    offset=count+int(has_bias);z=self.sum(*args[:offset])
    if p.fold_bn:return z.to(getattr(torch,c['inputs'][0]['dtype'])).relu()
    return self.bn(z,*args[offset:])
  names=[f'c{i}' for i in range(count)];cast_input=c['inputs'][0]['dtype']=='bfloat16'
  result=[(CastInput(),['i0'],['image_fp32'])] if cast_input else [];image='image_fp32' if cast_input else 'i0'
  for group in range(groups):
   for i in range(kh):
    for j in range(kh):
     index=group*kh*kh+i*kh+j;patch_name=f'patch{index}'
     result.extend([(ConvPiece(group,i,j),[image],[patch_name]),(LinearPart(),[patch_name,f'i{index+1}'],[names[index]])])
  inputs=names+([f'i{count+1}'] if has_bias else []);offset=count+1+int(has_bias)
  stats=[] if p.fold_bn else [f'i{i}' for i in range(offset,offset+4)]
  if p.partitioned:return result+[(SumConv(),inputs,['z']),(BNRelu(),['z',*stats],['y'])]
  return result+[(SumBN(),inputs+stats,['y'])]
 # Real program boundaries avoid fused output-alias failures. Their full cost
 # remains in the whole-layer measurement and graph_submission_count feature.
 if f=='gated_mlp' and p.split>1:
  if p.pack_gate:
   result=[(PackedGatedProduct(),['i0','i1'],['p'])];offset=2
  else:result=[(GatedProduct(),['i0','i1','i2'],['p'])];offset=3
  count=math.ceil(a['hidden']/math.ceil(a['hidden']/p.split));names=[f'd{i}' for i in range(count)]
  return result+[(LinearPart(),['p',f'i{offset+i}'],[name]) for i,name in enumerate(names)]+[(Join(),names,['y'])]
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
 check=compare(values['y'],expected,tolerance)
 if not check['passed']:raise InputError('L2 candidate violates independent oracle: '+str(check))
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
  if p.split>1:
   f['graph_submission_count']=math.ceil(k/math.ceil(k/p.split))+2
   f['materialize_bytes']=(2*m*n+2*m*k)*unit
 else:
  out=c['outputs'][0]['shape'];size=math.prod(out);conv=2*size*a['in_channels']*a['kernel']**2//a['groups']
  f.update(family_code=11,m=size//a['out_channels'],n=a['out_channels'],k=a['in_channels']*a['kernel']**2//a['groups'],batch=x['shape'][0],channels=a['in_channels'],height=x['shape'][2],width=x['shape'][3],groups=a['groups'],kernel_h=a['kernel'],kernel_w=a['kernel'],useful_flops=conv+6*size,source_op_count=2 if p.fold_bn else 9,graph_submission_count=2 if p.partitioned else 1,materialize_bytes=2*size*unit if p.partitioned else 0)
  f['explicit_patch_bytes']=size//a['out_channels']*a['in_channels']*a['kernel']**2*4 if x['dtype']=='float32' or p.fold_bn else 0
  if x['dtype']=='float32' or p.fold_bn:
   f['graph_submission_count']=2*a['groups']*a['kernel']**2+1+int(p.partitioned)+int(x['dtype']=='bfloat16')
   f['materialize_bytes']+=a['kernel']**2*size*4
 f['scratch_bytes']=f['logical_write_bytes']+f['materialize_bytes']+f['concat_bytes']+f.get('explicit_patch_bytes',0);return f

class RuleBundle:
 """Reusable semantic adapter; shape-specific NPU acceptance remains separate."""
 backend='torch_runnable'
 version='typed-L2-v2'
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
