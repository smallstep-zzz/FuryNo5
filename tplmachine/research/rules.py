"""Parameterized, composable semantic-preserving graph rules owned by TPLMachine."""
from dataclasses import dataclass,asdict
import itertools
import math
from ..io import digest,InputError

@dataclass(frozen=True)
class SchedulePlan:
    split: int=1
    separate_bias: bool=False
    flatten: bool=False
    explicit_pad: bool=False
    decomposition: bool=False
    pack_gate: bool=False
    fold_bn: bool=False
    partitioned: bool=False
    def identity(self):return digest(asdict(self))

RULES={
 'split':{'families':['linear','conv2d'],'precondition':'independent output channels; conv groups=1','effect':'same outputs; slices + concat','backend':'public core ATen'},
 'bias':{'families':['linear'],'precondition':'bias present; no low-precision intermediate rounding','effect':'linear(x,w)+bias','backend':'public core ATen'},
 'flatten':{'families':['linear'],'precondition':'rank>2; contiguous semantic shape','effect':'reshape prefix to M; restore outputs','backend':'public core ATen'},
 'pad':{'families':['conv2d'],'precondition':'zero padding; symmetric integer padding','effect':'explicit constant pad then no conv padding','backend':'public core ATen'},
 'decompose':{'families':['layer_norm','group_norm','softmax'],'precondition':'fixed precision/oracle contract','effect':'public arithmetic decomposition','backend':'public core ATen'},
}

def propose(contract,max_plans=32):
    if contract['family'] in ('gated_mlp','conv_bn_relu'):
        from .l2_rules import propose as l2_propose
        return l2_propose(contract)
    family=contract['family'];a=contract['attributes'];shape=contract['inputs'][0]['shape']
    possibilities={'split':[1],'separate_bias':[False],'flatten':[False],'explicit_pad':[False],'decomposition':[False]}
    if family in ('linear','conv2d','conv1d','batched_matmul') and (family in ('linear','batched_matmul') or a['groups']==1):possibilities['split']=[1,2,4]
    if family=='linear':
        # Low-precision matmul rounds before addition, unlike fused linear bias.
        if a.get('bias') and contract['inputs'][0]['dtype'] not in ('bfloat16','float16'):possibilities['separate_bias']=[False,True]
        if len(shape)>2:possibilities['flatten']=[False,True]
    if family=='layout_materialize':possibilities['flatten']=[False,True]
    if family in ('conv2d','conv1d') and any(a['padding']):possibilities['explicit_pad']=[False,True]
    if family in ('layer_norm','group_norm','batch_norm','softmax'):possibilities['decomposition']=[False,True]
    plans=[];seen=set()
    for values in itertools.product(*possibilities.values()):
        plan=SchedulePlan(**dict(zip(possibilities,values)))
        if plan.split>1:
            n=a['out_features'] if family=='linear' else (contract['inputs'][1]['shape'][-1] if family=='batched_matmul' else a['out_channels'])
            if n<plan.split:continue
        key=plan.identity()
        if key not in seen:plans.append(plan);seen.add(key)
        if len(plans)>=max_plans:break
    return plans


def build(contract,plan):
    import torch
    from torch import nn
    import torch.nn.functional as F
    family=contract['family'];a=contract['attributes']
    if family=='linear' and a['bias'] and plan.separate_bias and contract['inputs'][0]['dtype'] in ('bfloat16','float16'):
        raise InputError('separate_bias changes low-precision linear rounding before bias addition')
    class Candidate(nn.Module):
        def forward(self,*args):
            x=args[0]
            if family=='linear':
                w=args[1];bias=args[2] if a['bias'] else None;original=x.shape
                if plan.flatten:x=x.reshape(-1,original[-1])
                step=math.ceil(a['out_features']/plan.split);parts=[]
                for start in range(0,a['out_features'],step):
                    wb=w[start:start+step];bb=None if bias is None else bias[start:start+step]
                    y=F.linear(x,wb,None if plan.separate_bias else bb)
                    if plan.separate_bias and bb is not None:y=y+bb
                    parts.append(y)
                y=parts[0] if len(parts)==1 else torch.cat(parts,dim=-1)
                return y.reshape(*original[:-1],a['out_features']) if plan.flatten else y
            if family=='layout_materialize':
                return x.reshape(-1).reshape(x.shape) if plan.flatten else x.contiguous()
            if family=='batched_matmul':
                rhs=args[1];n=rhs.shape[-1];step=math.ceil(n/plan.split)
                return torch.cat([torch.matmul(x,rhs[...,i:i+step]) for i in range(0,n,step)],dim=-1)
            if family=='conv1d':
                w=args[1];bias=args[2] if a['bias'] else None;p=tuple(a['padding'])
                if plan.explicit_pad:x=F.pad(x,(p[0],p[0]));p=(0,)
                if plan.split==1:return F.conv1d(x,w,bias,tuple(a['stride']),p,tuple(a['dilation']),a['groups'])
                step=math.ceil(a['out_channels']/plan.split)
                return torch.cat([F.conv1d(x,w[i:i+step],None if bias is None else bias[i:i+step],tuple(a['stride']),p,tuple(a['dilation']),1) for i in range(0,a['out_channels'],step)],dim=1)
            if family=='conv2d':
                w=args[1];bias=args[2] if a['bias'] else None;p=tuple(a['padding'])
                if plan.explicit_pad:x=F.pad(x,(p[1],p[1],p[0],p[0]));p=(0,0)
                if plan.split==1:return F.conv2d(x,w,bias,tuple(a['stride']),p,tuple(a['dilation']),a['groups'])
                step=math.ceil(a['out_channels']/plan.split)
                return torch.cat([F.conv2d(x,w[i:i+step],None if bias is None else bias[i:i+step],tuple(a['stride']),p,tuple(a['dilation']),1) for i in range(0,a['out_channels'],step)],dim=1)
            if family in ('layer_norm','group_norm'):
                w=args[1] if a.get('affine') else None;b=args[2] if a.get('affine') else None
                channel_axis=a.get('channel_axis') if family=='layer_norm' else None
                if not plan.decomposition:
                    if family=='layer_norm':
                        value=x.movedim(channel_axis,-1) if channel_axis is not None else x
                        value=F.layer_norm(value,tuple(a['normalized_shape']),w,b,a['eps'])
                        return value.movedim(-1,channel_axis) if channel_axis is not None else value
                    return F.group_norm(x,a['num_groups'],w,b,a['eps'])
                # Canonical trailing 2D reduction avoids conflicting SDK axis labels
                # between NCHW reduction/broadcast branches. Packing remains on NPU.
                channel_shape=None
                if channel_axis is not None:
                    moved=x.movedim(channel_axis,-1);channel_shape=moved.shape
                    xf=moved.reshape(-1,moved.shape[-1]).float()
                else:xf=x.float()
                if family=='group_norm':xf=xf.reshape(x.shape[0],a['num_groups'],-1);dims=(-1,)
                else:dims=(-1,) if channel_axis is not None else tuple(range(x.ndim-len(a['normalized_shape']),x.ndim))
                mean=xf.mean(dims,keepdim=True);center=xf-mean;var=(center*center).mean(dims,keepdim=True)
                y=center*torch.rsqrt(var+a['eps'])
                if family=='group_norm':
                    y=y.reshape(x.shape);affine_shape=(1,x.shape[1],*([1]*(x.ndim-2)))
                    if w is not None:y=y*w.reshape(affine_shape).float()+b.reshape(affine_shape).float()
                elif w is not None:y=y*w.float()+b.float()
                if channel_shape is not None:y=y.reshape(channel_shape).movedim(-1,channel_axis)
                return y.to(x.dtype)
            if family=='batch_norm':
                mean,var=args[1],args[2];w=args[3] if a['affine'] else None;b=args[4] if a['affine'] else None
                if not plan.decomposition:return F.batch_norm(x,mean,var,w,b,False,0.,a['eps'])
                shape=(1,x.shape[1],*([1]*(x.ndim-2)));y=(x.float()-mean.reshape(shape).float())*torch.rsqrt(var.reshape(shape).float()+a['eps'])
                if w is not None:y=y*w.reshape(shape).float()+b.reshape(shape).float()
                return y.to(x.dtype)
            if family=='softmax':
                if not plan.decomposition:return torch.softmax(x,a['dim'])
                xf=x.float();e=torch.exp(xf-xf.amax(a['dim'],keepdim=True));return (e/e.sum(a['dim'],keepdim=True)).to(x.dtype)
            raise NotImplementedError('missing RuleBundle: '+family)
    return Candidate()
