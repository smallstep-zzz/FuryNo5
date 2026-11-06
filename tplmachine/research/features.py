"""Precompile features cannot contain runtime timing, artifact IDs or model names."""
import math
from dataclasses import asdict
from collections import OrderedDict
from ..io import digest

FEATURES=('family_code','m','n','k','batch','input_rank','channels','height','width','groups','kernel_h','kernel_w',
 'split','separate_bias','flatten','explicit_pad','decomposition','source_op_count','graph_submission_count',
 'useful_flops','logical_read_bytes','logical_write_bytes','concat_bytes','materialize_bytes','scratch_bytes','tail','reduction_size')
FAMILY={'linear':1,'conv2d':2,'layer_norm':3,'group_norm':4,'softmax':5,'batch_norm':6,'batched_matmul':7,'layout_materialize':8,'conv1d':9}

def extract(contract,plan):
    if contract['family'] in ('gated_mlp','conv_bn_relu'):
        from .l2_rules import features as l2_features
        return l2_features(contract,plan)
    x=contract['inputs'][0];shape=x['shape'];a=contract['attributes'];family=contract['family'];unit=2 if x['dtype']=='bfloat16' else 4
    size=math.prod(shape);f={k:0 for k in FEATURES};f.update(family_code=FAMILY[family],batch=shape[0],input_rank=len(shape),**{k:int(v) for k,v in asdict(plan).items()})
    f['graph_submission_count']=1;f['logical_read_bytes']=sum(math.prod(v['shape'])*unit for v in contract['inputs']);f['logical_write_bytes']=math.prod(contract['outputs'][0]['shape'])*unit
    if family=='linear':
        m=math.prod(shape[:-1]);n=a['out_features'];k=shape[-1];chunk=math.ceil(n/plan.split);pieces=math.ceil(n/chunk)
        f.update(m=m,n=n,k=k,useful_flops=2*m*n*k,tail=(chunk*pieces-n),source_op_count=pieces+(pieces>1)+(pieces if plan.separate_bias else 0),concat_bytes=2*m*n*unit if pieces>1 else 0)
        f['logical_read_bytes']+=(pieces-1)*m*k*unit
    elif family in ('conv2d','conv1d'):
        batch,c,h,w=shape if family=='conv2d' else (shape[0],shape[1],1,shape[2]);out=contract['outputs'][0]['shape'];n=out[1];positions=math.prod(out)//n;kh,kw=a['kernel_size'] if family=='conv2d' else (1,a['kernel_size'][0]);k=c*kh*kw//a['groups'];pieces=plan.split
        f.update(m=positions,n=n,k=k,channels=c,height=h,width=w,groups=a['groups'],kernel_h=kh,kernel_w=kw,useful_flops=2*positions*n*k,
                 source_op_count=pieces+int(pieces>1)+int(plan.explicit_pad),concat_bytes=2*math.prod(out)*unit if pieces>1 else 0,
                 materialize_bytes=2*batch*c*((h+2*a['padding'][0])*(w+2*a['padding'][1]) if family=='conv2d' else w+2*a['padding'][0])*unit if plan.explicit_pad else 0)
        f['logical_read_bytes']+=(pieces-1)*size*unit
    elif family=='batched_matmul':
        m,k=shape[-2:];n=contract['inputs'][1]['shape'][-1];batch=math.prod(contract['outputs'][0]['shape'][:-2]);pieces=plan.split
        f.update(m=batch*m,n=n,k=k,useful_flops=2*batch*m*n*k,source_op_count=pieces+int(pieces>1),concat_bytes=2*math.prod(contract['outputs'][0]['shape'])*unit if pieces>1 else 0)
        f['logical_read_bytes']+=(pieces-1)*math.prod(shape)*unit
    elif family=='layout_materialize':
        f.update(m=size,n=1,k=1,source_op_count=2 if plan.flatten else 1,materialize_bytes=2*size*unit,useful_flops=0)
    elif family=='batch_norm':
        f.update(m=size,n=shape[1],k=1,channels=shape[1],useful_flops=6*size,source_op_count=8 if plan.decomposition else 1,materialize_bytes=4*size*4 if plan.decomposition else 0)
    else:
        reduction=math.prod(a['normalized_shape']) if family=='layer_norm' else (math.prod(shape[1:])//a['num_groups'] if family=='group_norm' else shape[a['dim']])
        f.update(m=size//reduction,n=reduction,k=1,reduction_size=reduction,useful_flops=size*(8 if family!='softmax' else 5),source_op_count=10 if plan.decomposition else 1,
                 materialize_bytes=size*4*4 if plan.decomposition else 0)
    f['scratch_bytes']=f['logical_write_bytes']+f['concat_bytes']+f['materialize_bytes']
    # Additional source features are retained without changing legacy predictor columns.
    def contiguous(spec):
        expected=1
        for size,stride in zip(reversed(spec['shape']),reversed(spec.get('stride',[]))):
            if size>1 and stride!=expected:return False
            expected*=size
        return len(spec.get('stride',[]))==len(spec['shape'])
    f.update(input_dtype_code={'bfloat16':1,'float32':2}.get(x['dtype'],0),
      output_dtype_code={'bfloat16':1,'float32':2}.get(contract['outputs'][0]['dtype'],0),
      operand_count=len(contract['inputs']),noncontiguous_operands=sum(not contiguous(v) for v in contract['inputs']),
      input_max_stride=max(x.get('stride',[0])),input_storage_offset=x.get('storage_offset',0),
      last_dim_bytes_mod_16=(shape[-1]*unit)%16,accumulation_dtype_code=2 if plan.decomposition else 0)
    f['logical_read_bytes']=sum(math.prod(v['shape'])*(2 if v['dtype']=='bfloat16' else 4) for v in contract['inputs'])+max(0,f['logical_read_bytes']-sum(math.prod(v['shape'])*unit for v in contract['inputs']))
    return f

class WorkingSet:
    """Declared capacity LRU model, not RNGD physical cache or DMA counters."""
    def __init__(self,capacity):self.capacity=capacity;self.live=OrderedDict();self.bytes=0;self.reload_bytes=0;self.evictions=0
    def access(self,key,size):
        if key in self.live:self.live.move_to_end(key);return False
        self.reload_bytes+=size
        if size>self.capacity:return True
        while self.bytes+size>self.capacity:
            _,old=self.live.popitem(last=False);self.bytes-=old;self.evictions+=1
        self.live[key]=size;self.bytes+=size;return True

def diagnose_collapse(rows):
    by={};issues=[]
    for row in rows:
        key=(row['query_id'],tuple(row['features'].get(k) for k in FEATURES))
        by.setdefault(key,[]).append(row)
    for values in by.values():
        if len(values)>1 and len({v.get('relevance') for v in values})>1:
            issues.append({'kind':'FeatureCollapse','query_id':values[0]['query_id'],'candidates':[v['candidate_id'] for v in values]})
    return issues
