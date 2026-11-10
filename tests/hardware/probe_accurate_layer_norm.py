"""Small LayerNorm precision experiments; never run a whole model or register a route."""
import argparse
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import torch

from tplmachine.accurate_layer_norm import compensated_addcmul
from public_welford_prototype import public_welford_bf16


def metrics(actual, expected):
    finite = torch.isfinite(actual) & torch.isfinite(expected)
    difference = (actual.float()-expected.float()).abs()
    bits = torch.int16 if expected.dtype == torch.bfloat16 else torch.int32
    return {'nonidentical': int((actual.contiguous().view(bits) != expected.contiguous().view(bits)).sum()),
            'numel': expected.numel(), 'nan_mask_mismatches': int((torch.isnan(actual) != torch.isnan(expected)).sum()),
            'infinity_mismatches': int(((~torch.isfinite(actual) | ~torch.isfinite(expected)) &
                                       ~(torch.isnan(actual) & torch.isnan(expected)) & (actual != expected)).sum()),
            'max_finite_abs': float(difference[finite].max()) if finite.any() else 0.}


def declared_metrics(actual,reference,tolerance):
    zero=(actual==0)&(reference==0)
    classes=(torch.isnan(actual)!=torch.isnan(reference))|(torch.isposinf(actual)!=torch.isposinf(reference))|(torch.isneginf(actual)!=torch.isneginf(reference))
    return {'declared_tolerance_mismatches':int((~torch.isclose(actual.float(),reference.float(),**tolerance)).sum()),
            'nonfinite_class_mismatches':int(classes.sum()),
            'zero_membership_mismatches':int(((actual==0)!=(reference==0)).sum()),
            'signed_zero_mismatches':int((zero&(torch.signbit(actual)!=torch.signbit(reference))).sum())}


def cpu(root, fixtures):
    from safetensors.torch import load_file
    root.mkdir(parents=True, exist_ok=False)
    rows=[]
    for path in sorted(fixtures.glob('layer-*.safetensors')):
        tensors=load_file(str(path))
        x,w,b=(tensors[name] for name in ('input','weight','bias'))
        expected=torch.native_layer_norm(x,[x.shape[-1]],w.float(),b.float(),1e-5)
        assert torch.equal(expected[0].view(torch.int16),tensors['native_output'].view(torch.int16))
        variants={}
        for name,implementation in (('native_fma',torch.addcmul),('compensated',compensated_addcmul),
                                    ('separate',lambda c,a,b: c+a*b)):
            with patch.object(torch,'addcmul',implementation):
                actual=public_welford_bf16(x,[x.shape[-1]],w,b,1e-5)
            variants[name]={key:metrics(value,reference) for key,value,reference in zip(('output','mean','rstd'),actual,expected)}
        row={'fixture':path.name,'fixture_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
             'shape':list(x.shape),'variants':variants}
        rows.append(row)
        print(json.dumps(row),flush=True)
    special=[]
    for eps in (1e-12,1e-5,.125):
        x=torch.zeros((1,16,384),dtype=torch.bfloat16)
        x[0,0,0]=float('nan');x[0,1,0]=float('inf');x[0,2,0]=-float('inf')
        x[0,3,0]=torch.finfo(torch.bfloat16).tiny;x[0,4,0]=-0.
        w=torch.ones(384,dtype=torch.bfloat16);b=torch.zeros_like(w)
        expected=torch.native_layer_norm(x,[384],w.float(),b.float(),eps)
        with patch.object(torch,'addcmul',compensated_addcmul):
            actual=public_welford_bf16(x,[384],w,b,eps)
        special.append({'eps':eps,'metrics':{key:metrics(value,reference) for key,value,reference in zip(('output','mean','rstd'),actual,expected)}})
    summary={'scope':'CPU-only cached per-layer inputs; no full model, compile or NPU calls',
             'fixture_count':len(rows),'rows':rows,'special_cases':special,
             'candidate':'unregistered compensated TwoProduct/TwoSum; not universal correctly rounded FMA'}
    (root/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    print(json.dumps({'fixture_count':len(rows),'aggregate':{name:{key:sum(row['variants'][name][key]['nonidentical'] for row in rows) for key in ('output','mean','rstd')} for name in ('native_fma','compensated','separate')},'special_cases':special}),flush=True)


def cpu_unfused_gate(root,fixtures):
    """Score the existing unfused Welford control at the original tolerance."""
    from safetensors.torch import load_file
    root.mkdir(parents=True,exist_ok=False)
    tolerance={'atol':.03,'rtol':.02,'equal_nan':True};rows=[]
    for path in sorted(fixtures.glob('layer-*.safetensors')):
        tensors=load_file(str(path));x,w,b=(tensors[name] for name in ('input','weight','bias'))
        reference=tensors['native_output'];mean=tensors['native_mean_fp32'];rstd=tensors['native_rstd_fp32']
        with patch.object(torch,'addcmul',lambda c,a,z:c+a*z):
            actual,actual_mean,actual_rstd=public_welford_bf16(x,[x.shape[-1]],w,b,1e-5)
        rows.append({'fixture':path.name,'shape':list(x.shape),'output':metrics(actual,reference),
                     'mean':metrics(actual_mean,mean),'rstd':metrics(actual_rstd,rstd),
                     **declared_metrics(actual,reference,tolerance)})
    assert len(rows)==22
    aggregate={key:sum(row[key] for row in rows) for key in ('declared_tolerance_mismatches','nonfinite_class_mismatches',
                                                            'zero_membership_mismatches','signed_zero_mismatches')}
    aggregate.update({key+'_bit_nonidentical':sum(row[key]['nonidentical'] for row in rows) for key in ('output','mean','rstd')})
    aggregate['output_numel']=sum(row['output']['numel'] for row in rows)
    summary={'scope':'existing cached per-layer native oracles; no whole model or NPU','method':'unfused Welford, not two-pass',
             'torch_version':torch.__version__,'cpu_capability':torch.backends.cpu.get_cpu_capability(),
             'fixture_count':len(rows),'declared_bf16_tolerance':tolerance,'aggregate':aggregate,'rows':rows,
             'registration':False}
    (root/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    print(json.dumps({key:value for key,value in summary.items() if key!='rows'}),flush=True)


def cpu_partial_gate(root,fixtures):
    """Toggle compensation only at the measured stats/affine call boundary."""
    from safetensors.torch import load_file
    root.mkdir(parents=True,exist_ok=False)
    tolerance={'atol':.03,'rtol':.02,'equal_nan':True};rows=[];native_fma=torch.addcmul
    for path in sorted(fixtures.glob('layer-*.safetensors')):
        tensors=load_file(str(path));x,w,b=(tensors[name] for name in ('input','weight','bias'))
        references=[tensors[name] for name in ('native_output','native_mean_fp32','native_rstd_fp32')]
        calls=0
        def count(c,a,z):
            nonlocal calls
            calls+=1
            return native_fma(c,a,z)
        with patch.object(torch,'addcmul',count):
            calibration=public_welford_bf16(x,[x.shape[-1]],w,b,1e-5)
        assert torch.equal(calibration[0].view(torch.int16),references[0].view(torch.int16))
        # Both cached affine tensors are present. The public prototype's last
        # two calls are normalization and affine; all prior calls are moments.
        total=calls;stats=total-2;assert stats>0
        variants={}
        for name in ('stats_only','affine_only'):
            calls=0
            def partial(c,a,z):
                nonlocal calls
                calls+=1
                selected=(calls<=stats)==(name=='stats_only')
                return compensated_addcmul(c,a,z) if selected else c+a*z
            with patch.object(torch,'addcmul',partial):
                actual=public_welford_bf16(x,[x.shape[-1]],w,b,1e-5)
            assert calls==total
            variants[name]={key:metrics(value,reference) for key,value,reference in zip(('output','mean','rstd'),actual,references)}
            variants[name].update(declared_metrics(actual[0],references[0],tolerance))
        rows.append({'fixture':path.name,'shape':list(x.shape),'stats_calls':stats,'affine_calls':2,'variants':variants})
    assert len(rows)==22
    aggregate={}
    for name in ('stats_only','affine_only'):
        aggregate[name]={key+'_bit_nonidentical':sum(row['variants'][name][key]['nonidentical'] for row in rows) for key in ('output','mean','rstd')}
        aggregate[name].update({key:sum(row['variants'][name][key] for row in rows) for key in (
            'declared_tolerance_mismatches','nonfinite_class_mismatches','zero_membership_mismatches','signed_zero_mismatches')})
    summary={'scope':'existing cached per-layer native oracles; no whole model or NPU','fixture_count':len(rows),
             'torch_version':torch.__version__,'cpu_capability':torch.backends.cpu.get_cpu_capability(),
             'declared_bf16_tolerance':tolerance,'compensation_calls_per_fixture':{
                 'stats_only':sorted(set(row['stats_calls'] for row in rows)),'affine_only':[2]},
             'aggregate':aggregate,'rows':rows,'registration':False}
    (root/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    print(json.dumps({key:value for key,value in summary.items() if key!='rows'}),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--fixtures',type=Path,required=True)
    parser.add_argument('--variant',choices=('all','unfused-declared','partial-compensation'),default='all')
    args=parser.parse_args()
    torch.set_num_threads(2)
    {'all':cpu,'unfused-declared':cpu_unfused_gate,'partial-compensation':cpu_partial_gate}[args.variant](args.out,args.fixtures)
