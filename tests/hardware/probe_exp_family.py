"""Opt-in public exp precision mechanism probes; no default-rule activation."""
import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import sys
import traceback


def fixture(name, size):
    import torch
    if name == 'bitcast16':
        values = torch.tensor([0, 1, 2, 127, 128, 129, 32768, 32769, 0x7f80, 0xff80,
                               0x7fc1, 0x7fa1, 0xffff, 0x7f7f, 0xff7f, 0x3f80], dtype=torch.int32)
    elif name == 'bitcast32':
        values = torch.tensor([0, 1, 2, 127, 128, 0x7fffff, 0x800000, -2147483648,
                               -2147483647, 0x7f800000, -8388608, 0x7fc12345, 0x7fa12345,
                               -4119739, 0x7f7fffff, 0x3f800000], dtype=torch.int32)
    elif name == 'converted_subnormal':
        values = torch.tensor([0, 1, 2, 3, 127, 128, 129, 255, 256, 257, 65535,
                               65536, 0x7fffff, 0x800000, 0xffffff, 1 << 24], dtype=torch.float32)
    else:
        values = torch.tensor([-float('inf'), -104., -103.97208404541016, -103.97207641601562,
            -100., -95., -92., -90., -88., -87., -1., -0., 0., 1., 88., 89., float('inf'), float('nan')])
    return values.repeat((size+len(values)-1)//len(values))[:size].contiguous()


def reference(name, value):
    import torch
    if name == 'bitcast16':return value.to(torch.int16).view(torch.bfloat16)
    if name == 'bitcast32':return value.view(torch.float32)
    if name == 'converted_subnormal':return value.to(torch.int32).view(torch.float32)
    return torch.exp(value)



def load_prepared_contract(path, source, inputs, outputs):
    """Restore path bindings absent from persisted metadata and verify evidence."""
    path=Path(path)
    record=json.loads(path.read_text())
    if record['graph_metadata']!=source or record['inputs']!=inputs or record['outputs']!=outputs:
        raise ValueError('prepared source/ABI bindings changed')
    edf=path.parent/'model.edf'
    raw=edf.read_bytes()
    if len(raw)!=record['edf_bytes'] or hashlib.sha256(raw).hexdigest()!=record['edf_sha256']:
        raise ValueError('prepared EDF hash/length changed')
    return dict(record,edf_path=str(edf.resolve()),contract_path=str(path.resolve()))


@contextmanager
def runtime_lease():
    """Let GraphFXB adopt the existing canonical lease instead of reacquiring."""
    from tplmachine.research.npu_lease import npu_lease
    with npu_lease() as admission:
        previous=os.environ.get('FXBEX_NPU_LOCK_FD')
        os.environ['FXBEX_NPU_LOCK_FD']=str(admission['fd'])
        try:yield admission
        finally:
            if previous is None:os.environ.pop('FXBEX_NPU_LOCK_FD',None)
            else:os.environ['FXBEX_NPU_LOCK_FD']=previous

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--size', type=int, default=64)
    parser.add_argument('--stage', choices=('mechanisms','exp','rounding','wrapper','exp_double','wrapper_f32','softplus','softplus_wrapper','padding'), default='mechanisms')
    parser.add_argument('--compile-only',action='store_true')
    parser.add_argument('--case')
    parser.add_argument('--prepared-contract',type=Path)
    parser.add_argument('--extended',action='store_true')
    args = parser.parse_args()
    import importlib.util
    import torch
    import furiosa.torch as sdk
    from furiosa.torch import config
    from furiosa.torch.profiler import Profiler
    from fxbx import GraphFXB
    from tplmachine.exp_family import public_probe_sources, official_exp_source, TOLERANCES, build_exp_family, official_double_exp_source, cpu_exp_double_candidate, _ranked_float32_source, official_softplus_source, cpu_softplus_candidate, softplus_gate
    from tplmachine.tcl_compiler import compile_source
    from tplmachine.edf_export import _tensor
    args.out.mkdir(parents=True, exist_ok=False)
    os.environ['FXBX_TRACE_STEPS'] = '1'; os.environ.setdefault('RAYON_NUM_THREADS', '5')
    torch.set_num_threads(2); config.set_cpu_fallback(False)
    assert config.get_cpu_fallback() is False
    sdk.set_fusion(8); sdk.set_mesh_kind(sdk.MeshKind.Single())
    spec = importlib.util.spec_from_file_location('value_package_helper', Path(__file__).with_name('probe_value_repairs.py'))
    helper = importlib.util.module_from_spec(spec); spec.loader.exec_module(helper)
    if args.stage in ('mechanisms','rounding'):
        sources = public_probe_sources(args.size)
        if args.stage=='rounding':sources={name:source for name,source in sources.items() if name=='converted_subnormal'}
    elif args.stage=='softplus':
        try:sources={'softplus_float32':{'status':'source','dsl':official_softplus_source(args.size)}}
        except Exception as error:sources={'softplus_float32':{'status':'unsupported_public_edsl','error_type':type(error).__name__,'error':str(error)[:1600]}}
    elif args.stage=='exp_double':
        try:sources={'exp_float32':{'status':'source','dsl':official_double_exp_source(args.size)}}
        except Exception as error:sources={'exp_float32':{'status':'unsupported_public_edsl','error_type':type(error).__name__,'error':str(error)[:1600]}}
    elif args.stage=='padding':
        padding_spec=importlib.util.spec_from_file_location('exp_padding_research',Path(__file__).with_name('probe_exp_padding.py'))
        padding=importlib.util.module_from_spec(padding_spec);padding_spec.loader.exec_module(padding)
        sources={}
        for operation,size in (('exp',16),('exp',256),('softplus',16),('softplus',256)):
            name=f'{operation}_float32_pad{size}'
            try:sources[name]={'status':'source','dsl':padding.padded_source(size,operation),'shape':[size]}
            except Exception as error:sources[name]={'status':'unsupported_public_edsl','error_type':type(error).__name__,'error':str(error)[:1600]}
    elif args.stage=='softplus_wrapper':
        sources={'softplus_float32_rank3':{'status':'source','dsl':_ranked_float32_source([1,16,64],operation='softplus'),'shape':[1,16,64]}}
    elif args.stage=='wrapper_f32':
        sources={name:{'status':'source','dsl':_ranked_float32_source(shape),'shape':shape} for name,shape in (('exp_float32_rank3',[1,16,64]),('exp_float32_min16',[16]))}
    elif args.stage in ('wrapper','wrapper_f32','softplus_wrapper','padding'):
        sources={}
        for name,shape in (('exp_bfloat16_rank3',[1,16,64]),('exp_bfloat16_min16',[16])):
            stride=[1]*len(shape)
            for i in range(len(shape)-2,-1,-1):stride[i]=stride[i+1]*shape[i+1]
            program=build_exp_family([{'shape':shape,'stride':stride,'dtype':'bfloat16'}],{'operation':'exp'})
            sources[name]={'status':'source','dsl':program.dsl,'shape':shape}
    else:
        sources={}
        for dtype in ('float32','bfloat16'):
            name='exp_'+dtype
            try:sources[name]={'status':'source','dsl':official_exp_source(dtype,args.size)}
            except Exception as error:sources[name]={'status':'unsupported_public_edsl','error_type':type(error).__name__,'error':str(error)[:1600]}
    if args.case:sources={args.case:sources[args.case]}
    (args.out/'public-source-results.json').write_text(json.dumps(sources, indent=2))
    rows = []
    for name, source in sources.items():
        case = args.out/name; case.mkdir()
        row = {'candidate': name, 'status': 'failed', 'phase': 'official_edsl', 'research_only': True,
               'reference_profile':{'torch_version':torch.__version__,'cpu_capability':torch.backends.cpu.get_cpu_capability(),'num_threads':torch.get_num_threads()}}
        is_softplus=name.startswith('softplus_')
        try:
            if source['status'] != 'source':raise ValueError(source['error'])
            (case/'source.tc').write_text(source['dsl'])
            if args.stage in ('wrapper','wrapper_f32','softplus_wrapper','padding'):
                shape=source['shape'];count=1
                for n in shape:count*=n
                value=fixture('fp64_exp',count).to(torch.float32 if args.stage in ('wrapper_f32','softplus_wrapper','padding') else torch.bfloat16).reshape(shape)
                variants=[value,value.flatten().roll(1).reshape(shape),value.flatten().flip(0).reshape(shape)]
                references=[torch.nn.functional.softplus(x) if is_softplus else torch.exp(x) for x in variants]
            elif args.stage in ('exp','exp_double','softplus'):
                dtype=getattr(torch,name.split('_',1)[1])
                if dtype==torch.bfloat16:
                    assert args.size==32768,'all BF16 patterns use two32768 chunks'
                    all_values=torch.arange(-32768,32768,dtype=torch.int32).to(torch.int16).view(dtype)
                    variants=[all_values[:32768],all_values[32768:],all_values[:32768].roll(1)]
                else:
                    import math
                    counts=torch.arange(33335 if args.extended else 4097,dtype=torch.float64)
                    centers=((counts+.5).log()-149*math.log(2.)).float()
                    boundaries=torch.stack((torch.nextafter(centers,torch.full_like(centers,-math.inf)),centers,torch.nextafter(centers,torch.full_like(centers,math.inf))),1).flatten()
                    extras=torch.cat((torch.linspace(-110,89,8192),fixture('fp64_exp',64),torch.tensor([torch.finfo(torch.float32).tiny,torch.finfo(torch.float32).max,-torch.finfo(torch.float32).max])))
                    if args.extended:
                        edges=torch.tensor([math.log(torch.finfo(torch.float32).tiny),math.log(torch.finfo(torch.float32).max)],dtype=torch.float32)
                        extras=torch.cat((extras,edges,torch.nextafter(edges,torch.full_like(edges,-math.inf)),torch.nextafter(edges,torch.full_like(edges,math.inf))))
                    corpus=torch.cat((boundaries,extras))
                    if args.extended:
                        variants=[torch.cat((part,torch.zeros(args.size-len(part)))) for part in corpus.split(args.size)]
                        variants.append(variants[0].roll(1))
                    else:
                        assert len(corpus)<=args.size
                        value=torch.cat((corpus,torch.zeros(args.size-len(corpus))))
                        variants=[value,value.roll(1),value.flip(0)]
                value=variants[0];references=[torch.nn.functional.softplus(x) if is_softplus else torch.exp(x) for x in variants]
                row['corpus']=('F32 half-subnormal counts0..33334' if args.extended else 'F32 half-subnormal counts0..4096')+' plus both nextafter neighbors, full range and special values' if dtype==torch.float32 else 'all65536 BF16 input bit patterns in two chunks'
            else:
                if args.stage=='rounding':
                    samples=torch.tensor([.4,.5,.6,1.4,1.5,1.6,2.5,84.4,84.6,84.9,85.5,86.5,-.4,-.5,-.6,-1.4,-1.5,-1.6,-2.5,-84.4,-84.6,-84.9,-85.5,-86.5])
                    value=samples.repeat((args.size+len(samples)-1)//len(samples))[:args.size]
                else:value = fixture(name, args.size)
                variants = [value, value.roll(1), value.flip(0)]
                references = [reference(name, x) for x in variants]
            if args.stage in ('exp_double','wrapper_f32','padding') and not is_softplus:
                failures=[int((~torch.isclose(cpu_exp_double_candidate(x),ref,equal_nan=True,**TOLERANCES['float32'])).sum()) for x,ref in zip(variants,references)]
                row['cpu_preflight_mismatches']=sum(failures)
                assert not any(failures),'double-float CPU preflight rejected'
            if is_softplus:
                mathematics=[(torch.relu(x.double())+torch.log1p(torch.exp(-x.double().abs()))).float() for x in variants]
                gates=[softplus_gate(cpu_softplus_candidate(x),ref,math) for x,ref,math in zip(variants,references,mathematics)]
                row['cpu_softplus_preflight']=gates
                assert all(g['user_tolerance_passed'] for g in gates),'softplus user-tolerance CPU preflight rejected'
            base = {'inputs': [_tensor(value, 'p0') | {'kind': 'user_input', 'user_index': 0}],
                    'outputs': [_tensor(references[0], 'y')],
                    'source_identity': {'kind': 'public-exp-precision-mechanism-research', 'candidate': name},
                    'default_rule_eligible': False}
            row['phase'] = 'compile_beforeNPU'
            if args.prepared_contract:
                record=load_prepared_contract(args.prepared_contract,source['dsl'],base['inputs'],base['outputs'])
                row['reused_official_edf']=str(args.prepared_contract)
            else:record = compile_source(source['dsl'], base, artifact_root=case/'artifacts').contract
            helper.package(record, case/'model.fxb')
            if args.compile_only:
                row.update(status='prepared_not_executed',phase='compiled',contract_path=record['contract_path'],edf_sha256=record['edf_sha256'],model_fxb=str(case/'model.fxb'))
                rows.append(row);(args.out/'summary.json').write_text(json.dumps(rows,indent=2,allow_nan=False));print(json.dumps(row),flush=True)
                continue
            row['phase'] = 'resource_admission'
            with runtime_lease() as admission, GraphFXB(case/'model.fxb') as runtime:
                row['npu_admission']={key:value for key,value in admission.items() if key!='fd'}
                row['phase']='npu_execution'
                for attempt in range(3):
                    trace = case/f'trace-{attempt}.json'
                    with Profiler(str(trace)):
                        actuals = []
                        for x in variants:
                            actual, = runtime.predict((x,))
                            sdk.current_stream(torch.device('furiosa:0')).synchronize()
                            actuals.append(actual)
                    events = json.loads(trace.read_text())['traceEvents'] if trace.exists() else []
                    tasks = [e for e in events if '::Task::execution_plan::' in e.get('name', '')]
                    if tasks:break
            if args.stage=='rounding':
                observed=actuals[0].view(torch.int32)
                predictions={'trunc':torch.trunc(value),'floor':torch.floor(value),'ceil':torch.ceil(value),
                    'nearest_even':torch.round(value),'nearest_away':value.sign()*torch.floor(value.abs()+.5),
                    'away_from_zero':value.sign()*torch.ceil(value.abs())}
                cpu=sum('run_by_cpu' in e.get('name','') for e in events)
                row.update(status='observed_public_conversion',phase='complete',inputs=value[:24].tolist(),
                    converted=observed[:24].tolist(),prediction_mismatches={key:int((observed!=pred.to(torch.int32)).sum()) for key,pred in predictions.items()},
                    npu_task_events=len(tasks),cpu_routes=cpu,cpu_fallback_enabled=config.get_cpu_fallback(),trace=str(trace))
                assert tasks and cpu==0 and config.get_cpu_fallback() is False
                rows.append(row);(args.out/'summary.json').write_text(json.dumps(rows,indent=2,allow_nan=False));print(json.dumps(row),flush=True)
                continue
            comparisons = []
            for actual, expected in zip(actuals, references):
                assert actual.dtype == expected.dtype and actual.shape == expected.shape
                if is_softplus:
                    comparisons.append(softplus_gate(actual,expected,mathematics[len(comparisons)]))
                elif name != 'fp64_exp' and args.stage not in ('exp','wrapper','exp_double','wrapper_f32','softplus','padding'):
                    bits = torch.int16 if expected.dtype == torch.bfloat16 else torch.int32
                    comparisons.append({'bit_mismatches': int((actual.view(bits) != expected.view(bits)).sum())})
                else:
                    tolerance = TOLERANCES[str(expected.dtype).split('.')[-1]]
                    close = torch.isclose(actual, expected, equal_nan=True, **tolerance)
                    finite = torch.isfinite(actual) & torch.isfinite(expected)
                    nonzero = finite & (expected != 0)
                    tiny = (expected > 0) & (expected < torch.finfo(expected.dtype).tiny)
                    relative = ((actual[nonzero].double()-expected[nonzero].double()).abs()/expected[nonzero].double())
                    comparisons.append({'mismatches': int((~close).sum()), 'subnormal_references': int(tiny.sum()),
                                        'flushed_nonzero': int((tiny & (actual == 0)).sum()),
                                        'max_relative': float(relative.max()) if relative.numel() else None,
                                        'zero_expected_violations':int(((expected==0)&((actual!=0)|torch.signbit(actual))).sum()),
                                        'first_mismatches':[{'index':int(i),'input':str(float(variants[len(comparisons)].flatten()[i])),'actual':str(float(actual.flatten()[i])),'expected':str(float(expected.flatten()[i]))} for i in (~close.flatten()).nonzero().flatten()[:8]]})
            cpu = sum('run_by_cpu' in e.get('name', '') or 'cpu_fallback' in e.get('name', '').lower() for e in events)
            steps = {e['name'] for e in events if e.get('name', '').startswith('execution_plan::')}
            confirmed = {e['name'].split('::Task::', 1)[1] for e in tasks}
            row.update(comparisons=comparisons, npu_task_events=len(tasks), cpu_routes=cpu,
                       cpu_fallback_enabled=config.get_cpu_fallback(), trace=str(trace),
                       trace_sha256=hashlib.sha256(trace.read_bytes()).hexdigest(), edf_sha256=record['edf_sha256'])
            softplus_ok=is_softplus and all(c['user_tolerance_passed'] for c in comparisons)
            original_ok=all(c.get('bit_mismatches', c.get('mismatches', 1)) == 0 for c in comparisons)
            if (softplus_ok or original_ok) and all(c.get('flushed_nonzero',0)==0 and c.get('zero_expected_violations',0)==0 for c in comparisons) and tasks and steps == confirmed and cpu == 0 and config.get_cpu_fallback() is False:
                row.update(status='passed_mechanism_probe', phase='complete')
        except Exception as error:
            row.update(error_type=type(error).__name__, error=str(error)[-1800:])
            (case/'failure.txt').write_text(traceback.format_exc())
        rows.append(row); (args.out/'summary.json').write_text(json.dumps(rows, indent=2, allow_nan=False))
        print(json.dumps(row), flush=True)
    return 0 if all(row['status'] in ('passed_mechanism_probe','observed_public_conversion','prepared_not_executed') for row in rows) else 2


if __name__ == '__main__':raise SystemExit(main())
