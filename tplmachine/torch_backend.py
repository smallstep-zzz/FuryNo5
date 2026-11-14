"""Optional public furiosa-torch backend. No FHA imports, SDK installation or upgrades."""
import importlib.metadata
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
from .io import write_json,read_json,file_digest,digest,InputError
from .contracts import graph_links
from .semantics import gemm,reduction,legal_mapping


def candidates(spec):
    family=spec['family'];shapes=spec['shapes'];result=[]
    if family not in ('gemm','reduction'):raise InputError('missing family implementation; request SupportGap')
    if len(shapes)>32 or len(spec['chunks'])>32:raise InputError('bounded shape/chunk space required')
    for shape in shapes:
        for chunk in spec['chunks']:
            if type(chunk) is not int or chunk<1:raise InputError('positive chunk required')
            chunk=min(chunk,shape[1])
            if family=='gemm':
                m,n,k=shape
                # Explicit column chunking, full rows and K; no fictional compiler tile control.
                f=gemm(m,n,k,tile=(m,min(n,chunk),k),reuse_a=False)
                f['kernel_calls']=1;f['synchronizations']=0 # one compiled graph; tile calls are graph operators
                host=2*(m*k+n*k)+4*m*n
            else:
                rows,columns=shape;f=reduction(rows,columns,tile=chunk);host=rows*columns*2+rows*4
                f['kernel_calls']=1
            contract={'family':family,'shape':shape,'dtype':'bfloat16','input_layout':'contiguous',
                      'state':'stateless','output':'full_model_output','measurement_scope':'resident_kernel_to_completed_full_output_D2H'}
            result.append({'id':digest({'contract':contract,'chunk':chunk})[:20],'group':digest(contract),
                'family':family,'shape':shape,'chunk':chunk,'features':f,'host_bytes':host,
                'legal':legal_mapping(f,{'families':['gemm','reduction'],'persistent_cache':False,'double_buffer':False})['legal'] and host<=512*1024**2,'implementation_available':True,'contract':contract})
    return list({c['id']:c for c in result}.values())


def environment():
    versions={}
    for name in ('torch','furiosa-torch','furiosa-tcc'):
        versions[name]=importlib.metadata.version(name)
    info=json.loads(subprocess.check_output(['furiosa-smi','info','--format','json'],text=True))
    return {'backend':'torch_runnable','packages':versions,'adapter_sources':{p:file_digest(Path(__file__).with_name(p)) for p in ('torch_backend.py','export.py','semantics.py')},'devices':[{k:d.get(k) for k in ('device_uuid','firmware','core_clock','governor')} for d in info],
            'fusion':8,'mesh':'Single','measurement_scope':'resident_kernel_to_completed_full_output_D2H','profiling_enabled':False,
            'implementation_sha256':file_digest(__file__)}


def setup():
    os.environ['RAYON_NUM_THREADS']=str(min(80,int(os.environ.get('RAYON_NUM_THREADS','80'))))
    os.environ['FURIOSA_REQUIRE_NPU']='1';os.environ['FURIOSA_TORCH_PROFILE']='trace'
    import torch
    import furiosa.torch as ft
    torch.set_num_threads(8);ft.config.set_cpu_fallback(False);ft.set_fusion(8);ft.set_mesh_kind(ft.MeshKind.Single())
    return torch,ft


def trace(path,callback):
    from furiosa.torch.profiler import Profiler
    with Profiler(str(path)):value=callback()
    events=read_json(path).get('traceEvents',[])
    tasks=[e for e in events if '::Task::' in e.get('name','') or e.get('name','').endswith('::Task')]
    cpu=sum(e.get('name')=='run_by_cpu' for e in events)
    if not tasks or cpu:raise InputError('NPU trace absent or SDK CPU route observed')
    from .evidence import coverage
    cov=coverage(events,1)
    if cov['unknown_graphs']:raise InputError('NPU invocation coverage unknown')
    return value,{'npu_tasks':len(tasks),'cpu_routes':cpu,'unknown_graphs':cov['unknown_graphs'],'coverage':cov,'trace_sha256':file_digest(path),
                  'attribution':'single isolated compiled graph, not per-vISA instruction'}


class TorchRunner:
    def __init__(self,output):self.output=Path(output);self.output.mkdir(parents=True,exist_ok=True)
    def __call__(self,candidate):
        torch,ft=setup()
        from fxbex.settings import npu_lock
        from tplmachine.fxb_export.capture import capture
        from fxbex.replay import replay
        root=self.output/candidate['id'];result_path=root/'measurement.json'
        if result_path.exists():
            old=read_json(result_path)
            if old.get('environment')==environment() and all((root/p).is_file() and file_digest(root/p)==h for p,h in old['proof_files'].items()):
                return dict(old,reused=True,compile_s=0.,npu_s=0.)
            raise InputError('stale experiment directory; preserve old proof and choose a fresh run directory')
        root.mkdir(exist_ok=False);source=root/'source';source.mkdir();torch.manual_seed(42)
        chunk=candidate['chunk'];family=candidate['family']
        if family=='gemm':
            m,n,k=candidate['shape'];x=torch.randn(m,k,dtype=torch.bfloat16);w=torch.randn(n,k,dtype=torch.bfloat16)
            class Model(torch.nn.Module):
                def forward(self,x,w):return torch.cat([torch.nn.functional.linear(x,w[a:a+chunk]) for a in range(0,n,chunk)],dim=-1)
            model=Model();args=(x,w);reference=torch.nn.functional.linear(x,w).float();constants={'w':w}
        else:
            rows,columns=candidate['shape'];x=torch.randn(rows,columns,dtype=torch.bfloat16)
            class Model(torch.nn.Module):
                def forward(self,x):
                    parts=[x[:,a:a+chunk].float().sum(dim=-1) for a in range(0,columns,chunk)]
                    return torch.stack(parts).sum(dim=0)
            model=Model();args=(x,);reference=x.float().sum(dim=-1);constants={}
        write_json(root/'phase.json',{'phase':'CPU_export','candidate':candidate['id']})
        exported=torch.export.export(model,args).run_decompositions()
        from .export import normalize_metadata_assertions
        checked_metadata=normalize_metadata_assertions(exported)
        write_json(root/'phase.json',{'phase':'backend_compile','candidate':candidate['id']})
        before=time.perf_counter()
        with capture(source/'replay'):
            compiled=ft.compiler.compile(exported,ft.config.CompilerConfig(tactic_hint=ft.config.TacticHintConfig.ForVisionModel))
        compile_s=time.perf_counter()-before
        artifact=source/'model.runnable';artifact.write_bytes(bytes(compiled.serialize()))
        torch.save(constants,source/'weights.pt');torch.save({'input':x,'reference':reference},source/'fixture.pt')
        write_json(source/'checked_metadata.json',checked_metadata)
        write_json(source/'graph_links.json',graph_links(exported,'public-core-aten-'+family,file_digest(artifact)))
        write_json(root/'phase.json',{'phase':'NPU_load_execute','candidate':candidate['id']})
        with npu_lock(),torch.no_grad(),replay(source/'replay') as stats:
            runnable=ft.Runnable(compiled).to('furiosa:0');device_args=[v.to('furiosa:0') for v in args]
            def execute():
                value=runnable(*device_args)
                return (value[0] if isinstance(value,(list,tuple)) else value).cpu()
            actual,evidence=trace(root/'trace.json',execute)
            numerical=bool(torch.allclose(actual.float(),reference,atol=.02,rtol=.02))
            if not numerical:raise InputError('NUMERICAL_FAILED: immutable BF16 oracle tolerance .02/.02')
            times=[]
            execute() # unprofiled warm-up
            for _ in range(9):
                start=time.perf_counter_ns();execute();times.append(time.perf_counter_ns()-start)
            if stats.compile_calls:raise InputError('runtime compilation forbidden')
        spec=lambda v:{'shape':list(v.shape),'dtype':str(v.dtype).removeprefix('torch.')}
        write_json(source/'execution_plan.json',{'format':'runnable-dag-v1','steps':[{'id':'model','artifact':'model.runnable','inputs':['x',*constants],'outputs':['y']}]})
        write_json(source/'runtime_config.json',{'inputs':{'x':spec(x)},'outputs':['y'],'tensor_specs':{'y':spec(actual)}})
        write_json(source/'weights_index.json',{'weights':[{'path':'weights.pt','sha256':file_digest(source/'weights.pt'),'tensors':{k:spec(v) for k,v in constants.items()}}]})
        write_json(source/'memory_plan.json',{})
        write_json(source/'manifest.json',{'model':{'name':'semantic-'+family,'task':'predict'},
             'runtime':{'adapter':'runnable_dag'},'compatibility':environment()['packages'],
             'io_contract':{'method':'predict','inputs':{'x':spec(x)},'outputs':{'y':spec(actual)}},'files':{}})
        result={'source':'hardware','environment':dict(environment(),family=family),'observed_environment':dict(environment(),family=family),'duration_ns':statistics.median(times),'samples_ns':times,
                'compile_s':compile_s,'npu_s':sum(times)/1e9,'numerical_passed':numerical,'completion_confirmed':True,
                **evidence,'compiler_calls':stats.compile_calls,'fha_modules_loaded':any(n.startswith(('compiler_engine','forge_fxbex','forge_core')) for n in sys.modules),'source_path':str(source),'candidate_id':candidate['id'],
                'contract':{'unit':'ns','clock_domain':'host_monotonic','end_bound':'exact','completion_confirmed':True,'profiling_enabled':False},
                'proof_files':{'trace.json':file_digest(root/'trace.json'),**{str(p.relative_to(root)):file_digest(p) for p in source.rglob('*') if p.is_file() and p.name not in ('weights_index.json','memory_plan.json','build_bundle.json')}}}
        write_json(root/'phase.json',{'phase':'completed','candidate':candidate['id']})
        write_json(result_path,result);return result


def reload_check(package,output):
    torch,ft=setup()
    from fxbex.runtime import Session
    from fxbex.replay import replay
    from fxbex.package import extract
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    with extract(package) as root:
        fixture=torch.load(root/'fixture.pt',weights_only=True)
        with replay(root/'replay') as stats,Session(package,report_dir=output/'session') as session:
            actual,evidence=trace(output/'trace.json',lambda:session.predict({'x':fixture['input'].tolist()}))
            value=torch.tensor(actual['outputs']['y'])
            numerical=bool(torch.allclose(value.float(),fixture['reference'],atol=.02,rtol=.02))
            times=[]
            for _ in range(3):
                start=time.perf_counter_ns();session.predict({'x':fixture['input'].tolist()});times.append(time.perf_counter_ns()-start)
            result={**evidence,'numerical_passed':numerical,'fresh_process_reload':True,'state_validation':'not_applicable',
                    'completion_confirmed':True,'compiler_calls':stats.compile_calls,'fha_modules_loaded':any(n.startswith(('compiler_engine','forge_fxbex','forge_core')) for n in sys.modules),'request_samples_ns':times}
    if not numerical or stats.compile_calls:raise InputError('independent reload acceptance failed')
    write_json(output/'acceptance.json',result);return result

class ProcessRunner:
    """Device contexts die with each worker; coordinator never retains the NPU."""
    def __init__(self,output):self.output=Path(output);self.output.mkdir(parents=True,exist_ok=True)
    def __call__(self,candidate):
        destination=self.output
        if candidate.get('measurement_repeat'):
            destination=self.output/'repeats'/str(time.time_ns());destination.mkdir(parents=True)
        spec=destination/(candidate['id']+'.json');write_json(spec,candidate)
        with (destination/(candidate['id']+'.log')).open('w') as log:
            subprocess.run([sys.executable,'-m','tplmachine.torch_backend','measure',str(spec),str(destination)],check=True,stdout=log,stderr=subprocess.STDOUT)
        return read_json(destination/candidate['id']/'measurement.json')

if __name__=='__main__':
    if sys.argv[1]=='reload':reload_check(sys.argv[2],sys.argv[3])
    elif sys.argv[1]=='measure':TorchRunner(sys.argv[3])(read_json(sys.argv[2]))
