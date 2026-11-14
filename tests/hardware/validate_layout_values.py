"""Execute generated dense layout values on RNGD, with bit-exact CPU references."""
import hashlib,importlib.metadata,json,os,re,subprocess
from pathlib import Path
import torch
import furiosa.torch as sdk
from furiosa.torch.profiler import Profiler
from tplmachine.fxb_export.execution_fxb import export_execution_plan
from fxbex.execution_fxb import ExecutionFXB
from tplmachine.tcl_layout import build_layout

os.environ['FXBX_TRACE_STEPS']='1'

def main():
    import sys
    root=Path(sys.argv[1]);root.mkdir(parents=True,exist_ok=False)
    compiled=Path('/root/fxbx_tclmachine_test/research-layout-agent');torch.set_num_threads(2)
    version=subprocess.check_output(['furiosa-tcc','--version'],text=True)
    identity=re.search(r'furiosa-compiler\s+(\S+)\s+\(([^)]+)\)',version)
    sdk.set_fusion(8);sdk.set_mesh_kind(sdk.MeshKind.Single())
    base=[{'op':'unsqueeze','dim':0},{'op':'expand','shape':[2,4,8]},{'op':'slice','dim':1,'start':1,'end':3}]
    cases=[('composed-'+dtype,(4,8),dtype,base) for dtype in ('bf16','f32','i32')]
    cases.extend([('select-permute-reshape-i32',(2,4,8),'i32',[{'op':'select','dim':0,'index':-1},{'op':'permute','dims':[1,0]},{'op':'reshape','shape':[2,16]},{'op':'clone'}]),
                  ('all-singleton-expand-i32',(1,1),'i32',[{'op':'expand','shape':[2,4]}])])
    rows=[]
    for name,shape,dtype,operations in cases:
        program=build_layout(shape,dtype,operations);edf=compiled/('generated-'+name+'.edf');raw=edf.read_bytes()
        runnable=sdk.ir.Runnable.from_serialized_edf(raw)
        kind={'bf16':'bfloat16','f32':'float32','i32':'int32'}[dtype]
        def spec(shape):
            stride=[];n=1
            for d in reversed(shape):stride.insert(0,n);n*=d
            return {'shape':list(shape),'stride':stride,'dtype':kind}
        plan={'schema':'tclmachine.execution-plan.v1','source_metadata':{'architecture':'tclmachine.tcl_layout.LayoutProgram'},
              'source_identity':{'kind':'closed_dense_layout_values','source_sha256':hashlib.sha256(program.dsl.encode()).hexdigest()},
              'compatibility':{p:importlib.metadata.version(p) for p in ('torch','furiosa-torch','furiosa-tcc')},
              'compiler_identity':{'version':identity[1],'revision':identity[2]},'device_config':{'fusion':8,'mesh':'single'},
              'tensors':{'x':dict(spec(shape),kind='user_input'),'y':dict(spec(program.output_shape),kind='intermediate')},
              'kernels':{'layout':{'edf_path':str(edf),'edf_sha256':hashlib.sha256(raw).hexdigest(),'expected_num_fusion':8,
                                  'abi':{'inputs':[str(s) for s in runnable.input_dram_shapes],'outputs':[str(s) for s in runnable.output_dram_shapes]}}},
              'entries':{'forward':{'inputs':['x'],'steps':[{'kernel':'layout','inputs':['x'],'outputs':['y']}],'outputs':['y'],'state_updates':{}}}}
        export_execution_plan(plan,root/(name+'.fxb'))
        x=torch.arange(torch.tensor(shape).prod().item(),dtype=getattr(torch,kind)).reshape(shape)
        def expected(x):
            if name.startswith('composed'):return x[None].expand(2,4,8)[:,1:3].contiguous()
            if name.startswith('select-'):return x[-1].permute(1,0).reshape(2,16).clone()
            return x.expand(2,4).contiguous()
        with ExecutionFXB(root/(name+'.fxb')) as runtime:
            with Profiler(str(root/(name+'-trace.json'))):actual,=runtime.predict((x,))
            for i in range(10):
                changed=x+i
                if changed.numel()>=4:
                    flat=changed.reshape(-1)
                    if dtype=='i32':flat[:4]=torch.tensor([-2**31,2**31-1,2**30+1,-2**30-1],dtype=torch.int32)
                    else:flat[:4]=torch.tensor([-0.,float('nan'),float('inf'),-float('inf')],dtype=changed.dtype)
                actual,=runtime.predict((changed,));reference=expected(changed)
                bits=torch.int16 if dtype=='bf16' else torch.int32
                assert torch.equal(actual.view(bits),reference.view(bits)),name
        events=json.loads((root/(name+'-trace.json')).read_text())['traceEvents']
        npu=sum('::Task::execution_plan::' in e.get('name','') for e in events)
        cpu=sum(e.get('name')=='run_by_cpu' for e in events);assert npu and not cpu
        rows.append({'case':name,'status':'passed','dtype':dtype,'input_shape':list(shape),'output_shape':list(program.output_shape),
                     'bit_exact_changed_input_calls':10,'npu_task_events':npu,'cpu_routes':cpu,'contract':program.storage_contract})
        (root/'summary.json').write_text(json.dumps(rows,indent=2));print(json.dumps(rows[-1]),flush=True)

if __name__=='__main__':main()
