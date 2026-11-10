"""One dtype-only official SDK native LayerNorm check, with no project lowering."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import time
import traceback


def main(root):
    import torch
    import furiosa.torch as sdk
    from furiosa.torch.export import ExportedProgramWeight
    from furiosa.torch.profiler import Profiler
    from tplmachine.research.npu_lease import npu_lease
    root.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(2);torch.manual_seed(7331)
    sdk.set_fusion(8);sdk.set_mesh_kind(sdk.MeshKind.Single());sdk.config.set_cpu_fallback(False)
    report={'status':'running','stage':'export','dtype':'float32','shape':[1,16,384],
            'project_normalization_used':False,'cpu_fallback_enabled':False,'npu_execution':'not_run',
            'torch_version':torch.__version__,'cpu_capability':torch.backends.cpu.get_cpu_capability(),
            'tolerance':{'atol':2e-6,'rtol':3e-5,'equal_nan':True},'compiler_timeout':'none'}
    started=time.monotonic()
    def write():
        report['wall_s']=time.monotonic()-started
        (root/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
        print(json.dumps(report),flush=True)
    class Norm(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer('weight',torch.randn(384,dtype=torch.float32)*.25+1)
            self.register_buffer('bias',torch.randn(384,dtype=torch.float32)*.25)
        def forward(self,x):return torch.native_layer_norm(x,(384,),self.weight,self.bias,1e-5)[0]
    model=Norm().eval();x=torch.randn(1,16,384,dtype=torch.float32)
    try:
        with torch.no_grad():ep=torch.export.export(model,(x,),strict=False)
        graph=str(ep.graph);(root/'graph.txt').write_text(graph+'\n')
        report['graph_sha256']=hashlib.sha256(graph.encode()).hexdigest()
        report['operators']=dict(Counter(str(node.target) for node in ep.graph.nodes if node.op=='call_function'))
        assert report['operators'].get('aten.native_layer_norm.default')==1
        report['stage']='compile';write()
        inner=sdk.compiler.compile(ep,task_name='official-native-fp32-layernorm-1x16x384')
        raw=inner.serialize();(root/'model.edf').write_bytes(raw)
        report['edf_sha256']=hashlib.sha256(raw).hexdigest()
        report['input_dram_shapes']=[str(value) for value in inner.input_dram_shapes]
        report['output_dram_shapes']=[str(value) for value in inner.output_dram_shapes]
        report['expected_num_fusion']=inner.expected_num_fusion
        variants=[x,x+.25,-x,x.roll(1,-1)]
        with torch.no_grad():references=[model(value) for value in variants]
        report['stage']='runtime';write()
        with npu_lease(),torch.no_grad():
            weights=ExportedProgramWeight(ep)
            resident=[tuple(tensor.to('npu') for tensor in weights.flatten_inputs((value,),{})) for value in variants]
            runnable=sdk.Runnable(inner);trace=root/'trace.json'
            with Profiler(str(trace)):
                actuals=[runnable(*values)[0].cpu() for values in resident]
        events=json.loads(trace.read_text())['traceEvents']
        tasks=[event['name'] for event in events if '::Task' in event.get('name','')]
        cpu=sum(event.get('name')=='run_by_cpu' for event in events)
        failures=[int((~torch.isclose(actual,expected,**report['tolerance'])).sum()) for actual,expected in zip(actuals,references)]
        assert all(actual.shape==expected.shape and actual.dtype==expected.dtype for actual,expected in zip(actuals,references))
        passed=bool(tasks) and not cpu and not any(failures) and sdk.config.get_cpu_fallback() is False
        report.update(status='passed' if passed else 'numerical_or_trace_rejected',stage='complete',
                      calls=len(variants),tolerance_mismatches=failures,npu_tasks=len(tasks),cpu_routes=cpu,
                      task_names=sorted(set(tasks)),npu_execution='confirmed' if tasks and not cpu else 'unknown')
        write()
    except Exception as error:
        report.update(status='rejected',error_type=type(error).__name__,error=str(error)[-1800:])
        (root/'failure.txt').write_text(traceback.format_exc());write()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--out',type=Path,required=True)
    main(parser.parse_args().out)
