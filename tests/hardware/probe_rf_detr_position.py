"""Verify the folded RF-DETR position encoding on the public SDK."""

import argparse
import json
import os
from pathlib import Path
from time import perf_counter

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    out = parser.parse_args().output
    os.environ.setdefault('FURIOSA_TORCH_PROFILE', 'trace')
    out.mkdir(exist_ok=False)
    import torch
    import furiosa.torch as ft
    from furiosa.torch.export import ExportedProgramWeight
    from furiosa.torch.profiler import Profiler
    from fxbex.settings import npu_lock
    from transformers.models.rf_detr.modeling_rf_detr import encode_sinusoidal_position_embedding
    from tplmachine.export import normalize_metadata_assertions
    from tplmachine.public_decompositions import (
        fold_static_frequency_tables, inference_decompositions, lower_boolean_casts,
    )

    class Reference(torch.nn.Module):
        def forward(self, positions):
            return encode_sinusoidal_position_embedding(positions)

    model=Reference()
    generator=torch.Generator().manual_seed(31)
    inputs=[torch.rand(1,256,4,generator=generator),torch.rand(1,256,4,generator=generator)]
    before=torch.export.export(model,(inputs[0],),strict=False)
    lowered, tables=fold_static_frequency_tables(before)
    assert len(tables)==1
    for x in inputs:
        torch.testing.assert_close(lowered(x),model(x),atol=0,rtol=0)
    ep=torch.export.export(lowered,(inputs[0],),strict=False).run_decompositions(inference_decompositions())
    normalize_metadata_assertions(ep)
    lower_boolean_casts(ep)
    assert not any('Tensor_mode' in str(n.target) for n in ep.graph.nodes)
    assert sum(s.kind.name=='BUFFER' for s in ep.graph_signature.input_specs)==1
    ft.set_fusion(8)
    ft.set_mesh_kind(ft.MeshKind.Single())
    ft.config.set_cpu_fallback(False)
    cfg=ft.config.CompilerConfig(tactic_hint=ft.config.TacticHintConfig.ForVisionModel,implicit_type_casting=False)
    started=perf_counter()
    program=ft.compiler.compile(ep,cfg,task_name='static_frequency_schedule')
    compile_s=perf_counter()-started
    cases=[]
    with npu_lock(), torch.inference_mode():
        device=torch.device('furiosa:0')
        runnable=ft.Runnable(program).to(device)
        binder=ExportedProgramWeight(ep)
        for i,x in enumerate(inputs):
            args=tuple(v.to(device) for v in binder.flatten_inputs((x,),{},preserve_zero_tensors=True))
            reference=model(x)
            runnable(*args)
            ft.current_stream(device).synchronize()
            for attempt in range(5):
                trace=out/f'{i}-{attempt}.json'
                started=perf_counter()
                with Profiler(str(trace)):
                    actual,=runnable(*args)
                    ft.current_stream(device).synchronize()
                elapsed=perf_counter()-started
                events=json.loads(trace.read_text())['traceEvents']
                tasks=sum('::Task' in e.get('name','') for e in events)
                cpu=sum('run_by_cpu' in e.get('name','') for e in events)
                if tasks or cpu: break
            actual=actual.cpu()
            torch.testing.assert_close(actual,reference,atol=2e-5,rtol=3e-5)
            cases.append({'tasks':tasks,'cpu':cpu,'seconds':elapsed,'max_abs':float((actual-reference).abs().max())})
    passed=not ft.config.get_cpu_fallback() and all(row['tasks'] and not row['cpu'] for row in cases)
    receipt={'passed':passed,'compile_s':compile_s,'tables':tables,'cases':cases}
    (out/'summary.json').write_text(json.dumps(receipt,indent=2))
    print(json.dumps(receipt),flush=True)
    return int(not passed)


if __name__ == '__main__':
    raise SystemExit(main())
