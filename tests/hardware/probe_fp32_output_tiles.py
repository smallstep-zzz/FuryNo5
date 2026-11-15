"""Compile exact irregular FP32 contractions and validate changed inputs on RNGD.

Run one case per NPU at a time. Compilation can overlap independent CPU work;
this is a correctness probe, not a latency benchmark.
"""
import argparse
import json
from pathlib import Path
from time import perf_counter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('case', choices=('attention', 'projection', 'irregular_channels'))
    parser.add_argument('output', type=Path)
    parser.add_argument('--artifact-root', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    import torch
    import furiosa.torch as ft
    from furiosa.torch.profiler import Profiler
    from fxbx import ExecutionFXB
    from tplmachine.execution_plan import export_model

    shapes = {'attention': ((1,6,145,145),(1,6,145,64)),
              'projection': ((677,384),(384,32)),
              'irregular_channels': ((1,1,288,64),(1,1,64,580))}

    class Contract(torch.nn.Module):
        def forward(self, a, b):
            return a @ b

    generator = torch.Generator().manual_seed(91)
    inputs = tuple(torch.randn(shape, generator=generator) for shape in shapes[args.case])
    checked = []

    def validate_prepared(ep):
        for scale in (.125,1.,8.):
            pair = tuple(t*scale for t in inputs)
            torch.testing.assert_close(ep.module()(*pair)/scale**2, (pair[0]@pair[1])/scale**2,
                                       atol=1e-4, rtol=1e-4)
        checked.append(True)

    start = perf_counter()
    result = export_model(Contract().eval(), inputs, args.output/'model.fxbx',
                          artifact_root=args.artifact_root, compile_workers=2,
                          prepared_validator=validate_prepared)
    assert checked, 'Final prepared graph was not validated'
    compile_s = perf_counter()-start
    ft.config.set_cpu_fallback(False)
    rows = []
    trace = args.output/'trace.json'
    with ExecutionFXB(result['output']) as program, torch.no_grad(), Profiler(str(trace)):
        for scale in (.125,1.,8.):
            pair = tuple(t*scale for t in inputs)
            expected = pair[0]@pair[1]
            actual, = program.predict(pair)
            # A bilinear contraction scales by s². Compare the same unit-scale
            # tolerance, and independently check FP64 so CPU rounding isn't truth.
            reference = pair[0].double()@pair[1].double()
            torch.testing.assert_close(actual/scale**2, expected/scale**2, atol=1e-4, rtol=1e-4)
            torch.testing.assert_close(actual.double()/scale**2, reference/scale**2, atol=1e-4, rtol=1e-4)
            rows.append({'scale': scale, 'max_abs': (actual-expected).abs().max().item(),
                         'unit_max_abs': ((actual-expected).abs()/scale**2).max().item(),
                         'npu_fp64_max_abs': (actual.double()-reference).abs().max().item(),
                         'cpu_fp64_max_abs': (expected.double()-reference).abs().max().item()})
    events = json.loads(trace.read_text())['traceEvents']
    tasks = sum('::Task' in event.get('name','') for event in events)
    cpu = sum('run_by_cpu' in event.get('name','') for event in events)
    assert tasks and not cpu and not ft.config.get_cpu_fallback()
    receipt = {'passed': True, 'case': args.case, 'input_shapes': shapes[args.case],
               'unit_atol': 1e-4, 'rtol': 1e-4, 'compile_s': compile_s,
               'npu_tasks': tasks, 'cpu_fallback': cpu, 'cases': rows}
    (args.output/'result.json').write_text(json.dumps(receipt, indent=2)+'\n')
    print(json.dumps(receipt), flush=True)


if __name__ == '__main__':
    main()
