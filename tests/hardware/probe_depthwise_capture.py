"""Qualify the shared causal-depthwise rule through capture, FXB and reload."""
import argparse
import json
import os
import time
import traceback
from pathlib import Path

os.environ['FXBX_TRACE_STEPS'] = '1'


def main():
    import torch
    from fxbx import GraphFXB
    from furiosa.torch.config import set_cpu_fallback
    from furiosa.torch.profiler import Profiler
    from tplmachine.execution_plan import export_model
    from tplmachine.evidence import execution_plan_coverage

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    torch.manual_seed(20261110)
    set_cpu_fallback(False)

    class Conv(torch.nn.Module):
        def __init__(self, kernel, strided):
            super().__init__()
            self.kernel, self.strided = kernel, strided

        def forward(self, x, weight):
            if self.strided:
                x = x.transpose(1, 2)
            return torch.nn.functional.conv1d(x, weight, padding=self.kernel - 1,
                                              groups=weight.shape[0])

    rows = []
    for channels, kernel, strided in ((1024, 3, False), (6144, 4, False), (1024, 3, True)):
        root = args.out / f'c{channels}_k{kernel}_strided{int(strided)}'
        root.mkdir()
        row = {'channels': channels, 'kernel': kernel, 'strided': strided, 'status': 'failed'}
        start = time.perf_counter()
        try:
            shape = (1, 16, channels) if strided else (1, channels, 16)
            inputs = (torch.randn(shape, dtype=torch.bfloat16),
                      torch.randn(channels, 1, kernel, dtype=torch.bfloat16))
            model = Conv(kernel, strided).eval()
            built = export_model(model, inputs, root / 'model.fxb',
                                 artifact_root=root / 'artifacts', compile_workers=2)
            row['compile_and_package_s'] = time.perf_counter() - start
            variants = [tuple(x + i * .03125 for x in inputs) for i in range(5)]
            expected = [model(*x) for x in variants]
            times, errors = [], []
            with GraphFXB(root / 'model.fxb') as runtime:
                for i, values in enumerate(variants):
                    t = time.perf_counter()
                    if i == 0:
                        with Profiler(str(root / 'trace.json')):
                            actual, = runtime.predict(values)
                    else:
                        actual, = runtime.predict(values)
                    times.append(time.perf_counter() - t)
                    torch.testing.assert_close(actual, expected[i], atol=0, rtol=0)
                    errors.append(float((actual.float() - expected[i].float()).abs().max()))
            events = json.loads((root / 'trace.json').read_text())['traceEvents']
            coverage = execution_plan_coverage(json.loads(Path(built['plan']).read_text()), events)
            assert coverage['expected_compute_graphs'] and not coverage['unknown_graphs']
            cpu = sum(e.get('name') == 'run_by_cpu' for e in events)
            assert cpu == 0
            row.update(status='passed', repeats=5, bitwise_reference=True,
                       max_abs_error=max(errors), call_s=times, coverage=coverage, cpu_routes=cpu)
        except Exception as exc:
            row.update(error_type=type(exc).__name__, error=str(exc)[-1800:])
            (root / 'failure.txt').write_text(traceback.format_exc())
        row['wall_s'] = time.perf_counter() - start
        rows.append(row)
        (args.out / 'summary.json').write_text(json.dumps(rows, indent=2))
        print(json.dumps(row), flush=True)
    if any(row['status'] != 'passed' for row in rows):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
