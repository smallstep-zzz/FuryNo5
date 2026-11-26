"""Test explicit FP32 arithmetic plus original BF16 write, with real NPU evidence."""
import argparse
import json
from pathlib import Path
import statistics
import time
import torch
from tplmachine.direct_runtime import prepare_model
from tplmachine.torch_backend import trace
from fxbex.settings import npu_lock

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--output', type=Path, required=True)
a = p.parse_args()
a.output.mkdir(parents=True, exist_ok=False)
torch.set_num_threads(2)
torch.manual_seed(81)
report = dict(scope='isolated pointwise, not whole VLM', cases=[])

for op in ('add', 'mul'):
    shape = (64, 1024) if op == 'add' else (1, 40, 2048)
    right_shape = shape if op == 'add' else (2048,)
    for promote in (False, True):
        name = f'{op}-' + ('explicit-fp32' if promote else 'native-bf16')
        directory = a.output / name
        directory.mkdir()
        row = dict(name=name, state='running', atol=0.05, rtol=0.02)
        report['cases'].append(row)
        class Pointwise(torch.nn.Module):
            def forward(self, left, right):
                if promote:
                    left, right = left.float(), right.float()
                value = left + right if op == 'add' else left * right
                return value.bfloat16()
        inputs = (torch.randn(shape, dtype=torch.bfloat16), torch.randn(right_shape, dtype=torch.bfloat16))
        native = lambda x, y: x + y if op == 'add' else x * y
        try:
            with torch.no_grad():
                expected = native(*inputs)
                actual = Pointwise()(*inputs)
                if not torch.equal(actual.view(torch.int16), expected.view(torch.int16)):
                    raise ValueError('CPU bit identity failed')
                row['cpu_bit_identical'] = True
                start = time.perf_counter()
                prepared = prepare_model(Pointwise(), inputs, artifact_root=directory/'artifacts', defer_device=True)
                row['compile_seconds'] = time.perf_counter() - start
                with prepared, npu_lock():
                    output, evidence = trace(directory/'trace.json', lambda: prepared(*inputs)[0])
                    row['trace'] = evidence
                    row['max_abs'] = float((output.float() - expected.float()).abs().max())
                    row['bit_differences'] = int((output.view(torch.int16) != expected.view(torch.int16)).sum())
                    if not torch.allclose(output, expected, atol=row['atol'], rtol=row['rtol']):
                        raise ValueError('Frozen NPU tolerance failed')
                    times = []
                    for repeat in range(3):
                        changed = (inputs[0] + repeat * 0.125, inputs[1])
                        reference = native(*changed)
                        begin = time.perf_counter_ns()
                        result = prepared(*changed)[0]
                        times.append(time.perf_counter_ns() - begin)
                        if not torch.allclose(result, reference, atol=row['atol'], rtol=row['rtol']):
                            raise ValueError('Changed-input NPU tolerance failed')
                    row.update(state='npu_validated', completed_host_call_ns=times,
                               median_completed_host_call_ns=statistics.median(times))
        except Exception as error:
            row.update(state='failed', error_type=type(error).__name__, error=str(error))
        (a.output/'result.json').write_text(json.dumps(report, indent=2)+'\n')
        print(json.dumps({k:v for k,v in row.items() if k!='error'}), flush=True)
