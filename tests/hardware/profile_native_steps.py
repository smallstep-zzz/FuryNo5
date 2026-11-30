"""Where does the time of a native FXB go? Per-step NPU time from the official profiler, with each step's tensors.

usage: profile_native_steps.py PACKAGE.fxbx [--weights WEIGHTS.safetensors] [--iterations 5] [--top 15] --out REPORT.json
Run it on the NPU under the lease (fury run -x -q). It reports the wall time of a predict, the sum of NPU Task time,
how many steps cost under 0.1 ms, and the most expensive steps with their input/output shapes and dtypes. Start here when
a compiled model is slower than expected: one kernel is usually most of it (docs/KERNEL_BOTTLENECK_PLAYBOOK.md).
"""
import argparse, collections, json, os, statistics as st, time
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument('package', type=Path)
parser.add_argument('--weights', type=Path)
parser.add_argument('--iterations', type=int, default=5)
parser.add_argument('--top', type=int, default=15)
parser.add_argument('--out', type=Path, required=True)
args = parser.parse_args()
os.environ['FXBX_TRACE_STEPS'] = '1'

import torch
import furiosa.torch as sdk
from furiosa.torch.profiler import Profiler
from fxbx import ExecutionFXB
from fxbex.execution_fxb import read_execution_plan

plan = read_execution_plan(args.package)
entry = plan['entries']['forward']
tensors, steps = plan['tensors'], entry['steps']
dtypes = {'float32': torch.float32, 'bfloat16': torch.bfloat16, 'int32': torch.int32, 'int64': torch.int64}
example = tuple(torch.rand(tensors[n]['shape']).to(dtypes[tensors[n]['dtype']]) for n in entry['inputs']
                if tensors[n]['kind'] == 'user_input')
weights = {}
if args.weights:
    from safetensors.torch import load_file
    weights = load_file(str(args.weights))
dev = torch.device('furiosa:0')
sync = lambda: sdk.current_stream(dev).synchronize()
with ExecutionFXB(args.package, weights=weights) as model, torch.no_grad():
    for _ in range(5):
        model.predict(example); sync()
    walls = []
    for _ in range(20):
        t = time.perf_counter(); model.predict(example); sync(); walls.append(time.perf_counter() - t)
    trace = str(args.out) + '.trace.json'
    with Profiler(trace):
        for _ in range(args.iterations):
            model.predict(example); sync()
events = json.loads(Path(trace).read_text())['traceEvents']
task = collections.defaultdict(float)
for e in events:
    name = e.get('name', '')
    if '::Task::execution_plan::' in name:
        task[name.split('::Task::', 1)[1]] += e.get('dur', 0) / 1e3 / args.iterations
rows = []
for i, s in enumerate(steps):
    label = f"execution_plan::forward::{i}::{s['kernel']}"
    shape = lambda names: [(n, tensors[n]['shape'], tensors[n]['dtype']) for n in names if n in tensors]
    rows.append(dict(step=i, kernel=s['kernel'], task_ms=round(task.get(label, 0), 4), inputs=shape(s['inputs']),
                     outputs=shape(s['outputs'])))
total = sum(r['task_ms'] for r in rows)
cheap = [r for r in rows if r['task_ms'] < .1]
report = dict(package=str(args.package), steps=len(rows), predict_wall_ms_p50=round(st.median(walls) * 1e3, 3),
              sum_npu_task_ms=round(total, 3), steps_under_0_1ms=len(cheap),
              sum_of_those_ms=round(sum(r['task_ms'] for r in cheap), 3),
              top=sorted(rows, key=lambda r: -r['task_ms'])[:args.top], note='Task time is measured with the profiler on, '
              'which inflates it relative to the un-profiled wall time; compare steps with each other, not with the wall.')
args.out.write_text(json.dumps(report, indent=1))
print(json.dumps({k: v for k, v in report.items() if k not in ('top', 'note')}))
for r in report['top']:
    print(f"step {r['step']:4d} {r['task_ms']:8.3f} ms  in={[(s, d[:4]) for _, s, d in r['inputs']][:3]} out={[(s, d[:4]) for _, s, d in r['outputs']][:2]}")
