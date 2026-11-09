"""One generic BMM→ReLU native-EDF gate; no model IDs or performance claims."""
import json
import os
from pathlib import Path
import statistics
import sys
import time
from importlib.metadata import version
from unittest.mock import patch

os.environ['FXBX_TRACE_STEPS'] = '1'
os.environ.setdefault('RAYON_NUM_THREADS', '5')
import torch
from tclmachine import export_model
from fxbx import GraphFXB
from furiosa.torch.profiler import Profiler
from furiosa.torch.config import get_cpu_fallback


class BMMRelu(torch.nn.Module):
    def forward(self, x, y):
        return torch.relu(torch.bmm(x, y))


def main():
    root = Path(sys.argv[1])
    root.mkdir(parents=True, exist_ok=False)
    phase = 'prepare'
    try:
        torch.set_num_threads(2)
        torch.manual_seed(61093)
        model = BMMRelu().eval().requires_grad_(False)
        calls = []
        with torch.no_grad():
            for _ in range(13):
                args = (torch.randn(2, 4, 8, dtype=torch.bfloat16),
                        torch.randn(2, 8, 6, dtype=torch.bfloat16))
                calls.append((args, model(*args)))
        phase = 'compile'
        report = export_model(model, calls[0][0], root/'bmm-relu.fxb', compile_workers=1)
        assert report['regions'] == 1 and report['fusion']['applied'], report
        phase = 'load_execute'
        times, actuals = [], []
        with patch('furiosa.torch.compiler.compile', side_effect=AssertionError('runtime compilation forbidden')):
            with GraphFXB(root/'bmm-relu.fxb', weights=model.state_dict()) as runtime:
                assert not get_cpu_fallback()
                with Profiler(str(root/'trace.json')):
                    for args, _ in calls:
                        started = time.perf_counter()
                        actual, = runtime.predict(args)
                        times.append(time.perf_counter()-started)
                        actuals.append(actual)
        phase = 'numerical_and_trace_gate'
        for actual, (_, expected) in zip(actuals, calls):
            torch.testing.assert_close(actual, expected, atol=.02, rtol=.02)
        events = json.loads((root/'trace.json').read_text())['traceEvents']
        steps = {e['name'] for e in events if e.get('name', '').startswith('execution_plan::')}
        tasks = [e for e in events if '::Task::execution_plan::' in e.get('name', '')]
        npu = {e['name'].split('::Task::', 1)[1] for e in tasks}
        cpu = sum(e.get('name') == 'run_by_cpu' for e in events)
        assert steps == npu and len(npu) == 1 and len(tasks) >= len(calls) and cpu == 0
        result = {'status': 'passed', 'regions': report['regions'], 'automatic_fusion': True,
                  'shape': [[2, 4, 8], [2, 8, 6]], 'dtype': 'bfloat16', 'fusion': 8, 'mesh': 'single',
                  'calls': len(calls), 'changed_input_calls': len(calls)-1,
                  'npu_confirmed_steps': len(npu), 'npu_task_events': len(tasks), 'cpu_routes': cpu,
                  'max_abs': max(float((a.float()-e.float()).abs().max()) for a, (_, e) in zip(actuals, calls)),
                  'first_call_s': times[0], 'repeat_median_s': statistics.median(times[1:]),
                  'timing_scope': 'profiled host request including transfers and trace overhead; not a benchmark',
                  'build_timings_s': report['timings_s'],
                  'versions': {p: version(p) for p in ('torch', 'furiosa-torch', 'furiosa-tcc', 'fxbx')},
                  'physical_hbm_bytes': None, 'report_dir': str(root)}
    except Exception as error:
        result = {'status': 'failed', 'phase': phase, 'error_type': type(error).__name__,
                  'error': str(error)[:1800], 'report_dir': str(root)}
        (root/'summary.json').write_text(json.dumps(result, indent=2))
        print(json.dumps(result), flush=True)
        raise
    (root/'summary.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
