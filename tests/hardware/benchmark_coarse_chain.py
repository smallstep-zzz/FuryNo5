"""Compare identical FP32 TCL arithmetic in split or fused resident-NPU chains."""
import argparse
import gc
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import sys
from time import perf_counter, sleep
import traceback


def digest(path):
    result = sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            result.update(chunk)
    return result.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fixture', type=Path, required=True)
    parser.add_argument('--contract', type=Path, required=True)
    parser.add_argument('--mode', choices=('split', 'fused'), required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--repeats', type=int, default=30)
    args = parser.parse_args()
    if not 3 <= args.repeats <= 1000:
        parser.error('--repeats must be between 3 and 1000')
    args.output.mkdir(exist_ok=False, parents=True)
    report = dict(status='preflight', mode=args.mode, atol=1e-4, rtol=1e-4,
                  scope='captured Conv/activation chain only; not whole-model FPS',
                  compiler_submissions=0, cpu_fallback=False)

    def save():
        staged = args.output/'result.json.tmp'
        staged.write_text(json.dumps(report, indent=2)+'\n')
        staged.replace(args.output/'result.json')

    save()
    phase = 'compile'
    try:
        contract = json.loads(args.contract.read_text())
        if digest(args.fixture) != contract['fixture_sha256']:
            raise ValueError('Fixture SHA256 differs from its contract')
        stages = contract['stages']
        if not isinstance(stages, list) or not 1 <= len(stages) <= 8:
            raise ValueError('Benchmark requires 1..8 stages')
        if any(type(s['bias']) is not bool or type(s['activation']) is not bool for s in stages):
            raise ValueError('Stage bias and activation flags must be boolean')
        import torch
        import torch.nn.functional as functional
        from safetensors.torch import load_file
        from tplmachine.coarse_convolution import emit_conv_chain
        from tplmachine.tcl_conv2d import conv2d_geometry

        torch.set_num_threads(2)
        values = load_file(str(args.fixture), device='cpu')
        required = {'x_bus', 'x_mirror', 'y_bus', 'y_mirror'}
        required.update(f'w{i}' for i in range(len(stages)))
        required.update(f'b{i}' for i, stage in enumerate(stages) if stage['bias'])
        if set(values) != required:
            raise ValueError('Fixture keys differ from the stage contract')
        if any(t.dtype != torch.float32 or t.requires_grad or not t.is_contiguous() for t in values.values()):
            raise ValueError('Fixture must contain frozen contiguous FP32 tensors')
        inputs = [values['x_bus'], values['x_mirror']]
        references = [values['y_bus'], values['y_mirror']]
        examples = []
        with torch.no_grad():
            for input_index, original in enumerate(inputs):
                current = original
                for i, stage in enumerate(stages):
                    if input_index == 0:
                        examples.append(current.detach().clone())
                    dims = stage['dims']
                    weight, bias = values[f'w{i}'], values.get(f'b{i}')
                    operands = [current, weight] + ([bias] if stage['bias'] else [])
                    specs = [dict(shape=list(t.shape), stride=list(t.stride()), dtype='float32') for t in operands]
                    actual_dims, _ = conv2d_geometry(specs, dict(
                        stride=[dims['SH'], dims['SW']], padding=[dims['PH'], dims['PW']],
                        dilation=[1, 1], groups=1))
                    if actual_dims != dims:
                        raise ValueError(f'Stage {i} geometry differs from actual frozen operands')
                    current = functional.conv2d(current, weight, bias,
                        stride=(dims['SH'], dims['SW']), padding=(dims['PH'], dims['PW']))
                    if stage['activation']:
                        current = current * torch.sigmoid(current)
                torch.testing.assert_close(current, references[input_index], atol=1e-4, rtol=1e-4)
        original = current = weight = bias = operands = None
        report.update(cpu_fixture_oracle='passed_before_SDK_import', contract=contract,
                      contract_sha256=digest(args.contract), fixture_sha256=digest(args.fixture))
        groups = [list(range(len(stages)))] if args.mode == 'fused' else [[i] for i in range(len(stages))]
        sources = [emit_conv_chain([(stages[i]['dims'], stages[i]['bias'], stages[i]['activation'])
                                   for i in group]) for group in groups]
        for i, source in enumerate(sources):
            (args.output/f'kernel-{i}.tcl').write_text(source)
        report.update(tcl_sha256=[sha256(s.encode()).hexdigest() for s in sources],
                      outer_runtime_calls_per_inference=len(groups),
                      compiler_options=dict(implicit_type_casting=False,
                          implicit_type_casting_all_activation=False, fusion=8, mesh='Single', cpu_fallback=False))
        save()

        import furiosa.torch as sdk
        from furiosa.torch.profiler import Profiler
        from fxbex.settings import npu_lock, delegate_npu_lock
        from tplmachine.evidence import coverage

        sdk.config.set_cpu_fallback(False)
        sdk.set_fusion(8)
        sdk.set_mesh_kind(sdk.MeshKind.Single())

        class Kernel(torch.nn.Module):
            def __init__(self, source, group):
                super().__init__()
                self.kernel = sdk.TclModule(source)
                self.names = []
                for index in group:
                    for name in [f'w{index}'] + ([f'b{index}'] if stages[index]['bias'] else []):
                        self.register_buffer(name, values[name])
                        self.names.append(name)

            def forward(self, x):
                return self.kernel(x, *(getattr(self, name) for name in self.names))[0]

        def execute():
            nonlocal phase
            modules, resident, compile_times = [], [], []
            wrapper = graph = compiled = runner = device_value = actual = expected = None
            device = torch.device('furiosa:0')
            try:
                report['status'] = 'compiling'
                save()
                for source, group in zip(sources, groups, strict=True):
                    wrapper = Kernel(source, group).eval().requires_grad_(False)
                    graph = torch.export.export(wrapper, (examples[group[0]],), strict=False)
                    started = perf_counter()
                    report['compiler_submissions'] += 1
                    compiled = sdk.CompileModule.from_exported(graph, compiler_config=sdk.config.CompilerConfig(
                        implicit_type_casting=False, implicit_type_casting_all_activation=False))
                    compile_times.append(perf_counter()-started)
                    modules.append(compiled)
                report.update(compile_seconds=compile_times, compile_total_seconds=sum(compile_times),
                              status='runtime_validation')
                save()
                phase = 'runtime'
                for runner in modules:
                    runner.to(device)
                resident = [x.to(device) for x in inputs]

                def invoke(value):
                    for module in modules:
                        value = module(value)
                    return value

                checks = []
                for device_value, expected in zip(resident, references, strict=True):
                    actual = invoke(device_value).cpu()
                    torch.testing.assert_close(actual, expected, atol=1e-4, rtol=1e-4)
                    checks.append(float((actual-expected).abs().max()))
                traces, per_module, cpu_count = [], [], 0
                device_value = resident[0]
                # SDK task UIDs are artifact-local: isolate each official trace.
                for index, runner in enumerate(modules):
                    trace_path = args.output/f'trace-{index}.json'
                    with Profiler(str(trace_path)):
                        sleep(.08)
                        device_value = runner(device_value)
                        sdk.current_stream(device).synchronize()
                        sleep(.03)
                    events = json.loads(trace_path.read_text())['traceEvents']
                    evidence = coverage(events, 1)
                    fallback = sum(e.get('name') == 'run_by_cpu' for e in events)
                    per_module.append(evidence)
                    cpu_count += fallback
                    report.update(trace_partial=per_module, cpu_fallback=cpu_count)
                    for event in events:
                        traces.append(dict(event, args=dict(event.get('args', {}), benchmark_module_index=index)))
                    if not evidence['npu_tasks'] or evidence['unknown_graphs'] or fallback:
                        raise RuntimeError(f'Module {index} failed official NPU coverage/fallback gates')
                (args.output/'trace.json').write_text(json.dumps(dict(traceEvents=traces)))
                actual = device_value.cpu()
                torch.testing.assert_close(actual, references[0], atol=1e-4, rtol=1e-4)
                aggregate = dict(method='sum of separately profiled artifact-local SDK coverage',
                    expected_invocations=len(modules),
                    observed_task_uid_groups=sum(c['observed_task_uid_groups'] for c in per_module),
                    unknown_graphs=sum(c['unknown_graphs'] for c in per_module),
                    npu_tasks=sum(c['npu_tasks'] for c in per_module), per_module=per_module)
                for index in range(3):
                    actual = invoke(resident[index % len(resident)]).cpu()
                    sdk.current_stream(device).synchronize()
                samples = []
                for index in range(args.repeats):
                    started = perf_counter()
                    actual = invoke(resident[index % len(resident)]).cpu()
                    sdk.current_stream(device).synchronize()
                    samples.append(perf_counter()-started)
                report.update(status='passed', max_abs=checks, trace=aggregate, cpu_fallback=cpu_count,
                    timing=dict(median_s=median(samples), samples_s=samples, warmups=3,
                        scope='resident NPU input through chain to completed CPU output; unprofiled; excludes compile/load/H2D/preprocessing'))
            finally:
                # Drop every device owner and loop reference while the lease lives.
                wrapper = graph = compiled = runner = device_value = actual = expected = None
                modules.clear()
                resident.clear()
                values.clear()
                inputs.clear()
                references.clear()
                examples.clear()
                if sys.exc_info()[2] is not None:
                    traceback.clear_frames(sys.exc_info()[2])
                gc.collect()
                if phase == 'runtime':
                    sdk.current_stream(device).synchronize()

        with torch.no_grad(), npu_lock() as lease, delegate_npu_lock(lease):
            execute()
        save()
        return 0
    except Exception as error:
        report.update(status=f'{phase}_failed', error_type=type(error).__name__, error=str(error)[-6000:])
        (args.output/'traceback.log').write_text(traceback.format_exc())
        save()
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
