"""Compile 2–4 macro units of a trusted captured stage, with NPU-only dispatch."""
import argparse
import gc
from hashlib import sha256
import json
import operator
from pathlib import Path
from statistics import median
from time import perf_counter, sleep
import traceback


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--captured', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--parts', type=int, choices=(2, 3, 4), default=2)
    a = p.parse_args()
    a.output.mkdir(exist_ok=False)
    report = dict(status='preflight', sdk_module_build_calls=0,
                  scope='captured stage macro units; not whole-model acceptance')

    def save():
        (a.output/'result.json').write_text(json.dumps(report, indent=2)+'\n')

    save()
    phase = 'preflight'
    try:
        contract = json.loads((a.captured/'contract.json').read_text())
        for name in ('stage.pt2', 'samples.safetensors'):
            if sha256((a.captured/name).read_bytes()).hexdigest() != contract[name+'_sha256']:
                raise ValueError('Captured artifact checksum differs: '+name)
        import torch
        import furiosa.torch as sdk
        from safetensors.torch import load_file
        from torch.utils import _pytree
        from tplmachine.coarse_partition import partition_exported
        from tplmachine.public_decompositions import inference_decompositions
        from tplmachine.spatial_convolution import lower_coarse_spatial_convolutions
        from tplmachine.pooling_rules import lower_coarse_fp32_pools
        from tplmachine.coarse_scalars import lower_coarse_scalar_muls
        from tplmachine.export import normalize_metadata_assertions
        from tplmachine.evidence import coverage
        from fxbex.settings import npu_lock, delegate_npu_lock
        from furiosa.torch.profiler import Profiler
        torch.set_num_threads(2)
        sdk.config.set_cpu_fallback(False)
        sdk.set_fusion(8)
        sdk.set_mesh_kind(sdk.MeshKind.Single())
        data = load_file(str(a.captured/'samples.safetensors'))
        cases = contract.get('cases', ['bus', 'mirror'])
        if not isinstance(cases, list) or len(cases) != 2 or len(set(cases)) != 2 or not all(isinstance(c, str) for c in cases):
            raise ValueError('Capture requires two named reference cases')
        samples = {case: tuple(data[f'{case}_x{i}'] for i in range(contract['arity']['inputs']))
                   for case in cases}
        references = {case: tuple(data[f'{case}_y{i}'] for i in range(contract['arity']['outputs']))
                      for case in samples}
        original = torch.export.load(a.captured/'stage.pt2')
        flat = lambda value: tuple(_pytree.tree_flatten(value)[0])
        with torch.no_grad():
            for case, xs in samples.items():
                for got, expected in zip(flat(original.module()(*xs)), references[case], strict=True):
                    torch.testing.assert_close(got, expected, atol=0, rtol=0)
            phase = 'partition'
            root, exports, cpu_args = partition_exported(original, samples[cases[0]], a.parts)
            for case, xs in samples.items():
                for got, expected in zip(flat(root(*xs)), references[case], strict=True):
                    torch.testing.assert_close(got, expected, atol=0, rtol=0)
            report.update(partition=root.meta['coarse_partition'], original_cpu_reference='bitwise_equal',
                          partitions={}, contract=contract)
            (a.output/'dispatch.py').write_text(root.code)
            save()
            compiled = {}
            decompositions = inference_decompositions()
            for name, exported in exports.items():
                phase = 'lowering:'+name
                args = cpu_args[name]
                graph = exported.run_decompositions(decompositions)
                graph, convs = lower_coarse_spatial_convolutions(graph, args, decompositions)
                graph, pools = lower_coarse_fp32_pools(graph, args, decompositions)
                graph, scalars = lower_coarse_scalar_muls(graph, args, decompositions)
                normalize_metadata_assertions(graph)
                (a.output/(name+'-prepared.py')).write_text(graph.graph_module.code)
                report['partitions'][name] = dict(coarse_convolutions=convs, coarse_pools=pools,
                                                  tcl_scalars=scalars, status='compiling')
                phase = 'compile:'+name
                report.update(status=phase, sdk_module_build_calls=report['sdk_module_build_calls']+1)
                save()
                started = perf_counter()
                compiled[name] = sdk.CompileModule.from_exported(graph, compiler_config=sdk.config.CompilerConfig(
                    implicit_type_casting=False, implicit_type_casting_all_activation=False))
                report['partitions'][name].update(status='compiled', compile_seconds=perf_counter()-started)
                del graph
                gc.collect()
                save()
            phase = 'runtime'
            resident, constants = {}, {}

            class NPUDispatch(torch.fx.Interpreter):
                def call_module(self, target, args, kwargs):
                    if target not in compiled or kwargs:
                        raise ValueError('Uncompiled macro dispatch: '+target)
                    return compiled[target](*args)

                def fetch_attr(self, target):
                    if target not in constants:
                        value = super().fetch_attr(target)
                        if not isinstance(value, torch.Tensor) or value.requires_grad:
                            raise ValueError('Dispatch state must be a frozen Tensor: '+target)
                        constants[target] = value.to('furiosa:0')
                    return constants[target]

                def call_function(self, target, args, kwargs):
                    if (target is not operator.getitem or kwargs or len(args) != 2
                            or not isinstance(args[0], (tuple, list)) or type(args[1]) is not int):
                        raise ValueError('Uncompiled root Tensor math')
                    return operator.getitem(*args)

            with npu_lock() as lease, delegate_npu_lock(lease):
                dispatch = None
                module = None
                try:
                    for module in compiled.values():
                        module.to('furiosa:0')
                    resident = {case: tuple(x.to('furiosa:0') for x in xs) for case, xs in samples.items()}
                    dispatch = NPUDispatch(root)

                    def invoke(case):
                        return tuple(y.cpu() for y in flat(dispatch.run(*resident[case])))

                    checks = {}
                    for case in resident:
                        actual = invoke(case)
                        for got, expected in zip(actual, references[case], strict=True):
                            torch.testing.assert_close(got, expected, atol=1e-3, rtol=1e-4)
                        checks[case] = max(float((x-y).abs().max()) for x, y in zip(actual, references[case], strict=True))
                    # IDs are artifact-local: prove each compile instance separately.
                    traces = {}
                    for name, module in compiled.items():
                        trace = a.output/(name+'-trace.json')
                        args_npu = tuple(x.to('furiosa:0') for x in cpu_args[name])
                        with Profiler(str(trace)):
                            sleep(.08)
                            part_output = module(*args_npu)
                            for y in flat(part_output):
                                y.cpu()
                            sdk.current_stream(torch.device('furiosa:0')).synchronize()
                            sleep(.03)
                        events = json.loads(trace.read_text())['traceEvents']
                        cov = coverage(events, 1)
                        cpu = sum(e.get('name') == 'run_by_cpu' for e in events)
                        assert cov['npu_tasks'] and not cov['unknown_graphs'] and not cpu
                        traces[name] = dict(coverage=cov, cpu_fallback=cpu)
                        part_output = args_npu = None
                    for _ in range(3):
                        invoke(cases[0])
                    times = []
                    for i in range(20):
                        started = perf_counter()
                        invoke(cases[i % 2])
                        sdk.current_stream(torch.device('furiosa:0')).synchronize()
                        times.append(perf_counter()-started)
                    report.update(status='passed', outer_calls=len(compiled), max_abs=checks,
                                  atol=1e-3, rtol=1e-4, traces=traces,
                                  dispatch_model_cpu_ops=0, timing=dict(median_s=median(times), samples_s=times))
                finally:
                    part_output = args_npu = module = dispatch = None
                    resident.clear()
                    constants.clear()
                    compiled.clear()
                    gc.collect()
                    sdk.current_stream(torch.device('furiosa:0')).synchronize()
            save()
        return 0
    except Exception as error:
        report.update(status=phase+'_failed', error_type=type(error).__name__, error=str(error)[-7000:])
        if hasattr(error, 'partition_metadata'):
            report['partition'] = error.partition_metadata
        (a.output/'traceback.log').write_text(traceback.format_exc())
        save()
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
