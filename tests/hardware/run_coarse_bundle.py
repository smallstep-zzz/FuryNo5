"""Replay four trusted NN stage bundles with direct NPU-to-NPU dispatch."""
import argparse
from contextlib import ExitStack, contextmanager
import gc
from hashlib import sha256
import importlib
import json
from pathlib import Path
from statistics import median
import sys
from time import perf_counter, sleep
import traceback
from unittest.mock import patch

from build_coarse_bundle import (capture_data, checked_path, digest, flat_tensors,
                                 refresh_prepared_metadata, sdk_identity, tensor_hash, tensor_spec, write_json)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundles', type=Path, nargs=4, required=True, metavar=('STEM','BACKBONE','NECK','DECODE'))
    parser.add_argument('--input-capture', type=Path, required=True)
    parser.add_argument('--reference-capture', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--repeats', type=int, default=30)
    parser.add_argument('--expected-units', type=int, nargs=4, default=[1,4,4,4],
                        metavar=('STEM','BACKBONE','NECK','DECODE'),
                        help='Exact required leaf counts in the four trusted bundles (default: 1 4 4 4)')
    parser.add_argument('--cpu-ranking', type=Path, help='Optional trusted captured ranking directory; explicitly host postprocessing')
    parser.add_argument('--source-image', type=Path,
                        help='Also measure pinned YOLO640 JPEG decode, preprocessing, fresh H2D, NN and declared host ranking')
    parser.add_argument('--preprocess-method', choices=('original','numpy_planar'), default='original')
    parser.add_argument('--prefetch-images', action='store_true',
                        help='Also measure a bounded one-frame CPU prefetch pipeline; report throughput separately from latency')
    args = parser.parse_args()
    if not 3 <= args.repeats <= 1000:
        parser.error('--repeats must be3..1000')
    if args.expected_units[0] != 1 or any(not 1 <= count <= 4 for count in args.expected_units):
        parser.error('--expected-units requires stem=1 and every count in1..4')
    if args.source_image and not args.cpu_ranking:
        parser.error('--source-image requires explicit --cpu-ranking')
    if args.prefetch_images and not args.source_image:
        parser.error('--prefetch-images requires --source-image')
    total_units = sum(args.expected_units)
    args.output.mkdir(parents=True,exist_ok=False)
    report = dict(status='preflight', scope=f'{total_units}-unit NPU NN body to packed output; ranking excluded by default',
                  expected_units=args.expected_units,
                  atol=1e-3,rtol=1e-4,declared_cpu_postprocess='ranking' if args.cpu_ranking else None)
    write_json(args.output/'result.json',report)
    phase = 'preflight'
    try:
        manifests = []
        for root in args.bundles:
            manifest = json.loads((root/'stage.json').read_text())
            if manifest.get('schema') != 'coarse-stage-bundle.v1':
                raise ValueError('Unknown bundle schema')
            required = {manifest['dispatch'],manifest['fixed']}
            for descriptor in manifest['units'].values():
                required.update((descriptor['prepared'],descriptor['capture']+'/execution_plan.json'))
            if not required <= manifest['files'].keys():
                raise ValueError('Bundle omitted a referenced payload hash')
            if sha256(json.dumps(manifest['fixed_metadata'],sort_keys=True).encode()).hexdigest() != manifest['fixed_metadata_sha256']:
                raise ValueError('Fixed tensor metadata hash differs')
            for name, checksum in manifest['files'].items():
                if digest(checked_path(root,name)) != checksum:
                    raise ValueError('Bundle payload checksum differs: '+str(root/name))
            if any(port['name'] is None for group in manifest['ports'].values() for port in group):
                raise ValueError('Pipeline requires explicit original ONNX port names in capture contracts')
            manifests.append(manifest)
        expected_stages = ['stem','backbone_after_stem','neck','decode_before_topk']
        if [m['source_contract']['stage'] for m in manifests] != expected_stages:
            raise ValueError('Bundles must be stem/backbone/neck/decode in source order')
        if [len(m['units']) for m in manifests] != args.expected_units:
            raise ValueError('Bundle leaf counts differ from explicitly required --expected-units')
        source_sha = manifests[0]['source_contract']['source_model_sha256']
        cases = manifests[0]['source_contract']['cases']
        if any(m['source_contract']['source_model_sha256'] != source_sha
               or m['source_contract']['cases'] != cases for m in manifests):
            raise ValueError('Bundle source or CPU case provenance differs')
        # Port identity comes from the pinned ONNX graph, never sample inference.
        available = {port['name']:port for port in manifests[0]['ports']['inputs']}
        if len(available) != len(manifests[0]['ports']['inputs']):
            raise ValueError('Duplicate global input ports')
        for manifest in manifests:
            for port in manifest['ports']['inputs']:
                previous = available.get(port['name'])
                if previous is None or previous['spec'] != port['spec'] or previous['case_sha256'] != port['case_sha256']:
                    raise ValueError('Named port ABI/CPU fingerprint mismatch: '+port['name'])
            for port in manifest['ports']['outputs']:
                if port['name'] in available:
                    raise ValueError('Duplicate producer for port '+port['name'])
                available[port['name']] = port
        import torch
        import furiosa.torch as sdk
        from safetensors.torch import load_file
        from fxbex.replay import replay
        from fxbex.settings import npu_lock, delegate_npu_lock
        from furiosa.torch.profiler import Profiler
        from tplmachine.evidence import coverage

        torch.set_num_threads(2)
        sdk.config.set_cpu_fallback(False)
        sdk.set_fusion(8)
        sdk.set_mesh_kind(sdk.MeshKind.Single())
        identity = sdk_identity(sdk,torch)
        if any(m['sdk'] != identity for m in manifests):
            raise ValueError('SDK packages/preprocessing source hashes differ from bundle')
        input_contract, inputs, _ = capture_data(args.input_capture,torch)
        reference_contract, _, references = capture_data(args.reference_capture,torch)
        if any(c['source_model_sha256'] != source_sha or c['cases'] != cases for c in (input_contract,reference_contract)):
            raise ValueError('Validation input/reference provenance differs')
        for port_index, port in enumerate(manifests[0]['ports']['inputs']):
            for case in cases:
                if tensor_spec(inputs[case][port_index]) != port['spec'] or tensor_hash(inputs[case][port_index],torch) != port['case_sha256'][case]:
                    raise ValueError('Global input capture differs from named port')
        for port_index, port in enumerate(manifests[-1]['ports']['outputs']):
            for case in cases:
                if tensor_spec(references[case][port_index]) != port['spec'] or tensor_hash(references[case][port_index],torch) != port['case_sha256'][case]:
                    raise ValueError('Final CPU reference differs from named port')
        ranking_model, ranking_references = None, None
        if args.cpu_ranking:
            rank_contract, _, ranking_references = capture_data(args.cpu_ranking,torch)
            if rank_contract['source_model_sha256'] != source_sha or rank_contract['cases'] != cases:
                raise ValueError('CPU ranking provenance differs')
            ranking_ep = torch.export.load(args.cpu_ranking/'stage.pt2')
            ranking_model = ranking_ep.module()
            ranking_ep = None
        preprocess = None
        if args.source_image:
            import numpy as np
            from PIL import Image, ImageOps
            if cases != ['bus','mirrored_bus'] or len(inputs[cases[0]]) != 1:
                raise ValueError('JPEG path only supports the pinned two-case YOLO640 fixture')
            if digest(args.source_image) != 'c02019c4979c191eb739ddd944445ef408dad5679acab6fd520ef9d434bfbc63':
                raise ValueError('JPEG source differs from pinned YOLO fixture')

            def preprocess(case):
                with Image.open(args.source_image) as image:
                    resized = ImageOps.fit(image.convert('RGB'),(640,640))
                if case == 'mirrored_bus':
                    resized = ImageOps.mirror(resized)
                array = np.array(resized,dtype=np.float32).transpose(2,0,1)[None]
                if args.preprocess_method == 'numpy_planar':
                    array = np.ascontiguousarray(array)
                array = array/255.
                return (torch.from_numpy(array).contiguous(),)

            for case in cases:
                generated = preprocess(case)
                if any(tensor_spec(a) != tensor_spec(b) or tensor_hash(a,torch) != tensor_hash(b,torch)
                       for a,b in zip(generated,inputs[case],strict=True)):
                    raise ValueError('JPEG preprocessing differs from captured original input')
        dispatches = [json.loads(checked_path(root,m['dispatch']).read_text()) for root,m in zip(args.bundles,manifests,strict=True)]
        report.update(bundle_sha256=[digest(root/'stage.json') for root in args.bundles],
                      source_model_sha256=source_sha, named_ports=[m['ports'] for m in manifests],
                      outer_runtime_calls_per_inference=total_units,sdk=identity)
        write_json(args.output/'result.json',report)

        @contextmanager
        def forbid_compilation():
            def forbidden(*unused,**unused_keywords):
                raise RuntimeError('Compiler invocation forbidden during loaded NN inference')
            native = importlib.import_module('furiosa.torch._C')
            with ExitStack() as stack:
                stack.enter_context(patch.object(sdk.compiler,'compile',forbidden))
                for name in ('compile','compile_raw_dfg'):
                    if hasattr(native.compiler,name):
                        stack.enter_context(patch.object(native.compiler,name,forbidden))
                yield

        def execute():
            nonlocal phase, ranking_model
            modules, fixed, resident, observed = {}, {}, {}, {}
            replay_stats = []
            module = exported = states = value = actual = expected = part_output = profile_cpu = None
            rank_actual = cpu_outputs = host_inputs = fresh_inputs = None
            device = torch.device('furiosa:0')
            try:
                phase = 'replay_load'
                report['status'] = phase
                write_json(args.output/'result.json',report)
                config = sdk.config.CompilerConfig(implicit_type_casting=False,implicit_type_casting_all_activation=False)
                for stage_index,(root,manifest) in enumerate(zip(args.bundles,manifests,strict=True)):
                    for name,descriptor in manifest['units'].items():
                        report['loading_unit'] = f'{stage_index}/{name}'
                        write_json(args.output/'result.json',report)
                        exported = torch.export.load(checked_path(root,descriptor['prepared']))
                        refresh = refresh_prepared_metadata(exported,descriptor['input_metadata'])
                        report.setdefault('metadata_refresh',{})[f'{stage_index}/{name}'] = refresh
                        with replay(checked_path(root,descriptor['capture']),guard_native=True) as stats:
                            module = sdk.CompileModule.from_exported(exported,compiler_config=config)
                        if stats.replay_hits != 1 or stats.compile_calls != 0:
                            raise ValueError('Unit reload was not exactly one recorded Runnable hit')
                        replay_stats.append(stats)
                        modules[f'{stage_index}/{name}'] = module
                        module = exported = None
                    states = load_file(str(checked_path(root,manifest['fixed'])),device='cpu')
                    if set(states) != set(manifest['fixed_metadata']):
                        raise ValueError('Fixed root tensor keys differ')
                    for key,value in states.items():
                        if tensor_spec(value) != manifest['fixed_metadata'][key]:
                            raise ValueError('Fixed root tensor metadata differs: '+key)
                    fixed[stage_index] = states
                    states = value = None
                after_load = [(s.compile_calls,s.replay_hits) for s in replay_stats]
                report['replay'] = dict(hits=sum(s.replay_hits for s in replay_stats),native_compile_calls=0)

                def decode(argument, environment):
                    if not isinstance(argument,dict) or len(argument) != 1:
                        raise ValueError('Invalid dispatch argument')
                    if 'ref' in argument:
                        return environment[argument['ref']]
                    if 'tuple' in argument:
                        return tuple(decode(item,environment) for item in argument['tuple'])
                    if 'list' in argument:
                        return [decode(item,environment) for item in argument['list']]
                    raise ValueError('Unknown dispatch argument tag')

                def stage_call(stage_index, stage_inputs, capture_args, counts):
                    graph = dispatches[stage_index]
                    if graph.get('schema') != 'coarse-dispatch.v1' or len(stage_inputs) != graph['input_count']:
                        raise ValueError('Invalid stage dispatch/input arity')
                    environment = {}
                    for instruction in graph['instructions']:
                        name,op = instruction['name'],instruction['op']
                        if name in environment:
                            raise ValueError('Duplicate dispatch node')
                        if op == 'placeholder':
                            environment[name] = stage_inputs[instruction['index']]
                        elif op == 'get_attr':
                            environment[name] = fixed[stage_index][instruction['key']]
                        elif op == 'call_module':
                            key = f'{stage_index}/{instruction["target"]}'
                            arguments = decode(instruction['args'],environment)
                            if (key not in modules or not isinstance(arguments,tuple)
                                    or not all(isinstance(t,torch.Tensor) and t.device.type == device.type for t in arguments)):
                                raise ValueError('Dispatch requires known unit and flat resident NPU arguments')
                            counts[key] += 1
                            if capture_args:
                                if key in observed:
                                    raise ValueError('Observed duplicate unit invocation')
                                observed[key] = arguments
                            result = modules[key](*arguments)
                            flat_tensors(result,torch)
                            environment[name] = result
                        elif op == 'getitem':
                            container = decode(instruction['container'],environment)
                            if not isinstance(container,(tuple,list)) or type(instruction['index']) is not int:
                                raise ValueError('Root indexing must extract tuple/list, never Tensor math')
                            environment[name] = container[instruction['index']]
                        elif op == 'output':
                            return flat_tensors(decode(instruction['value'],environment),torch)
                        else:
                            raise ValueError('Uncompiled root operation '+str(op))
                    raise ValueError('Dispatch has no output')

                def invoke(case, capture_args=False, input_values=None):
                    values = resident[case] if input_values is None else input_values
                    feeds = {port['name']:value for port,value in zip(manifests[0]['ports']['inputs'],values,strict=True)}
                    counts = {key:0 for key in modules}
                    for stage_index,manifest in enumerate(manifests):
                        stage_inputs = tuple(feeds[port['name']] for port in manifest['ports']['inputs'])
                        outputs = stage_call(stage_index,stage_inputs,capture_args,counts)
                        for port,value in zip(manifest['ports']['outputs'],outputs,strict=True):
                            if not isinstance(value,torch.Tensor) or value.device.type != device.type:
                                raise ValueError('Stage output left the NPU')
                            feeds[port['name']] = value
                    if any(count != 1 for count in counts.values()):
                        raise ValueError('Each leaf must execute exactly once per NN inference')
                    outputs = tuple(feeds[port['name']] for port in manifests[-1]['ports']['outputs'])
                    if any(value.dtype != torch.float32 for value in outputs):
                        raise ValueError('Final NN output dtype changed')
                    return tuple(value.cpu() for value in outputs)

                with forbid_compilation():
                    phase = 'device_load'
                    for module in modules.values():
                        module.to(device)
                    for stage_index in fixed:
                        fixed[stage_index] = {key:value.to(device) for key,value in fixed[stage_index].items()}
                    resident = {case:tuple(value.to(device) for value in inputs[case]) for case in cases}
                    module = value = None
                    phase = 'runtime_validation'
                    report['status'] = phase
                    write_json(args.output/'result.json',report)
                    checks, ranking_checks = {}, {}
                    for index,case in enumerate(cases):
                        actual = invoke(case,capture_args=index == 0)
                        torch.testing.assert_close(actual,references[case],atol=1e-3,rtol=1e-4)
                        checks[case] = max(float((a-b).abs().max()) for a,b in zip(actual,references[case],strict=True))
                        if ranking_model is not None:
                            rank_actual = flat_tensors(ranking_model(*actual),torch)
                            torch.testing.assert_close(rank_actual,ranking_references[case],atol=1e-3,rtol=1e-4)
                            ranking_checks[case] = max(float((a-b).abs().max()) for a,b in zip(rank_actual,ranking_references[case],strict=True))
                    if set(observed) != set(modules):
                        raise ValueError('Did not observe real NPU arguments for every leaf')
                    traces = {}
                    for key,module in modules.items():
                        trace_path = args.output/('trace-'+key.replace('/','-')+'.json')
                        with Profiler(str(trace_path)):
                            sleep(.08)
                            part_output = module(*observed[key])
                            profile_cpu = tuple(tensor.cpu() for tensor in flat_tensors(part_output,torch))
                            sdk.current_stream(device).synchronize()
                            sleep(.03)
                        events = json.loads(trace_path.read_text())['traceEvents']
                        cov = coverage(events,1)
                        cpu = sum(event.get('name') == 'run_by_cpu' for event in events)
                        traces[key] = dict(coverage=cov,cpu_fallback=cpu)
                        if not cov['npu_tasks'] or cov['unknown_graphs'] or cpu:
                            raise ValueError('Official leaf trace failed coverage/fallback: '+key)
                        part_output = profile_cpu = None
                    observed.clear()
                    for index in range(3):
                        cpu_outputs = invoke(cases[index % len(cases)])
                        sdk.current_stream(device).synchronize()
                        if ranking_model is not None:
                            rank_actual = ranking_model(*cpu_outputs)
                    samples, rank_samples = [], []
                    for index in range(args.repeats):
                        started = perf_counter()
                        cpu_outputs = invoke(cases[index % len(cases)])
                        sdk.current_stream(device).synchronize()
                        samples.append(perf_counter()-started)
                        if ranking_model is not None:
                            started = perf_counter()
                            rank_actual = ranking_model(*cpu_outputs)
                            rank_samples.append(perf_counter()-started)
                    if [(s.compile_calls,s.replay_hits) for s in replay_stats] != after_load:
                        raise ValueError('Replay/compiler activity changed after load')
                    report.update(status='passed',max_abs=checks,traces=traces,
                        cpu_fallback=0,unknown_graphs=0,npu_tasks=sum(t['coverage']['npu_tasks'] for t in traces.values()),
                        dispatch_model_cpu_ops=0,
                        timing=dict(median_s=median(samples),samples_s=samples,warmups=3,
                            scope=f'resident global NPU inputs through{total_units}units to completed packed CPU output; unprofiled; excludes load/H2D/preprocessing'))
                    if rank_samples:
                        report['declared_host_ranking'] = dict(cpu_model_computation=True,
                            max_abs=ranking_checks,
                            median_s=median(rank_samples),samples_s=rank_samples,
                            combined_median_s=median([a+b for a,b in zip(samples,rank_samples,strict=True)]),
                            scope='separate CPU ranking after completed NN output; not NPU ranking acceptance')
                    if preprocess is not None:
                        whole_samples,components = [], []
                        for index in range(3+args.repeats):
                            case = cases[index % len(cases)]
                            entered = perf_counter()
                            host_inputs = preprocess(case)
                            after_preprocess = perf_counter()
                            fresh_inputs = tuple(value.to(device) for value in host_inputs)
                            sdk.current_stream(device).synchronize()
                            after_transfer = perf_counter()
                            cpu_outputs = invoke(case,input_values=fresh_inputs)
                            sdk.current_stream(device).synchronize()
                            after_nn = perf_counter()
                            rank_actual = flat_tensors(ranking_model(*cpu_outputs),torch)
                            finished = perf_counter()
                            torch.testing.assert_close(rank_actual,ranking_references[case],atol=1e-3,rtol=1e-4)
                            if index >= 3:
                                whole_samples.append(finished-entered)
                                components.append(dict(preprocess_s=after_preprocess-entered,
                                    input_h2d_s=after_transfer-after_preprocess,nn_s=after_nn-after_transfer,
                                    host_ranking_s=finished-after_nn))
                            host_inputs = fresh_inputs = None
                        report['whole_image_path'] = dict(median_s=median(whole_samples),
                            samples_s=whole_samples,components_s=components,warmups=3,
                            preprocess_method=args.preprocess_method,
                            source_image_sha256=digest(args.source_image),cpu_ranking=True,
                            scope='fresh pinned JPEG decode/fit640/FP32 normalization, fresh input H2D, NN, declared CPU ranking to detection Tensor; excludes model loading/drawing/file writes')
                        if args.prefetch_images:
                            from concurrent.futures import ThreadPoolExecutor

                            def timed_preprocess(case):
                                entered = perf_counter()
                                values = preprocess(case)
                                return entered,values

                            intervals,latencies = [], []
                            total_frames = 3+args.repeats
                            with ThreadPoolExecutor(max_workers=1) as pool:
                                future = pool.submit(timed_preprocess,cases[0])
                                for index in range(total_frames):
                                    case = cases[index % len(cases)]
                                    prep_started,host_inputs = future.result()
                                    future = (pool.submit(timed_preprocess,cases[(index+1) % len(cases)])
                                              if index+1 < total_frames else None)
                                    fresh_inputs = tuple(value.to(device) for value in host_inputs)
                                    cpu_outputs = invoke(case,input_values=fresh_inputs)
                                    sdk.current_stream(device).synchronize()
                                    rank_actual = flat_tensors(ranking_model(*cpu_outputs),torch)
                                    completed = perf_counter()
                                    if index >= 3:
                                        intervals.append(completed-previous_completion)
                                        latencies.append(completed-prep_started)
                                    previous_completion = completed
                                    torch.testing.assert_close(rank_actual,ranking_references[case],atol=1e-3,rtol=1e-4)
                                    host_inputs = fresh_inputs = None
                            report['pipelined_image_path'] = dict(frames=args.repeats,
                                measured_seconds=sum(intervals),fps=args.repeats/sum(intervals),
                                completion_intervals_s=intervals,median_completion_interval_s=median(intervals),
                                median_image_latency_s=median(latencies),latency_samples_s=latencies,
                                cpu_prefetch_workers=1,queued_preprocessed_frames_max=1,
                                preprocess_method=args.preprocess_method,cpu_ranking=True,
                                scope='steady-state JPEG-to-detection throughput with one-frame CPU prefetch; same fresh inputs; includes between-frame validation overhead; latency reported separately')
                        if [(s.compile_calls,s.replay_hits) for s in replay_stats] != after_load:
                            raise ValueError('Compiler/replay activity changed during whole-image inference')
            finally:
                module = exported = states = value = actual = expected = part_output = profile_cpu = None
                rank_actual = cpu_outputs = ranking_model = host_inputs = fresh_inputs = None
                observed.clear()
                resident.clear()
                fixed.clear()
                modules.clear()
                inputs.clear()
                references.clear()
                if ranking_references is not None:
                    ranking_references.clear()
                if sys.exc_info()[2] is not None:
                    traceback.clear_frames(sys.exc_info()[2])
                gc.collect()
                if phase not in ('preflight','replay_load'):
                    sdk.current_stream(device).synchronize()

        with torch.no_grad(), npu_lock() as lease, delegate_npu_lock(lease):
            execute()
        write_json(args.output/'result.json',report)
        return 0
    except Exception as error:
        report.update(status=phase+'_failed',error_type=type(error).__name__,error=str(error)[-7000:])
        (args.output/'traceback.log').write_text(traceback.format_exc())
        write_json(args.output/'result.json',report)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
