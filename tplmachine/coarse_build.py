"""Compile one trusted NN stage into public Runnable capture/replay bundles.

CPU compiler preparation only. A bundle is not NPU/model acceptance evidence.
"""
import argparse
import gc
from hashlib import sha256
import importlib.metadata
import json
import shutil
from math import prod
from pathlib import Path
import sys
from time import perf_counter
import traceback


def digest(path):
    value = sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            value.update(block)
    return value.hexdigest()


def write_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name+'.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')
    temporary.replace(path)


def default_memory_limit():
    """cgroup memory.max minus 5 GiB (the container restarts when it is exceeded); 77 GB when no limit is readable."""
    try:
        value = Path('/sys/fs/cgroup/memory.max').read_text().strip()
        return int(value) - 5 * 1024**3 if value.isdigit() else 77_000_000_000
    except OSError:
        return 77_000_000_000


def tensor_spec(value):
    return dict(shape=list(value.shape), stride=list(value.stride()), dtype=str(value.dtype),
                storage_offset=value.storage_offset(), requires_grad=value.requires_grad)


def tensor_hash(value, torch):
    if value.device.type != 'cpu':
        raise ValueError('Host receipt hashing requires CPU tensors')
    return sha256(value.detach().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()


def captured_cpu_threads(contract):
    """Bitwise CPU replay needs the original reduction thread count."""
    value = contract.get('cpu_threads', 2)
    if type(value) is not int or not 1 <= value <= 16:
        raise ValueError('Captured CPU threads must be an integer from1 to16')
    return value


def retainable_compile_error(error, phase, enabled):
    # SDK planning/operator rejections may leave independent units compilable.
    # Integrity, preparation, replay and environment errors must remain fatal.
    return bool(enabled and phase.startswith('compile:') and type(error).__name__ == 'UnsupportedOpError')


def flat_tensors(value, torch):
    values = (value,) if isinstance(value, torch.Tensor) else value
    if not isinstance(values, (tuple, list)) or not values or not all(isinstance(t, torch.Tensor) for t in values):
        raise ValueError('Expected a Tensor or nonempty flat Tensor tuple/list')
    return tuple(values)


def capture_data(root, torch):
    from safetensors.torch import load_file
    root = Path(root)
    contract = json.loads((root/'contract.json').read_text())
    for name in ('stage.pt2', 'samples.safetensors'):
        if digest(root/name) != contract[name+'_sha256']:
            raise ValueError('Captured checksum differs: '+str(root/name))
    cases = contract['cases']
    if len(cases) != 2 or len(set(cases)) != 2 or not all(isinstance(case, str) for case in cases):
        raise ValueError('Expected two named captured cases')
    data = load_file(str(root/'samples.safetensors'), device='cpu')
    inputs = {case:tuple(data[f'{case}_x{i}'] for i in range(contract['arity']['inputs'])) for case in cases}
    outputs = {case:tuple(data[f'{case}_y{i}'] for i in range(contract['arity']['outputs'])) for case in cases}
    return contract, inputs, outputs


def sdk_identity(sdk, torch):
    root = Path(sdk.__file__).parent
    paths = {root/name for name in ('compiler/__init__.py', '_module/runnable.py', '_module/dfg.py',
                                   '_backend/torch_compile.py')}
    for name in ('export','_tensor','_utils'):
        paths.update((root/name).rglob('*.py'))
        if (root/(name+'.py')).is_file():
            paths.add(root/(name+'.py'))
    return dict(python=f'{sys.version_info.major}.{sys.version_info.minor}',
                torch_runtime=str(torch.__version__), torch_cuda=torch.version.cuda,
                packages={name:importlib.metadata.version(name) for name in ('torch', 'furiosa-torch', 'furiosa-tcc')},
                sdk_python={str(path.relative_to(root)):digest(path) for path in sorted(paths)})


def checked_path(root, relative):
    if not isinstance(relative, str) or Path(relative).is_absolute():
        raise ValueError('Bundle paths must be relative')
    path = root/relative
    if path.is_symlink() or not path.resolve().is_relative_to(root.resolve()):
        raise ValueError('Bundle path escapes its root')
    return path


def load_reusable_bundle(root, manifest):
    path = root/('stage.json' if (root/'stage.json').is_file() else 'stage.partial.json')
    previous = json.loads(path.read_text())
    if any(previous.get(key) != manifest[key] for key in ('schema','source_contract','sdk','compiler_policy')):
        raise ValueError('Reusable bundle source, SDK or compiler policy differs')
    for relative, expected in previous['files'].items():
        if digest(checked_path(root,relative)) != expected:
            raise ValueError('Reusable bundle payload changed: '+relative)
    return path, previous



def refresh_prepared_metadata(exported, input_metadata):
    """Recompute static FakeTensor offsets after export deserialization.

    This prototype changes metadata only. The saved input ABI anchors fake
    placeholder geometry; every existing tensor shape/stride/dtype/device/grad
    must survive. The exact recorded replay request remains the acceptance gate.
    No real tensor/model computation or fallback kernel is permitted.
    """
    import torch
    from torch._subclasses.fake_tensor import FakeTensor
    from torch.fx.passes.fake_tensor_prop import FakeTensorProp

    nodes = list(exported.graph_module.graph.nodes)
    before = {node: dict(node.meta) for node in nodes}
    modes = set()

    def tensors(value):
        if isinstance(value, torch.Tensor):
            yield value
        elif isinstance(value, (tuple, list)):
            for item in value:
                yield from tensors(item)
        elif isinstance(value, dict):
            for item in value.values():
                yield from tensors(item)

    for node in nodes:
        for value in tensors(node.meta.get('val')):
            if isinstance(value, FakeTensor):
                modes.add(value.fake_mode)
    if len(modes) != 1:
        raise ValueError('Metadata refresh needs exactly one existing FakeTensorMode')
    mode = next(iter(modes))
    placeholders = [node for node in nodes if node.op == 'placeholder']
    specs = list(exported.graph_signature.input_specs)
    if len(placeholders) != len(specs):
        raise ValueError('Placeholder/signature arity differs')

    def frozen_spec(value):
        if (not isinstance(value, torch.Tensor) or value.device.type != 'cpu'
                or value.layout != torch.strided or value.requires_grad):
            raise ValueError('Metadata refresh requires frozen CPU strided tensor bindings')
        result = tensor_spec(value)
        if (any(type(v) is not int or v <= 0 for v in result['shape'])
                or any(type(v) is not int or v < 0 for v in result['stride'])
                or type(result['storage_offset']) is not int or result['storage_offset'] < 0):
            raise ValueError('Metadata refresh requires positive static tensor geometry')
        return result

    def check_structure(old, new, path, changes, wrappers):
        if isinstance(old, torch.Tensor):
            if not isinstance(new, torch.Tensor):
                raise ValueError('Tensor metadata kind changed: ' + path)
            a, b = tensor_spec(old), tensor_spec(new)
            ao, bo = a.pop('storage_offset'), b.pop('storage_offset')
            # A size-1 axis never addresses memory; export and reload may disagree on its stride.
            inert = a['shape'] == b['shape'] and a['stride'] != b['stride'] and all(
                x == y or n == 1 for x, y, n in zip(a['stride'], b['stride'], a['shape'], strict=True))
            if inert:
                b['stride'] = a['stride']
            if (a != b or old.device != new.device or old.layout != new.layout
                    or old.is_conj() != new.is_conj() or old.is_neg() != new.is_neg()):
                raise ValueError('Metadata refresh changed non-offset tensor ABI: ' + path)
            if ao != bo:
                changes.append(dict(node=path, before=ao, after=bo))
            return old if inert else new
        elif isinstance(old, (tuple, list)):
            if not isinstance(new, (tuple, list)) or len(old) != len(new):
                raise ValueError('Metadata container changed: ' + path)
            if type(old) is not type(new):
                wrappers.append(dict(node=path, original=type(old).__name__,
                                     recomputed=type(new).__name__))
            checked = [check_structure(a, b, path + '[' + str(index) + ']', changes, wrappers)
                       for index, (a, b) in enumerate(zip(old, new, strict=True))]
            return type(old)(checked)
        elif isinstance(old, dict):
            if not isinstance(new, dict) or old.keys() != new.keys():
                raise ValueError('Metadata dictionary changed: ' + path)
            return {key: check_structure(old[key], new[key], path + '[' + repr(key) + ']', changes, wrappers)
                    for key in old}
        elif type(old) is not type(new) or old != new:
            raise ValueError('Non-tensor value metadata changed: ' + path)
        return new

    fake_arguments, expected_inputs = [], []
    user_index = 0
    old_fallback = mode.allow_fallback_kernels
    try:
        mode.allow_fallback_kernels = False
        with mode:
            for node, spec in zip(placeholders, specs, strict=True):
                old = node.meta.get('val')
                original = frozen_spec(old)
                if spec.kind.name == 'USER_INPUT':
                    if user_index >= len(input_metadata):
                        raise ValueError('Missing saved user input ABI')
                    expected = dict(input_metadata[user_index])
                    user_index += 1
                elif spec.kind.name in ('PARAMETER', 'BUFFER', 'CONSTANT_TENSOR'):
                    source = exported.state_dict if spec.target in exported.state_dict else exported.constants
                    expected = frozen_spec(source[spec.target])
                else:
                    raise ValueError('Unsupported non-Tensor input binding: ' + str(spec.kind))
                # The descriptor is authoritative only for a lost input offset.
                if {k: v for k, v in original.items() if k != 'storage_offset'} != {
                        k: v for k, v in expected.items() if k != 'storage_offset'}:
                    raise ValueError('Loaded placeholder differs from saved input ABI: ' + node.name)
                shape, stride, offset = expected['shape'], expected['stride'], expected['storage_offset']
                if (expected['requires_grad'] or any(type(v) is not int or v <= 0 for v in shape)
                        or any(type(v) is not int or v < 0 for v in stride)
                        or len(shape) != len(stride) or type(offset) is not int or offset < 0):
                    raise ValueError('Saved input ABI is not frozen static strided geometry')
                storage = offset + 1 + sum((size - 1) * step for size, step in zip(shape, stride, strict=True))
                base = torch.empty((storage,), dtype=old.dtype, device=old.device)
                argument = base.as_strided(shape, stride, offset)
                if tensor_spec(argument) != expected:
                    raise ValueError('Constructed FakeTensor differs from saved input ABI: ' + node.name)
                fake_arguments.append(argument)
                expected_inputs.append(expected)
            if user_index != len(input_metadata):
                raise ValueError('Unused saved user input ABI')
            # propagate_dont_convert_inputs preserves these explicit fake views.
            FakeTensorProp(exported.graph_module, mode=mode).propagate_dont_convert_inputs(*fake_arguments)
        changes, refreshed, wrappers = [], {}, []
        for node in nodes:
            if 'val' in before[node]:
                value = node.meta.get('val')
                refreshed[node] = check_structure(before[node]['val'], value, node.name, changes, wrappers)
        for node, expected in zip(placeholders, expected_inputs, strict=True):
            if tensor_spec(refreshed[node]) != expected:
                raise ValueError('Propagated placeholder differs from saved input ABI: ' + node.name)
        # Keep debug/provenance and all non-value metadata exactly as loaded.
        for node in nodes:
            node.meta.clear()
            node.meta.update(before[node])
            if node in refreshed:
                node.meta['val'] = refreshed[node]
        return dict(method='FakeTensorProp_static_input_ABI', offset_changes=changes,
                    container_representations_restored=wrappers,
                    tensor_input_count=len(fake_arguments), real_tensor_execution=False,
                    replay_key_relaxation=False)
    except BaseException:
        for node in nodes:
            node.meta.clear()
            node.meta.update(before[node])
        raise
    finally:
        mode.allow_fallback_kernels = old_fallback


def verify_fresh_reload(unit, input_metadata, config, sdk, torch, replay):
    """Reload the saved prepared module and require one exact replay hit on the captured Runnable.

    Cheap (no compile): it catches a request key that only matched in memory before
    the long compile's result is shipped, e.g. stride differences after export reload.
    """
    reloaded = torch.export.load(unit/'prepared.pt2')
    refresh_prepared_metadata(reloaded, input_metadata)
    try:
        with replay(unit/'capture', guard_native=True) as stats:
            sdk.CompileModule.from_exported(reloaded, compiler_config=config)
    except Exception as error:
        raise ValueError('Fresh-reload replay differs from the captured request: '+str(error)) from error
    if stats.replay_hits != 1 or stats.compile_calls:
        raise ValueError('Fresh-reload replay did not produce exactly one hit without compiling')
    return stats


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--captured', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--parts', type=int,
                        help='Explicit fixed diagnostic proposal; omitted starts adaptively at1')
    parser.add_argument('--compile-cache', type=Path,
                        help='Private SDK compiler cache directory for this job; omitted keeps the shared default cache')
    parser.add_argument('--split-budget', type=int,
                        help='Optional operator split budget; no preset partition-count limit')
    parser.add_argument('--memory-limit-bytes', type=int, default=default_memory_limit(),
                        help='Adaptive worker cgroup guard; no server reboot or clock deadline')
    parser.add_argument('--conv-chain', action='store_true')
    parser.add_argument('--official-sdk', action='store_true',
                        help='Submit original semantic units through official SDK preprocessing only')
    parser.add_argument('--bf16-parameter-casts', action='store_true',
                        help='Use the existing BF16 parameter policy; floating parameters must already be BF16')
    parser.add_argument('--cut-after', nargs='+', help='Original operation names delimiting complete semantic blocks')
    parser.add_argument('--regions', type=Path, help='Host-owned JSON operation lists preserving complete branched regions')
    parser.add_argument('--reuse', type=Path, help='Retained complete/partial bundle; unchanged regions require exact SDK replay hits')
    parser.add_argument('--rotary-layout', action='store_true',
                        help='Experimental exact FP32 RoPE transpose normalization; needs frozen CPU/NPU qualification')
    parser.add_argument('--spatial-sampling', action='store_true',
                        help='Embed existing FP32 sampling TCL in each complete graph; frozen NPU gates required')
    parser.add_argument('--keep-going', action='store_true',
                        help='Retain compiler rejections and compile other independent units; never qualify a partial bundle')
    parser.add_argument('--materialize-state', action='store_true',
                        help='Copy immutable state views into the contiguous transport ABI; keep CPU bits unchanged')
    args = parser.parse_args(argv)
    if args.parts is None:
        if args.regions or args.cut_after or args.reuse or args.conv_chain:
            parser.error('Explicit regions/reuse/conv-chain are fixed diagnostics; specify --parts')
        from tplmachine.coarse_adaptive import run_adaptive
        options = [flag for enabled,flag in ((args.official_sdk,'--official-sdk'),
                   (args.bf16_parameter_casts,'--bf16-parameter-casts'),
                   (args.materialize_state,'--materialize-state'),
                   (args.spatial_sampling,'--spatial-sampling'),
                   (args.rotary_layout,'--rotary-layout')) if enabled]
        return run_adaptive(args.captured,args.output,[sys.executable,'-m','tplmachine.coarse_build',*options],
                            split_budget=args.split_budget,memory_limit=args.memory_limit_bytes)
    if args.parts < 1 or (args.parts > 4 and not (args.regions or args.cut_after)):
        parser.error('Use positive parts; more than4 requires explicit semantic regions or cuts')
    if args.official_sdk and args.conv_chain:
        parser.error('--official-sdk cannot be combined with --conv-chain rewriting')
    if args.official_sdk and (args.rotary_layout or args.spatial_sampling):
        parser.error('Experimental layout/sampling uses the public preparation route')
    if args.conv_chain and args.parts != 1:
        parser.error('--conv-chain requires --parts 1')
    if args.cut_after and args.parts == 1:
        parser.error('--cut-after requires multiple parts')
    if args.regions and (args.parts == 1 or args.cut_after):
        parser.error('--regions requires multiple parts and cannot be combined with --cut-after')
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(status='preflight', scope='compiled NN stage bundle; NPU execution not tested',
                  npu_execution='not_run', units={}, partition_policy='explicit_fixed_diagnostic')
    from tplmachine.fragmentation_review import review_fragmentation
    report['fragmentation_review']=review_fragmentation(requested_units=args.parts, runtime_calls=None)
    if report['fragmentation_review']['status']=='review_required':
        print(json.dumps({'fragmentation_review':report['fragmentation_review']}),file=sys.stderr,flush=True)
    write_json(args.output/'result.json', report)
    phase = 'preflight'
    try:
        import operator
        import torch
        import furiosa.torch as sdk
        from safetensors.torch import save_file
        from tplmachine.coarse_partition import partition_exported
        from tplmachine.coarse_convolution import lower_conv_chain
        from tplmachine.spatial_convolution import lower_coarse_spatial_convolutions
        from tplmachine.pooling_rules import lower_coarse_fp32_pools
        from tplmachine.coarse_scalars import lower_coarse_scalar_pointwise
        from tplmachine.export import normalize_metadata_assertions
        from tplmachine.public_decompositions import inference_decompositions, lower_boolean_casts
        from tplmachine.fxb_export.capture import capture

        torch.set_num_threads(2)
        sdk.config.set_cpu_fallback(False)
        if args.compile_cache:
            # A cached failure re-read can panic the shared cache; a per-job cache keeps jobs from poisoning each other.
            args.compile_cache.mkdir(parents=True, exist_ok=True)
            cache_scope = sdk.config.cache_context(root_dir=str(args.compile_cache.resolve()))
            cache_scope.__enter__()  # shortcut: scoped for the rest of this worker process, which exits after the build
        sdk.set_fusion(8)
        sdk.set_mesh_kind(sdk.MeshKind.Single())
        contract, samples, references = capture_data(args.captured, torch)
        torch.set_num_threads(captured_cpu_threads(contract))
        cases = contract['cases']
        original = torch.export.load(args.captured/'stage.pt2')
        if args.bf16_parameter_casts:
            parameters = [original.state_dict[s.target] for s in original.graph_signature.input_specs
                          if s.kind.name == 'PARAMETER' and original.state_dict[s.target].is_floating_point()]
            if not parameters or any(p.dtype != torch.bfloat16 for p in parameters):
                raise ValueError('Parameter casting requires existing BF16 floating parameters; no FP32 parameter conversion')
        with torch.no_grad():
            for case in cases:
                actual = flat_tensors(original.module()(*samples[case]), torch)
                torch.testing.assert_close(actual, references[case], atol=0, rtol=0, equal_nan=True)
                if any(tensor_hash(a,torch) != tensor_hash(b,torch) for a,b in zip(actual,references[case],strict=True)):
                    raise ValueError('Original CPU capture differs bitwise')
            materialized_state = []
            if args.materialize_state:
                from tplmachine.coarse_state import materialize_frozen_state
                materialized_state = materialize_frozen_state(original)
                for case in cases:
                    actual = flat_tensors(original.module()(*samples[case]), torch)
                    if any(tensor_hash(a,torch) != tensor_hash(b,torch) for a,b in zip(actual,references[case],strict=True)):
                        raise ValueError('State materialization changed original CPU bits')
            if args.parts > 1:
                root, exports, cpu_args = partition_exported(original, samples[cases[0]], parts=args.parts,
                                                          cut_after=args.cut_after,
                                                          regions=json.loads(args.regions.read_text()) if args.regions else None)
                for case in cases:
                    actual = flat_tensors(root(*samples[case]), torch)
                    if any(tensor_hash(a,torch) != tensor_hash(b,torch) for a,b in zip(actual,references[case],strict=True)):
                        raise ValueError('CPU dispatch differs bitwise')
                instructions, fixed, state_specs = [], {}, {}
                placeholders = 0

                def encode(value):
                    if isinstance(value, torch.fx.Node):
                        return {'ref':value.name}
                    if isinstance(value, (tuple, list)):
                        return {'tuple' if isinstance(value,tuple) else 'list':[encode(item) for item in value]}
                    raise ValueError('Unexpected dispatch argument: '+str(type(value)))

                for node in root.graph.nodes:
                    row = dict(name=node.name, op=node.op)
                    if node.op == 'placeholder':
                        row['index'] = placeholders
                        placeholders += 1
                    elif node.op == 'get_attr':
                        value = root
                        for atom in str(node.target).split('.'):
                            value = getattr(value, atom)
                        if (not isinstance(value,torch.Tensor) or value.requires_grad or value.device.type != 'cpu'
                                or value.layout != torch.strided or not value.is_contiguous() or value.storage_offset() != 0):
                            raise ValueError('Dispatch state requires frozen contiguous offset-zero CPU Tensor: '+str(node.target))
                        canonical = tuple(prod(value.shape[i+1:]) for i in range(value.ndim))
                        if tuple(value.stride()) != canonical:
                            raise ValueError('Noncanonical state strides need an explicit inert-stride contract')
                        key = str(node.target)
                        if key not in fixed:
                            fixed[key] = value.detach().clone(memory_format=torch.contiguous_format)
                            state_specs[key] = tensor_spec(value)
                        row['key'] = key
                    elif node.op == 'call_module':
                        if node.target not in exports or node.kwargs:
                            raise ValueError('Dispatch contains a non-partition module')
                        row.update(target=str(node.target), args=encode(node.args))
                    elif node.op == 'call_function' and node.target is operator.getitem:
                        if len(node.args) != 2 or type(node.args[1]) is not int or node.kwargs:
                            raise ValueError('Dispatch getitem must be one integer tuple/list extraction')
                        row.update(op='getitem', container=encode(node.args[0]), index=node.args[1])
                    elif node.op == 'output':
                        row['value'] = encode(node.args[0])
                    else:
                        raise ValueError('Uncompiled dispatch operation: '+str(node.target))
                    instructions.append(row)
            else:
                root, fixed, state_specs = None, {}, {}
                exports, cpu_args = {'unit0':original}, {'unit0':samples[cases[0]]}
                instructions = [dict(op='placeholder',name=f'input_{i}',index=i) for i in range(contract['arity']['inputs'])]
                instructions += [dict(op='call_module',name='call_unit0',target='unit0',
                                     args={'tuple':[{'ref':f'input_{i}'} for i in range(contract['arity']['inputs'])]}),
                                 dict(op='output',name='output',value={'ref':'call_unit0'})]
            dispatch = dict(schema='coarse-dispatch.v1', input_count=contract['arity']['inputs'], instructions=instructions)
            write_json(args.output/'dispatch.json', dispatch)
            save_file(fixed, str(args.output/'fixed.safetensors'))
            ports = {}
            named = contract.get('ports')
            for direction, captured in (('inputs',samples), ('outputs',references)):
                count = contract['arity'][direction]
                if named is not None and (len(named[direction]) != count or not all(isinstance(n,str) for n in named[direction])):
                    raise ValueError('Named port contract differs from captured arity')
                ports[direction] = [dict(name=None if named is None else named[direction][i],
                    spec=tensor_spec(captured[cases[0]][i]),
                    case_sha256={case:tensor_hash(captured[case][i],torch) for case in cases}) for i in range(count)]
            manifest = dict(schema='coarse-stage-bundle.v1', source_contract=contract, ports=ports,
                dispatch='dispatch.json', fixed='fixed.safetensors', fixed_metadata=state_specs,
                fixed_metadata_sha256=sha256(json.dumps(state_specs,sort_keys=True).encode()).hexdigest(),
                sdk=sdk_identity(sdk,torch), units={}, files={}, npu_execution='not_run',
                compiler_policy=dict(implicit_type_casting=args.bf16_parameter_casts, implicit_type_casting_all_activation=False,
                                     fusion=8,mesh='Single',cpu_fallback=False))
            manifest['preparation_options'] = dict(rotary_layout=args.rotary_layout, spatial_sampling=args.spatial_sampling)
            manifest['materialized_state'] = materialized_state
            manifest['compiler_policy']['preparation'] = 'official_sdk_only' if args.official_sdk else 'public_decompositions_and_coarse_rules'
            manifest['source_regions'] = ({name: part['original_nodes']
                for name,part in root.meta['coarse_partition']['partitions'].items()} if root is not None
                else {'unit0':[n.name for n in original.module().graph.nodes if n.op in ('call_function','call_method')]})
            report['fragmentation_review'] = review_fragmentation(
                compiler_units=len(manifest['source_regions']), runtime_calls=None)
            write_json(args.output/'result.json',report)
            previous = None
            if args.reuse:
                previous_path, previous = load_reusable_bundle(args.reuse, manifest)
            files = ['dispatch.json','fixed.safetensors']
            # A guard may stop the very first unit; retain its exact source map too.
            manifest['files'] = {relative:digest(args.output/relative) for relative in files}
            write_json(args.output/'stage.partial.json',manifest)
            decompositions = inference_decompositions()
            config = sdk.config.CompilerConfig(implicit_type_casting=args.bf16_parameter_casts, implicit_type_casting_all_activation=False)
            failed_units = {}
            for name, exported in exports.items():
                try:
                    phase = 'prepare:'+name
                    unit = args.output/'units'/name
                    unit.mkdir(parents=True,exist_ok=False)
                    inputs = cpu_args[name]
                    if args.official_sdk:
                        graph = exported
                    else:
                        graph = exported.run_decompositions(decompositions)
                    if args.official_sdk:
                        rewrites = dict(convolutions=[],pools=[],scalars=[])
                    elif args.conv_chain:
                        graph, rewrites, source = lower_conv_chain(graph,inputs,decompositions)
                        (unit/'chain.tcl').write_text(source)
                        files.append(str((unit/'chain.tcl').relative_to(args.output)))
                    else:
                        graph, convs = lower_coarse_spatial_convolutions(graph,inputs,decompositions)
                        graph, pools = lower_coarse_fp32_pools(graph,inputs,decompositions)
                        graph, scalars = lower_coarse_scalar_pointwise(graph,inputs,decompositions)
                        rewrites = dict(convolutions=convs,pools=pools,scalars=scalars)
                    if not args.official_sdk:
                        rewrites['boolean_casts'] = lower_boolean_casts(graph)
                        if args.spatial_sampling:
                            from tplmachine.coarse_sampling import lower_coarse_spatial_sampling
                            graph, sampling = lower_coarse_spatial_sampling(graph, inputs, decompositions)
                            if sampling:
                                rewrites['spatial_sampling'] = sampling
                        if args.rotary_layout:
                            from tplmachine.coarse_rotary import lower_coarse_rotary_layout
                            rotations = lower_coarse_rotary_layout(graph)
                            if rotations:
                                rewrites['rotary_layout'] = rotations
                    from tplmachine.coarse_layout import materialize_reshape_inputs
                    reshape_copies = materialize_reshape_inputs(graph)
                    if reshape_copies:
                        rewrites['reshape_inputs'] = reshape_copies
                    normalize_metadata_assertions(graph)
                    torch.export.save(graph,unit/'prepared.pt2')
                    (unit/'prepared.py').write_text(graph.graph_module.code)
                    files.extend(str((unit/file).relative_to(args.output)) for file in ('prepared.pt2','prepared.py'))
                    input_metadata = [tensor_spec(value) for value in inputs]
                    matches = [(old_name,old) for old_name,old in (previous or {}).get('units',{}).items()
                               if previous['source_regions'][old_name] == manifest['source_regions'][name]
                               and old['input_metadata'] == input_metadata and old['rewrites'] == rewrites]
                    if len(matches)>1:
                        raise ValueError('Ambiguous reusable source region')
                    phase = ('reuse:' if matches else 'compile:')+name
                    report.update(status=phase)
                    report['units'][name] = dict(status='replaying' if matches else 'compiling',rewrites=rewrites)
                    write_json(args.output/'result.json',report)
                    started = perf_counter()
                    reused = None
                    if matches:
                        from fxbex.replay import replay
                        old_name,old = matches[0]
                        old_capture = checked_path(args.reuse,old['capture'])
                        with replay(old_capture,guard_native=True) as replay_stats:
                            compiled = sdk.CompileModule.from_exported(graph,compiler_config=config)
                        if replay_stats.replay_hits != 1 or replay_stats.compile_calls:
                            raise ValueError('Unchanged region did not produce one exact replay hit')
                        old_plan = json.loads((old_capture/'execution_plan.json').read_text())
                        for relative in ['execution_plan.json']+[step['path'] for step in old_plan['steps']]:
                            source_path = checked_path(old_capture,relative)
                            if str(source_path.relative_to(args.reuse.resolve())) not in previous['files']:
                                raise ValueError('Reusable capture payload is not bound by the manifest')
                            destination = checked_path(unit/'capture',relative)
                            destination.parent.mkdir(parents=True,exist_ok=True)
                            shutil.copyfile(source_path,destination)
                        fresh_calls = 0
                        reused = dict(source_bundle=str(args.reuse),manifest_sha256=digest(previous_path),
                                      unit=old_name,replay_hits=replay_stats.replay_hits)
                    else:
                        with capture(unit/'capture') as stats:
                            compiled = sdk.CompileModule.from_exported(graph,compiler_config=config)
                        fresh_calls = stats.compile_calls
                        if fresh_calls != 1:
                            raise ValueError('One dispatch unit must produce one captured compiler request')
                        phase = 'roundtrip:'+name
                        from fxbex.replay import replay
                        verify_fresh_reload(unit, input_metadata, config, sdk, torch, replay)
                    plan = json.loads((unit/'capture/execution_plan.json').read_text())
                    if len(plan['steps']) != 1:
                        raise ValueError('One dispatch unit must retain one Runnable')
                    files.append(str((unit/'capture/execution_plan.json').relative_to(args.output)))
                    for item in plan['steps']:
                        payload = checked_path(unit/'capture',item['path'])
                        if digest(payload) != item['sha256']:
                            raise ValueError('Captured Runnable checksum differs')
                        files.append(str(payload.relative_to(args.output)))
                    descriptor = dict(prepared=str((unit/'prepared.pt2').relative_to(args.output)),
                        capture=str((unit/'capture').relative_to(args.output)),
                        input_metadata=input_metadata,rewrites=rewrites,
                        compile_seconds=perf_counter()-started,compiler_requests=1,fresh_compiler_calls=fresh_calls,reused=reused)
                    manifest['units'][name] = descriptor
                    report['units'][name] = dict(status='compiled_not_executed',**descriptor)
                    compiled = graph = exported = inputs = None
                    gc.collect()
                    # A later failed region must not discard successful independent requests.
                    manifest['files'] = {name:digest(args.output/name) for name in files}
                    write_json(args.output/'stage.partial.json',manifest)
                    write_json(args.output/'result.json',report)
                except Exception as error:
                    if not retainable_compile_error(error, phase, args.keep_going):
                        raise
                    failed_units[name] = dict(phase=phase, error_type=type(error).__name__, error=str(error)[-3000:])
                    report['units'][name] = dict(status='compiler_rejected', **failed_units[name])
                    report['failed_units'] = failed_units
                    (unit/'failure.log').write_text(traceback.format_exc())
                    manifest['files'] = {relative:digest(args.output/relative) for relative in files}
                    write_json(args.output/'stage.partial.json',manifest)
                    write_json(args.output/'result.json',report)
            if failed_units:
                report.update(status='partial_compilation_failed', units_count=len(manifest['units']),
                              error='Compiler rejected units: '+', '.join(failed_units), npu_execution='not_run')
                write_json(args.output/'result.json',report)
                return 1
            manifest['files'] = {name:digest(args.output/name) for name in files}
            write_json(args.output/'stage.json',manifest)
            report.update(status='compiled_not_executed',manifest_sha256=digest(args.output/'stage.json'),
                          units_count=len(manifest['units']))
            write_json(args.output/'result.json',report)
        return 0
    except Exception as error:
        report.update(status=phase+'_failed',error_type=type(error).__name__,error=str(error)[-7000:])
        if hasattr(error,'partition_metadata'):
            report['partition_metadata'] = error.partition_metadata
        (args.output/'traceback.log').write_text(traceback.format_exc())
        write_json(args.output/'result.json',report)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
