"""One-call porting entry: capture a model, compile it whole, bisect only failed leaves.

``build_whole`` is the default porting route. It never falls back to one kernel
per operation; when no complete semantic boundary exists it stops with
``semantic_boundary_repair_required``. The result is a compiled, NPU-unrun bundle.
"""
from hashlib import sha256
import json
import sys
from pathlib import Path


def _digest(path):
    value = sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            value.update(block)
    return value.hexdigest()


def capture_stage(model, cases, output, *, threads=2, ports=None, fold_constants=False, split_plan=None):
    """Write the captured-stage directory the coarse builder consumes.

    ``cases`` maps exactly two names to input tuples. Reference outputs come from
    the exported module itself so the builder's bitwise CPU replay holds.
    Capture is inference only, so parameters are frozen (``requires_grad`` off).
    ``fold_constants`` folds weight-only computing regions (``constant_fold``) and
    records what was folded in the contract.
    ``split_plan`` (a FuryFast ``furyfast.split-plan.v1`` dict or path) rewrites the attention calls it
    names into query chunks while exporting (``split_plan``); the contract records which rules matched.
    """
    import torch
    from contextlib import nullcontext
    from .constant_preflight import check_constants
    from .coarse_adaptive import partition_nodes
    from .split_plan import applied_split_plan, sink_mask_row_slices, tag_split_chunks
    from safetensors.torch import save_file
    if len(cases) != 2 or not all(isinstance(name, str) for name in cases):
        raise ValueError('Exactly two named input cases are required')
    if type(threads) is not int or not 1 <= threads <= 16:
        raise ValueError('threads must be an integer from 1 to 16')
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    names = list(cases)
    previous = torch.get_num_threads()
    torch.set_num_threads(threads)
    try:
        first = tuple(cases[names[0]])
        model.eval().requires_grad_(False)
        split_hits = {}
        with applied_split_plan(split_plan, split_hits) if split_plan is not None else nullcontext():
            exported = torch.export.export(model, first, strict=False)
        check_constants(exported)   # fail before serialization with the constant's name and remedy
        sunk = sink_mask_row_slices(exported) if split_plan is not None else 0
        folded = None
        if fold_constants:
            from .constant_fold import fold_weight_constants
            exported, folded = fold_weight_constants(exported, first)
        tagged = tag_split_chunks(exported) if split_plan is not None else 0
        torch.export.save(exported, output/'stage.pt2')
        module = exported.module()
        # Everything the partitioner reads; writing it here means the parent never reloads stage.pt2 (weights).
        nodes, _ = partition_nodes(exported)
        (output/'nodes.json').write_text(json.dumps(nodes))
        tensors, arity = {}, {}
        with torch.no_grad():
            for name in names:
                inputs = tuple(cases[name])
                result = module(*inputs)
                outputs = (result,) if isinstance(result, torch.Tensor) else tuple(result)
                if not outputs or not all(isinstance(t, torch.Tensor) for t in outputs):
                    raise ValueError('Model output must be a Tensor or a flat Tensor tuple')
                arity = dict(inputs=len(inputs), outputs=len(outputs))
                for i, t in enumerate(inputs):
                    tensors[f'{name}_x{i}'] = t.detach().contiguous().clone()
                for i, t in enumerate(outputs):
                    tensors[f'{name}_y{i}'] = t.detach().contiguous().clone()
    finally:
        torch.set_num_threads(previous)
    save_file(tensors, str(output/'samples.safetensors'))
    contract = {'cases': names, 'arity': arity, 'cpu_threads': threads,
                'stage.pt2_sha256': _digest(output/'stage.pt2'),
                'samples.safetensors_sha256': _digest(output/'samples.safetensors')}
    if ports is not None:
        contract['ports'] = ports
    if folded is not None:
        contract['folded_constants'] = folded
    if split_plan is not None:
        contract['split_plan'] = dict(hits=split_hits, mask_slices_moved=sunk, chunks_tagged=tagged)
    (output/'contract.json').write_text(json.dumps(contract, indent=2)+'\n')
    return contract


def _environment():
    """What the build ran on: versions, CPUs, the container memory ceiling, compiler threads."""
    import os, platform
    from importlib import metadata
    packages = {}
    for dist in metadata.distributions():
        name = (dist.metadata.get('Name') or '').lower()
        if name.startswith('furiosa') or name in ('torch', 'transformers', 'safetensors'):
            packages[name] = dist.version
    try:
        ceiling = Path('/sys/fs/cgroup/memory.max').read_text().strip()
    except OSError:
        ceiling = None
    return dict(python=platform.python_version(), platform=platform.platform(), cpu_count=os.cpu_count(),
                container_memory_max=ceiling, packages=dict(sorted(packages.items())),
                env={k: os.environ[k] for k in ('RAYON_NUM_THREADS', 'OMP_NUM_THREADS', 'FURIOSA_DEVICES') if k in os.environ})


def write_porting_settings(output, *, build, cases, split_plan=None, furyfast=None):
    """``porting_settings.json``: everything needed to rerun this port the same way (FuryLab keeps it).

    ``build`` holds the builder options (memory limits, threads, partitioning), ``split_plan`` the
    plan that was applied (copied whole, with its digest), ``furyfast`` the FuryFast settings
    snapshot the person chose (quantization and split screens), as given."""
    import time
    plan = json.loads(Path(split_plan).read_text()) if isinstance(split_plan, (str, Path)) else split_plan
    record = dict(schema='furyno5.porting-settings.v1', created_at=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                  build=build, cases={name: [dict(shape=list(t.shape), dtype=str(t.dtype).removeprefix('torch.'))
                                             for t in inputs] for name, inputs in cases.items()},
                  split_plan=plan, split_plan_sha256=None if plan is None else
                  sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest(),
                  furyfast=furyfast, environment=_environment())
    (Path(output)/'porting_settings.json').write_text(json.dumps(record, ensure_ascii=False, indent=1)+'\n')
    return record


def restore_weights(model, captured):
    """Give a model moved to meta its weights and buffers back from the graph captured from it."""
    import torch
    exported = torch.export.load(Path(captured)/'stage.pt2')
    model.load_state_dict(exported.state_dict, assign=True, strict=False)
    for name, value in exported.constants.items():   # non-persistent buffers are not in the state dict
        path, _, leaf = name.rpartition('.')
        if leaf in model.get_submodule(path)._buffers:
            model.get_submodule(path)._buffers[leaf] = value
    left = [name for name, t in [*model.named_parameters(), *model.named_buffers()] if t.is_meta]
    if left:
        raise ValueError('Cannot capture again, these weights were not in the captured graph: '+', '.join(left[:5]))


def build_whole(model, cases, output, *, split_budget=None, memory_limit=None, ports=None,
                official_sdk=True, bf16_parameter_casts=None, materialize_state=False,
                threads=2, runner=None, process_memory_limit=0, fold_constants=False,
                thread_schedule=(), unit_per_process=False, split_plan=None, furyfast=None, compile_mode=None, part_layers=None,
                keep_going=True):
    """Capture ``model`` under ``output/captured`` and run the adaptive whole→bisect build.

    ``bf16_parameter_casts=None`` enables the existing BF16 casting policy when every
    floating parameter is BF16.

    ``memory_limit`` guards the whole container (other users' work counts toward it);
    ``process_memory_limit`` caps one build attempt's own process tree, furiosa-tcc
    included (0 = off): an attempt over it is a memory-guarded leaf and is split, as on a
    shared host where only part of the machine is this build's.
    ``fold_constants`` folds weight-only regions before capture (see ``capture_stage``).
    ``thread_schedule`` retries a memory-guarded attempt with fewer compiler threads before
    splitting (see ``run_adaptive``). ``unit_per_process`` compiles each unit in a new process.
    ``split_plan`` applies a FuryFast split plan at capture (see ``capture_stage``).
    ``keep_going`` (default on): a region the compiler rejects does not stop the attempt; independent regions still
    compile and are reused, and only the rejected ones are split or reported (``partial_repair_required``).
    ``furyfast`` (a FuryFast settings snapshot, e.g. its ``GET /api/snapshot``) is stored with the
    builder options and environment in ``output/porting_settings.json`` for reproducing the port.

    ``compile_mode``: ``whole`` (default) compiles one EDF and splits only what fails; ``split_lossless`` and
    ``split_saving`` start from predicted units (need ``process_memory_limit``; see ``coarse_adaptive.COMPILE_MODES``).
    None takes the ``compile_mode`` the person chose in FuryFast, carried by the split plan.

    A layer (its pieces, an attention with its projections) stays in one EDF. When such a unit exceeds the
    compiler memory limit, its linears are first split into column pieces (capture and build again, the first
    try kept as ``*-before-layer-split``). Still over: the build stops with ``user_choice_required`` and a
    question to put to the person; only with ``part_layers`` (None: the split plan's ``part_layers``) do the
    layer's parts go to different EDFs.

    Returns the process-style status of ``run_adaptive`` (0 = compiled bundle);
    read ``output/build/result.json`` and ``history.json`` for the leaf tree.
    """
    from .coarse_adaptive import layer_column_rules, run_adaptive, write_json
    from .split_plan import SCHEMA
    if bf16_parameter_casts is None:
        # SDK BF16 softmax/division needs implicit casting; the builder requires every floating parameter to be BF16.
        import torch
        floating = [p.dtype for p in model.parameters() if p.is_floating_point()]
        bf16_parameter_casts = bool(floating) and all(d == torch.bfloat16 for d in floating)
    plan = json.loads(Path(split_plan).read_text()) if isinstance(split_plan, (str, Path)) else split_plan
    if compile_mode is None:
        compile_mode = (plan or {}).get('compile_mode', 'whole')
    if part_layers is None:
        part_layers = bool((plan or {}).get('part_layers'))
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    capture_stage(model, cases, output/'captured', threads=threads, ports=ports, fold_constants=fold_constants,
                  split_plan=split_plan)
    # Capture is written to disk; the compile runs in worker processes that read it back. Drop this
    # process's copy of the weights (and the export's mmap pages) so the parent does not hold them too.
    import gc
    model.to('meta')
    gc.collect()
    flags = [flag for on, flag in ((official_sdk, '--official-sdk'),
                                   (bf16_parameter_casts, '--bf16-parameter-casts'),
                                   (materialize_state, '--materialize-state'),
                                   (keep_going, '--keep-going')) if on]
    from .coarse_build import default_memory_limit
    options = {'memory_limit': default_memory_limit() if memory_limit is None else memory_limit}
    write_porting_settings(output, cases=cases, split_plan=split_plan, furyfast=furyfast, build=dict(
        memory_limit=options['memory_limit'], process_memory_limit=process_memory_limit,
        thread_schedule=list(thread_schedule), unit_per_process=unit_per_process, split_budget=split_budget,
        compile_mode=compile_mode, fold_constants=fold_constants, threads=threads, official_sdk=official_sdk,
        bf16_parameter_casts=bf16_parameter_casts, materialize_state=materialize_state, ports=ports))
    def build(part):
        nodes = json.loads((output/'captured'/'nodes.json').read_text())
        return run_adaptive(output/'captured', output/'build',
                            [sys.executable, '-m', 'furyno5.coarse_build', *flags],
                            nodes=nodes, split_budget=split_budget, runner=runner,
                            process_memory_limit=process_memory_limit, thread_schedule=thread_schedule,
                            unit_per_process=unit_per_process, compile_mode=compile_mode, part_layers=part, **options)

    def question():
        result = output/'build'/'result.json'
        report = json.loads(result.read_text()) if result.is_file() else {}
        return report if report.get('status') == 'user_choice_required' else None

    code = build(False)   # splitting the layers comes before parting them
    asked = question()
    if not asked:
        return code
    rules = layer_column_rules(output/'captured', asked['failed_nodes'])
    if rules or part_layers:
        (output/'build').rename(output/'build-before-layer-split')
        if rules:
            (output/'captured').rename(output/'captured-before-layer-split')
            restore_weights(model, output/'captured-before-layer-split')
            plan = dict(plan or dict(schema=SCHEMA, budget_bytes=1, rules=[]))
            plan['rules'] = [*plan['rules'], *rules]
            write_json(output/'split_plan_used.json', plan)
            capture_stage(model, cases, output/'captured', threads=threads, ports=ports, fold_constants=fold_constants,
                          split_plan=plan)
            model.to('meta')
            gc.collect()
        code = build(part_layers)
        asked = question()
    if asked:
        print(asked['question'], flush=True)
    return code
