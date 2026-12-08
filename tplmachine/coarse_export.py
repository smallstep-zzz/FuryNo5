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
        sunk = sink_mask_row_slices(exported) if split_plan is not None else 0
        folded = None
        if fold_constants:
            from .constant_fold import fold_weight_constants
            exported, folded = fold_weight_constants(exported, first)
        tagged = tag_split_chunks(exported) if split_plan is not None else 0
        torch.export.save(exported, output/'stage.pt2')
        module = exported.module()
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


def build_whole(model, cases, output, *, split_budget=None, memory_limit=None, ports=None,
                official_sdk=True, bf16_parameter_casts=None, materialize_state=False,
                threads=2, runner=None, process_memory_limit=0, fold_constants=False,
                thread_schedule=(), unit_per_process=False, split_plan=None):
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

    Returns the process-style status of ``run_adaptive`` (0 = compiled bundle);
    read ``output/build/result.json`` and ``history.json`` for the leaf tree.
    """
    from .coarse_adaptive import run_adaptive
    if bf16_parameter_casts is None:
        # SDK BF16 softmax/division needs implicit casting; the builder requires every floating parameter to be BF16.
        import torch
        floating = [p.dtype for p in model.parameters() if p.is_floating_point()]
        bf16_parameter_casts = bool(floating) and all(d == torch.bfloat16 for d in floating)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    capture_stage(model, cases, output/'captured', threads=threads, ports=ports, fold_constants=fold_constants,
                  split_plan=split_plan)
    flags = [flag for on, flag in ((official_sdk, '--official-sdk'),
                                   (bf16_parameter_casts, '--bf16-parameter-casts'),
                                   (materialize_state, '--materialize-state')) if on]
    from .coarse_build import default_memory_limit
    options = {'memory_limit': default_memory_limit() if memory_limit is None else memory_limit}
    return run_adaptive(output/'captured', output/'build',
                        [sys.executable, '-m', 'tplmachine.coarse_build', *flags],
                        split_budget=split_budget, runner=runner,
                        process_memory_limit=process_memory_limit, thread_schedule=thread_schedule,
                        unit_per_process=unit_per_process, **options)
