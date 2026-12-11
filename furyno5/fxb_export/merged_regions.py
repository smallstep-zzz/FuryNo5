"""Compile trusted TCL regions with the SDK and bind them to a retained EDF plan."""


def compile_runnable(region):
    import torch
    import furiosa.torch as sdk
    from ..edf_export import EDFExportError
    from ..export import normalize_metadata_assertions
    from ..tcl_region import emit_region

    source = emit_region(region)
    if source.schedule != 'gated_linear':
        raise ValueError('Merged TCL compilation requires the gated linear schedule')
    specs = [[region['tensors'][name] for name in keys]
             for keys in (source.input_ids, source.output_ids)]
    inputs = tuple(torch.empty(spec['shape'], dtype=torch.bfloat16) for spec in specs[0])
    sdk.set_fusion(8)
    sdk.set_mesh_kind(sdk.MeshKind.Single())
    sdk.config.set_cpu_fallback(False)
    config = sdk.config.CompilerConfig(implicit_type_casting=False,
                                      tactic_hint=sdk.config.TacticHintConfig.ForVisionModel)
    try:
        module = sdk.TclModule(source.dsl).eval()
        with torch.no_grad():
            graph = torch.export.export(module, inputs, strict=False).run_decompositions({})
        normalize_metadata_assertions(graph)
        program = sdk.compiler.compile(graph, config, task_name=f'fury_region_{source.semantic_digest[:16]}')
    except (sdk.error.UnsupportedOpError, ValueError) as error:
        raise EDFExportError('REGION_COMPILE_REJECTED', str(error)[-1600:]) from error

    raw = bytes(program.serialize())
    restored = sdk.ir.Runnable.deserialize(raw)
    if restored.expected_num_fusion != 8:
        raise EDFExportError('ABI_METADATA_MISMATCH', 'Merged region must use fusion 8')
    for actual, expected in zip((restored.input_dram_shapes, restored.output_dram_shapes), specs, strict=True):
        metadata = [(list(a.host_sizes), list(a.host_strides), a.dtype) for a in actual]
        if metadata != [(s['shape'], s['stride'], torch.bfloat16) for s in expected]:
            raise EDFExportError('ABI_METADATA_MISMATCH', 'Merged region logical input/output ABI changed')
    return raw


def embedded_members(plan, groups):
    from fxbex.graph_fxb import _bytes, _sha
    from fxbex.merged import MERGED_MANIFEST, MERGED_PREFIX, SCHEMA, folded_positions
    from hashlib import sha256

    entry = plan['entries']['forward']
    steps = entry['steps']
    folded = folded_positions(plan, entry)
    positions = {s['outputs'][0]: i for i, s in enumerate(steps) if len(s['outputs']) == 1}
    last_read = {n: i for i, step in enumerate(steps) for n in step['inputs']}
    final = set(entry['outputs'])
    members = {}
    hashes = {}
    bindings = []
    for outputs, inputs, key, raw in groups:
        span = [positions[name] for name in outputs]
        if span != list(range(span[0], span[-1] + 1)) or folded.intersection(span):
            continue  # Only contiguous runtime steps can use a merged Runnable.
        produced = set()
        ordered = []
        for index in span:
            ordered.extend(n for n in steps[index]['inputs'] if n not in produced and n not in ordered)
            produced.update(steps[index]['outputs'])
        live = {n for n in produced if n in final or last_read.get(n, -1) > span[-1]}
        if ordered != inputs or live != {outputs[-1]}:
            continue  # The retained EDFs define the consumer's ABI order.
        member = key + '.bin'
        full_name = MERGED_PREFIX + member
        if full_name not in members:
            members[full_name] = raw
            hashes[full_name] = sha256(raw).hexdigest()
        elif members[full_name] != raw:
            raise ValueError('Merged regions with the same key must use identical compiled bytes')
        bindings.append({'steps': span, 'inputs': inputs, 'outputs': outputs[-1:],
                         'member': member, 'sha256': hashes[full_name]})
    if bindings:
        members[MERGED_MANIFEST] = _bytes({'schema': SCHEMA, 'execution_plan_sha256': _sha(plan),
            'packages': plan['compatibility'], 'entries': {'forward': sorted(bindings, key=lambda row: row['steps'])}})
    return members, len(bindings)
