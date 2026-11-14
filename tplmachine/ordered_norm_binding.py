"""Bind resident EDF fragments into the parent execution plan."""


def append_resident_fragment(fragment, inputs, outputs, tensors, steps, kernels, prefix):
    """Connect a resident fragment and share identical input-independent tensors."""
    entry = fragment['entries']['forward']
    names = dict(zip(entry['inputs'], inputs, strict=True))
    names.update(zip(entry['outputs'], outputs, strict=True))
    for step in entry['steps']:
        key = step['kernel']
        kernel = fragment['kernels'][key]
        if key in kernels and kernels[key] != kernel:
            raise ValueError('resident fragment kernel identity conflict')
        kernels[key] = kernel
        local, = step['outputs']
        target = names.get(local)
        if target is None:
            # ':' is absent from FX node names.
            target = f'c:{key}' if not step['inputs'] else f'{prefix}:{local}'
            names[local] = target
        if not step['inputs'] and target in tensors:
            continue
        if target not in tensors:
            tensors[target] = fragment['tensors'][local]
        steps.append({'kernel':key, 'inputs':[names[x] for x in step['inputs']], 'outputs':[target]})


append_ordered_norm = append_resident_fragment
