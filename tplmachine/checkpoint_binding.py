"""Bind plan weights to the original Hugging Face checkpoint instead of a repackaged copy.

The runtime then loads the source checkpoint (repo, commit, file SHA-256) itself, like
furiosa-llm `.fxb` packages do, and casts each tensor to the plan dtype at load.
A plan target is bound to a checkpoint tensor only when both hold the same values
after that cast, so renamed keys (e.g. transformers' load-time renames) are found
without model-specific rules. Transformed tensors (fused/split/transposed) have no
equal checkpoint tensor and are reported instead of guessed.
"""
import hashlib
from pathlib import Path

FLOATS = ('float32', 'float16', 'bfloat16')


def _sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def _suffix_score(target, key):
    a, b = target.split('.')[::-1], key.split('.')[::-1]
    n = 0
    while n < min(len(a), len(b)) and a[n] == b[n]:
        n += 1
    return n


def model_values(model):
    import torch
    if isinstance(model, torch.export.ExportedProgram):
        return dict(model.state_dict) | dict(getattr(model, 'constants', {}) or {})
    return dict(model.named_parameters()) | dict(model.named_buffers())


def bind_original_checkpoint(plan, values, checkpoint):
    """Return PLAN with parameter/buffer targets renamed to original checkpoint keys.

    checkpoint: {'repo': 'org/name', 'revision': 40-hex commit, 'root': local snapshot dir,
                 'files': ['model.safetensors', ...]} (index JSON included for sharded files).
    """
    import re
    import torch
    from safetensors import safe_open
    repo, revision, root = checkpoint['repo'], checkpoint['revision'], Path(checkpoint['root'])
    files = list(checkpoint['files'])
    if not re.fullmatch(r'[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+', repo) or not re.fullmatch('[0-9a-f]{40}', revision):
        raise ValueError('original checkpoint needs repo and a 40-hex commit')
    shards = [f for f in files if f.endswith('.safetensors')]
    if not shards or (len(shards) > 1 and not any(f.endswith('.safetensors.index.json') for f in files)):
        raise ValueError('original checkpoint needs safetensors files (and the index for shards)')
    by_shape, source = {}, {}
    for name in shards:
        with safe_open(str(root / name), framework='pt', device='cpu') as reader:
            for key in reader.keys():
                if key in source:
                    raise ValueError('duplicate checkpoint tensor: ' + key)
                source[key] = (name, reader.get_slice(key).get_dtype())
                by_shape.setdefault(tuple(reader.get_slice(key).get_shape()), []).append(key)
    readers = {}

    def load(key):
        name = source[key][0]
        if name not in readers:
            readers[name] = safe_open(str(root / name), framework='pt', device='cpu')
        return readers[name].get_tensor(key)

    tensors = plan['tensors']
    targets = sorted({s['target'] for s in tensors.values() if s['kind'] in ('parameter', 'buffer')})
    bound, missing = {}, []
    for target in targets:
        value = values[target].detach()
        candidates = sorted(by_shape.get(tuple(value.shape), []), key=lambda k: (-_suffix_score(target, k), k))
        for key in candidates:
            original = load(key)
            if original.dtype != value.dtype and not (original.is_floating_point() and value.is_floating_point()):
                continue
            if torch.equal(original.to(value.dtype), value):
                bound[target] = key
                break
        else:
            missing.append(target)
    if missing:
        raise ValueError(f'{len(missing)} plan weights have no equal tensor in {repo}@{revision[:8]}: {missing[:5]}')
    for spec in tensors.values():
        if spec['kind'] not in ('parameter', 'buffer'):
            continue
        key = bound[spec['target']]
        stored = str(load(key).dtype).removeprefix('torch.')
        spec['target'] = key
        if stored != spec['dtype'].removeprefix('torch.'):
            if stored not in FLOATS:
                raise ValueError('only floating checkpoint tensors may be cast at load: ' + key)
            spec['checkpoint_dtype'] = stored
    for guard in plan.get('frozen_buffer_guards', []):
        guard['target'] = bound[guard['target']]
    plan['source_metadata'] = dict(plan['source_metadata'], checkpoint={
        'repo': repo, 'revision': revision, 'files': {f: _sha256(root / f) for f in sorted(files)}})
    return plan
