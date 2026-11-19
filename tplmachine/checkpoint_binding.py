"""Bind plan weights to the original Hugging Face checkpoint instead of a repackaged copy.

The runtime then loads the source checkpoint (repo, commit, file SHA-256) itself, like
furiosa-llm `.fxb` packages do, and casts each tensor to the plan dtype at load.
A plan target is bound to a checkpoint tensor only when both hold the same values
after that cast, so renamed keys (e.g. transformers' load-time renames) are found
without model-specific rules. A weight split from a fused checkpoint tensor binds to
its row block (checkpoint_key + checkpoint_slice). Buffers that the checkpoint does
not hold (rotary frequencies, position/type ids) are computed from config, not
trained weights; they ship inside the package (package_tensors). Any other
transformed parameter is reported instead of guessed.
"""
import hashlib
from pathlib import Path

FLOATS = ('float32', 'float16', 'bfloat16')
PACKAGE_TENSORS = 'checkpoint/derived-tensors.safetensors'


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
    """Return (PLAN with targets renamed to original checkpoint keys, extra package members).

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
    kinds = {}
    for spec in tensors.values():
        if spec['kind'] in ('parameter', 'buffer'):
            kinds[spec['target']] = spec['kind']
    rows = {}  # trailing shape -> checkpoint keys with more rows (fused weights such as in_proj)
    for shape, keys in by_shape.items():
        if shape:
            rows.setdefault(shape[1:], []).extend((k, shape[0]) for k in keys)
    bound, sliced, derived, missing = {}, {}, {}, []
    for target in sorted(kinds):
        value = values[target].detach()

        def same(original):
            if original.dtype != value.dtype and not (original.is_floating_point() and value.is_floating_point()):
                return False
            return torch.equal(original.to(value.dtype), value)
        candidates = sorted(by_shape.get(tuple(value.shape), []), key=lambda k: (-_suffix_score(target, k), k))
        key = next((k for k in candidates if same(load(k))), None)
        if key is not None:
            bound[target] = key
            continue
        # A row block of a fused checkpoint tensor (e.g. q/k/v split from in_proj_weight).
        hit = None
        if value.ndim:
            n = value.shape[0]
            for k, total in sorted(rows.get(tuple(value.shape[1:]), []), key=lambda e: (-_suffix_score(target, e[0]), e[0])):
                if total <= n or total % n:
                    continue
                whole = load(k)
                for start in range(0, total, n):
                    if same(whole[start:start + n]):
                        hit = (k, start, start + n)
                        break
                if hit:
                    break
        if hit:
            sliced[target] = hit
        elif kinds[target] == 'buffer':
            derived[target] = value.contiguous()  # computed from config (rotary freqs, ids), not a checkpoint weight
        else:
            missing.append(target)
    if missing:
        raise ValueError(f'{len(missing)} plan weights have no equal tensor in {repo}@{revision[:8]}: {missing[:5]}')
    renamed = {t: k for t, k in bound.items()} | {t: f'{k}[{a}:{b}]' for t, (k, a, b) in sliced.items()}
    for spec in tensors.values():
        if spec['kind'] not in ('parameter', 'buffer'):
            continue
        target = spec['target']
        if target in derived:
            spec['package_tensor'] = True
            continue
        key = sliced[target][0] if target in sliced else bound[target]
        spec['target'] = renamed[target]
        if target in sliced:
            spec['checkpoint_key'] = key
            spec['checkpoint_slice'] = list(sliced[target][1:])
        stored = str(load(key).dtype).removeprefix('torch.')
        if stored != spec['dtype'].removeprefix('torch.'):
            if stored not in FLOATS:
                raise ValueError('only floating checkpoint tensors may be cast at load: ' + key)
            spec['checkpoint_dtype'] = stored
    for guard in plan.get('frozen_buffer_guards', []):
        guard['target'] = renamed.get(guard['target'], guard['target'])
    extra = {}
    if derived:
        from safetensors.torch import save
        raw = save(dict(sorted(derived.items())))
        extra[PACKAGE_TENSORS] = raw
    record = {'repo': repo, 'revision': revision, 'files': {f: _sha256(root / f) for f in sorted(files)}}
    if derived:
        record['package_tensors'] = {'member': PACKAGE_TENSORS, 'sha256': hashlib.sha256(extra[PACKAGE_TENSORS]).hexdigest(),
                                     'targets': sorted(derived)}
    plan['source_metadata'] = dict(plan['source_metadata'], checkpoint=record)
    return plan, extra
