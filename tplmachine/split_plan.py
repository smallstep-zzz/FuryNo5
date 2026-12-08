"""Apply a FuryFast split plan (``furyfast.split-plan.v1``) while a model is captured.

FuryFast decides which large layers to compute in pieces and how many; FuryNo5 only follows the
plan. A rule names a call by its op and operand shapes; during ``torch.export`` every matching call
is replaced by row chunks whose outputs are concatenated in order, so the computation is the same and
the compiler schedules ``chunks`` small pieces instead of one large one:

- ``scaled_dot_product_attention`` (axis ``query``): each query chunk attends to all keys and values
  with its own rows of the mask (softmax runs per query row).
- ``linear`` / ``matmul`` (axis ``rows``): each chunk of the left operand's rows (dim -2) is
  multiplied by the whole weight / right operand.
"""
import json
from contextlib import ExitStack, contextmanager
from pathlib import Path

SCHEMA = 'furyfast.split-plan.v1'
# op -> (shape names in a rule, split axis)
OPS = {'scaled_dot_product_attention': (('q_shape', 'k_shape'), 'query'),
       'linear': (('x_shape', 'w_shape'), 'rows'),
       'matmul': (('a_shape', 'b_shape'), 'rows')}


def load_split_plan(plan):
    """A plan dict or path -> {(op, left_shape, right_shape): chunks}; rules without a split are kept whole."""
    data = json.loads(Path(plan).read_text()) if isinstance(plan, (str, Path)) else plan
    if not isinstance(data, dict) or data.get('schema') != SCHEMA:
        raise ValueError(f'split plan must have schema {SCHEMA}')
    rules = {}
    for rule in data.get('rules', []):
        op = rule.get('op')
        if op not in OPS or rule.get('split') is None:
            continue
        (left_name, right_name), axis = OPS[op]
        split = rule['split']
        chunks = split.get('chunks')
        if split.get('axis') != axis or type(chunks) is not int or chunks < 1:
            raise ValueError(f'unsupported split {split} for {op}')
        left, right = tuple(rule[left_name]), tuple(rule[right_name])
        if not all(type(n) is int and n > 0 for n in left + right) or len(left) < 2 or left[-2] % chunks:
            raise ValueError(f'row count of {list(left)} does not divide into {chunks} chunks')
        rules[(op, left, right)] = chunks
    return rules


def _hit(hits, op, left, right):
    rule = f'{op} {list(left.shape)}x{list(right.shape)}'
    hits[rule] = hits.get(rule, 0) + 1


def _rows(t, i, rows):
    return t[..., i*rows:(i+1)*rows, :]


@contextmanager
def applied_split_plan(plan, hits):
    """Inside the block, matching calls run in row chunks; ``hits`` counts them per rule."""
    import torch
    import torch.nn.functional as F
    rules = load_split_plan(plan)
    originals = dict(sdpa=F.scaled_dot_product_attention, linear=F.linear, matmul=torch.matmul,
                     dunder=torch.Tensor.__matmul__)

    def sdpa(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, **kw):
        original = originals['sdpa']
        chunks = rules.get(('scaled_dot_product_attention', tuple(query.shape), tuple(key.shape)))
        if chunks is None or chunks == 1 or is_causal or dropout_p:
            return original(query, key, value, attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal, **kw)
        rows = query.shape[-2] // chunks
        per_row = attn_mask is not None and attn_mask.dim() >= 2 and attn_mask.shape[-2] == query.shape[-2]
        parts = [original(_rows(query, i, rows), key, value, attn_mask=_rows(attn_mask, i, rows) if per_row else attn_mask, **kw)
                 for i in range(chunks)]
        _hit(hits, 'scaled_dot_product_attention', query, key)
        return torch.cat(parts, dim=-2)

    def linear(x, w, b=None):
        chunks = rules.get(('linear', tuple(x.shape), tuple(w.shape)))
        if not chunks or chunks == 1:
            return originals['linear'](x, w, b)
        rows = x.shape[-2] // chunks
        _hit(hits, 'linear', x, w)
        return torch.cat([originals['linear'](_rows(x, i, rows), w, b) for i in range(chunks)], dim=-2)

    def matmul_with(original):
        def matmul(a, b, *rest):
            chunks = rules.get(('matmul', tuple(a.shape), tuple(b.shape))) if not rest and torch.is_tensor(b) else None
            if not chunks or chunks == 1 or b.dim() < 2:
                return original(a, b, *rest)
            rows = a.shape[-2] // chunks
            _hit(hits, 'matmul', a, b)
            return torch.cat([original(_rows(a, i, rows), b) for i in range(chunks)], dim=-2)
        return matmul

    patches = ((F, 'scaled_dot_product_attention', sdpa, originals['sdpa']), (F, 'linear', linear, originals['linear']),
               (torch, 'matmul', matmul_with(originals['matmul']), originals['matmul']),
               (torch.Tensor, '__matmul__', matmul_with(originals['dunder']), originals['dunder']))
    with ExitStack() as stack:
        for owner, name, patched, original in patches:
            setattr(owner, name, patched)
            stack.callback(setattr, owner, name, original)
        yield rules


CHUNK = 'split_chunk_'


def tag_split_chunks(exported):
    """Give each row chunk its own module scope so the builder can cut between chunks.

    A split call becomes ``cat([op(rows_0), ..., op(rows_n)])`` inside one module, which has no
    module boundary below it; when that module alone is too big to compile, bisection stops. Every
    node that feeds exactly one chunk (and the chunk itself) gets the call's module stack plus
    ``<module>.split_chunk_<i>``; shared nodes keep theirs. Returns the number of chunks tagged."""
    import torch
    tagged = 0
    for cat in list(exported.graph.nodes):
        if cat.target is not torch.ops.aten.cat.default or not isinstance(cat.args[0], (list, tuple)):
            continue
        roots = cat.args[0]
        if len(roots) < 2 or not all(isinstance(r, torch.fx.Node) and r.op == 'call_function' for r in roots) \
                or len({r.target for r in roots}) != 1:
            continue
        stack = dict(roots[0].meta.get('nn_module_stack') or {})
        if stack and str(list(stack.values())[-1][0]).rsplit('.', 1)[-1].startswith(CHUNK):
            continue   # already tagged
        owners = {}
        for i, root in enumerate(roots):
            seen, todo = set(), [root]
            while todo:
                node = todo.pop()
                if node in seen:
                    continue
                seen.add(node)
                owners.setdefault(node, set()).add(i)
                todo.extend(node.all_input_nodes)
        base = str(list(stack.values())[-1][0]) if stack else ''
        for node, owner in owners.items():
            if len(owner) == 1 and node.op == 'call_function':
                path = f'{base}.{CHUNK}{next(iter(owner))}' if base else f'{CHUNK}{next(iter(owner))}'
                node.meta['nn_module_stack'] = dict(stack, **{path: (path, 'furyno5.SplitChunk')})
        tagged += len(roots)
    return tagged


def sink_mask_row_slices(exported):
    """Move row slices of a materialized additive mask above the broadcast add that builds it.

    A query-chunked attention slices its rows out of a mask such as SAM's decomposed relative
    position bias, ``(rel_h + rel_w).view(B, H, N, N)``. Sliced after the add, the whole N x N mask
    is still built once; sliced before it, each chunk builds only its own rows. This rewrites
    ``slice(view(add(a, b)), d)`` into ``view(add(slice(a), slice(b)), ...)`` in place when the view
    leaves dims up to ``d`` alone and each operand either has the full row axis or broadcasts it.
    Same values; returns the number of slices moved."""
    import torch
    from torch._guards import detect_fake_mode
    aten = torch.ops.aten
    graph = exported.graph_module.graph
    moved = 0
    for node in list(graph.nodes):
        if node.target is not aten.slice.Tensor or not node.users:
            continue
        src, dim, start, end, step = (list(node.args) + [0, None, None, 1][len(node.args) - 1:])[:5]
        if step != 1 or getattr(src, 'target', None) not in (aten.view.default, aten.reshape.default):
            continue
        add = src.args[0]
        if getattr(add, 'target', None) is not aten.add.Tensor or add.kwargs or len(add.args) != 2 \
                or not all(isinstance(x, torch.fx.Node) for x in add.args):
            continue
        whole, out = list(add.meta['val'].shape), list(src.meta['val'].shape)
        dim = dim % len(out)
        if dim >= len(whole) or whole[:dim + 1] != out[:dim + 1]:
            continue
        size = whole[dim]
        start, end = (start or 0), min(size if end is None else end, size)
        plans = []
        for x in add.args:
            shape = list(x.meta['val'].shape)
            axis = dim - (len(whole) - len(shape))
            if axis < 0 or shape[axis] == 1:
                plans.append((x, None))
            elif shape[axis] == size:
                plans.append((x, axis))
            else:
                break
        if len(plans) != 2 or all(axis is None for _, axis in plans):
            continue
        fake = detect_fake_mode([add.meta['val']])

        def made(target, args):
            new = graph.call_function(target, tuple(args))
            new.meta.update({k: v for k, v in node.meta.items() if k != 'val'})
            vals = [a.meta['val'] if isinstance(a, torch.fx.Node) else a for a in args]
            with fake:
                new.meta['val'] = target(*vals)
            return new

        with graph.inserting_before(node):
            parts = [x if axis is None else made(aten.slice.Tensor, [x, axis, start, end]) for x, axis in plans]
            shape = out[:dim] + [end - start] + out[dim + 1:]
            replacement = made(aten.view.default, [made(aten.add.Tensor, parts), shape])
        node.replace_all_uses_with(replacement)
        graph.erase_node(node)
        moved += 1
    if moved:
        graph.eliminate_dead_code()
        graph.lint()
        exported.graph_module.recompile()
    return moved
