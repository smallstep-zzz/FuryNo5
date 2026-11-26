"""Opt-in FP32 Conv/Sigmoid/Mul composition into one public TCL root.

Qualified for the retained three-Conv fixture, not universal model acceptance.
This module is intentionally not wired into default model export or packaging.
"""
import re
from hashlib import sha256

from .tcl_conv2d import build_conv2d


def emit_conv_chain(stages):
    """Preserve intermediate FP32 writes and reuse producer axes at every link."""
    if not 1 <= len(stages) <= 8:
        raise ValueError('coarse convolution chain requires 1..8 stages')
    axes, parameters, body = {}, [], []
    current, previous = 'x', None
    for index, (dims, bias, activation) in enumerate(stages):
        if 'Groups' in dims:
            raise ValueError('Single-root chain composition currently requires ordinary convolutions')
        source = build_conv2d(dims, bias=bias, dtype='float32', coarse=True)
        bindings = {name: int(size) for name, size in re.findall(r'(\w+)=(\d+)', source.split('>')[0])}
        rename = {name: f'L{index}{name}' for name in bindings}
        if previous is not None:
            if tuple(dims[k] for k in ('B', 'C', 'H', 'W')) != tuple(axes[a] for a in previous):
                raise ValueError('coarse convolution chain shape mismatch')
            rename.update(zip(('B', 'C', 'H', 'W'), previous, strict=True))
        for name, size in bindings.items():
            if rename[name] in axes and axes[rename[name]] != size:
                raise ValueError('coarse convolution axis conflict')
            axes[rename[name]] = size
        if index == 0:
            parameters.append('    x: ['+', '.join(rename[k] for k in ('B', 'C', 'H', 'W'))+']/f32')
        parameters.append(f'    w{index}: ['+', '.join(rename[k] for k in ('K', 'C', 'KH', 'KW'))+']/f32')
        if bias:
            parameters.append(f'    b{index}: [{rename["K"]}]/f32')
        names = set(re.findall(r'^    (\w+):', source, flags=re.M)) - bindings.keys()
        rename.update({name: f'l{index}_{name}' for name in names})
        rename.update(x=current, w=f'w{index}', bias=f'b{index}')
        # Only our fixed emitter output is composed; this never parses user TCL.
        fragment = source.split(') -> ', 1)[1].split(':\n', 1)[1]
        fragment = re.sub(r'\b[A-Za-z_]\w*\b', lambda m: rename.get(m[0], m[0]), fragment)
        lines = fragment.splitlines()
        current = lines[-1].removeprefix('    return ')
        body.extend(lines[:-1])
        previous = tuple(rename[k] for k in ('B', 'K', 'U', 'V'))
        typed = '['+', '.join(previous)+']/f32'
        if activation:
            sigmoid, product = f'l{index}_sigmoid', f'l{index}_activation'
            body.extend(f'''    {sigmoid}: {typed} = tk.Elementwise(
        %0 = read({current})
        %1 = ve.exec(neg_f %0)
        %2 = ve.exec(exp %1)
        %3 = ve.exec(%2 + f1.0)
        %4 = ve.exec(f1.0 / %3)
        write.to({typed})
    )
    {product}: {typed} = tk.Elementwise(
        %0 = read({current})
        %1 = read({sigmoid})
        %2 = ve.exec(%0 * %1)
        write.to({typed})
    )'''.splitlines())
            current = product
    bound = ', '.join(f'{name}={size}' for name, size in axes.items())
    inferred = set(re.findall(r'\bL\d+[A-Z]+\b', '\n'.join(parameters)))
    parameters.extend(f'    {name}: Axis' for name in axes if name not in inferred)
    return (
        f'def conv_chain<{bound}>(\n'+',\n'.join(parameters)+f'\n) -> {typed}:\n'
        +'\n'.join(body)+f'\n    return {current}\n')


def lower_conv_chain(exported, inputs, decompositions):
    """Whole linear Conv/(Sigmoid→Mul) region only; refuse branches/live-outs."""
    import operator
    import torch
    import furiosa.torch as sdk
    from .tcl_conv2d import conv2d_request, conv2d_geometry
    from .spatial_convolution import _coarse_dense_specs

    module = exported.module()
    nodes = [n for n in module.graph.nodes if n.op == 'call_function']
    stages, operands, consumed, current = [], [], set(), None
    for node in nodes:
        if node in consumed:
            continue
        if node.target not in (torch.ops.aten.convolution.default, torch.ops.aten.conv2d.default):
            raise ValueError('coarse chain contains an unsupported operation or branch')
        args, attrs = conv2d_request(node)
        if current is not None and args[0] is not current:
            raise ValueError('coarse chain input does not follow its producer')
        values = [arg.meta.get('val') for arg in args]
        if any(not isinstance(v, torch.Tensor) or v.dtype != torch.float32 or v.requires_grad for v in values):
            raise ValueError('coarse chain requires frozen FP32 tensors')
        specs = _coarse_dense_specs(values)
        dims, _ = conv2d_geometry(specs, attrs)
        if current is None:
            operands.append(args[0])
        operands.extend(args[1:])
        consumed.add(node)
        sigmoid = [u for u in node.users if u.target == torch.ops.aten.sigmoid.default and u.args == (node,) and not u.kwargs]
        activation = False
        current = node
        if len(sigmoid) == 1 and len(sigmoid[0].users) == 1:
            mul = next(iter(sigmoid[0].users))
            if (mul.target == torch.ops.aten.mul.Tensor and not mul.kwargs
                    and mul.args in ((node, sigmoid[0]), (sigmoid[0], node))
                    and set(node.users) == {sigmoid[0], mul}):
                current, activation = mul, True
                consumed.update((sigmoid[0], mul))
        if len(current.users) != 1:
            raise ValueError('coarse chain has an intermediate live-out')
        stages.append((dims, len(args) == 3, activation))
    output = next(n for n in module.graph.nodes if n.op == 'output')
    if consumed != set(nodes) or output.args != ((current,),):
        raise ValueError('coarse chain requires one tensor output and no hidden operations')
    source = emit_conv_chain(stages)
    name = '_fury_coarse_chain'
    if hasattr(module, name):
        raise ValueError('coarse chain name conflict')
    module.add_module(name, sdk.TclModule(source))
    with module.graph.inserting_before(output):
        packed = module.graph.call_module(name, tuple(operands))
        result = module.graph.call_function(operator.getitem, (packed, 0))
    output.args = ((result,),)
    module.graph.eliminate_dead_code()
    module.graph.lint()
    module.recompile()
    graph = torch.export.export(module, tuple(inputs), strict=False).run_decompositions(decompositions)
    return graph, {'tcl_roots': 1, 'convolutions': len(stages), 'original_aten_ops': len(nodes),
                   'tcl_sha256': sha256(source.encode()).hexdigest()}, source
