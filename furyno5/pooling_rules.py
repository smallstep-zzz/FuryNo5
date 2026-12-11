"""Exact-value BF16 MaxPool2d for static dense NCHW tensors."""
from __future__ import annotations

from dataclasses import dataclass
from math import prod

from .tcl_layout import _strides


@dataclass(frozen=True)
class PoolingProgram:
    dsl: str
    shape: tuple
    dtype: str = 'bfloat16'


_OPTIONS = ('kernel_size', 'stride', 'padding', 'dilation', 'ceil_mode')
_SUPPORTED = ((3, 3), (2, 2), (1, 1), (1, 1), False)
# YOLO SPPF: same-size 5x5 window, stride 1, padding 2.
_SUPPORTED_ALL = (_SUPPORTED, ((5, 5), (1, 1), (2, 2), (1, 1), False))


def _pair(value):
    if type(value) is int:
        return value, value
    if isinstance(value, (tuple, list)) and len(value) in (1, 2) and all(type(n) is int for n in value):
        return value[0], value[-1]
    raise ValueError('MaxPool2d requires static integer pairs')


def _attributes(attrs):
    if not isinstance(attrs, dict) or set(attrs) - set(_OPTIONS) or 'kernel_size' not in attrs:
        raise ValueError('MaxPool2d requires qualified static attributes')
    kernel = _pair(attrs['kernel_size'])
    stride = attrs.get('stride', [])
    stride = kernel if isinstance(stride, (tuple, list)) and not stride else _pair(stride)
    padding = _pair(attrs.get('padding', 0))
    dilation = _pair(attrs.get('dilation', 1))
    ceil_mode = attrs.get('ceil_mode', False)
    options = (kernel, stride, padding, dilation, ceil_mode)
    if ceil_mode is not False or options not in _SUPPORTED_ALL:
        raise ValueError('MaxPool2d requires kernel 3×3/stride 2×2/padding 1×1 or 5×5/1×1/2×2, dilation 1×1 and floor mode')
    return dict(zip(_OPTIONS, options))


def max_pool2d_request(node):
    """Read the value-only ATen overload and canonicalize its scalar geometry."""
    from torch.fx import Node

    if (str(node.target) != 'aten.max_pool2d.default' or not 1 <= len(node.args) <= 6
            or not isinstance(node.args[0], Node)):
        raise ValueError('MaxPool2d requires one tensor and the value-only overload')
    attrs = dict(zip(_OPTIONS, node.args[1:]))
    if attrs.keys() & node.kwargs.keys():
        raise ValueError('duplicate MaxPool2d attributes')
    return [node.args[0]], _attributes(attrs | dict(node.kwargs))


def validate_max_pool2d(specs, attrs):
    """Validate the typed contract without loading the TCL SDK or reading values."""
    _attributes(attrs)
    if len(specs) != 1 or specs[0].get('dtype') != 'bfloat16':
        raise ValueError('MaxPool2d requires one BF16 tensor')
    shape = specs[0].get('shape')
    stride = specs[0].get('stride')
    if (not isinstance(shape, (tuple, list)) or len(shape) != 4
            or any(type(n) is not int or n <= 0 for n in shape)
            or not isinstance(stride, (tuple, list)) or any(type(n) is not int for n in stride)
            or tuple(stride) != _strides(shape)):
        raise ValueError('MaxPool2d requires positive static dense NCHW shape and strides')
    b, c, h, w = shape
    options = _attributes(attrs)
    (kh, kw), (sh, sw), (ph, pw) = options['kernel_size'], options['stride'], options['padding']
    if c < 2 or min(h, w) < max(kh, kw) - 2 or min(h, w) < 3 or h * w > 32768:
        raise ValueError('MaxPool2d requires C≥2, H/W≥3 and H×W≤32768')
    u, v = (h + 2 * ph - kh) // sh + 1, (w + 2 * pw - kw) // sw + 1
    result = (b, c, u, v)
    window = kh * kw
    # Bound rank transform, padded/packed keys, gathered windows and output staging.
    working_bytes = (42 * prod(shape) + 12 * b * c * (h + 2 * ph) * (w + 2 * pw)
                     + 8 * window * prod(result) + 32 * prod(result) + 8 * window * u * v)
    if working_bytes > 128 << 20:
        raise ValueError('MaxPool2d working set exceeds 128 MiB')
    return result


def build_max_pool2d(specs, attrs):
    output = validate_max_pool2d(specs, attrs)
    options = _attributes(attrs)
    source = _official_pool_source(tuple(specs[0]['shape']), options['kernel_size'],
                                   options['stride'], options['padding'])
    return PoolingProgram(source, output)


def compile_max_pool2d(specs, attrs, *, artifact_root=None):
    from .tcl_compiler import compile_source

    program = build_max_pool2d(specs, attrs)
    base = {
        'inputs': [dict(specs[0], name='p0', kind='user_input', user_index=0)],
        'outputs': [{'name': 'y', 'shape': list(program.shape), 'dtype': program.dtype,
                     'stride': list(_strides(program.shape))}],
        'source_identity': {'kind': 'public-bfloat16-max-pool2d', 'attributes': _attributes(attrs)},
        'tcl_rule': 'bf16_pool_integer_ordered_keys_v1',
    }
    return compile_source(program.dsl, base, artifact_root=artifact_root).contract


def _official_pool_source(shape, kernel_size, stride, padding):
    import furiosa.tcl as tcl

    # Ordered BF16 bits preserve subnormals and avoid comparing floats with FTZ.
    # For equal values use earliest spatial position, then restore the zero sign.
    # NaN ranks above +inf and decodes to a canonical BF16 NaN.
    @tcl.tensor_operation
    def copy(value):
        return tcl.commit(tcl.fetch(value))

    @tcl.tensor_operation
    def widen(value):
        return tcl.commit.typecast(tcl.fetch.typecast(value,tcl.i32),tcl.i32)

    @tcl.tensor_operation
    def magnitude(bits):
        return tcl.commit.typecast(tcl.operation.bit_andi(bits,32767),tcl.i32)

    @tcl.tensor_operation
    def order(bits):
        mask=tcl.operation.bit_andi(tcl.operation.shr_arith(bits,31),32767)
        return tcl.commit.typecast(tcl.operation.bit_xori(bits,mask),tcl.i32)

    @tcl.tensor_operation
    def zero_rank(mag,rank):
        return tcl.commit.typecast(tcl.operation.where(mag==0,0,rank),tcl.i32)

    @tcl.tensor_operation
    def nan_rank(mag,rank):
        return tcl.commit.typecast(tcl.operation.where(mag>32640,32767,rank),tcl.i32)

    @tcl.tensor_operation
    def zero_sign(bits):
        return tcl.commit.typecast(tcl.operation.shr_logical(bits,31),tcl.i32)

    @tcl.tensor_operation
    def high_part(rank, Shift):
        return tcl.commit.typecast(tcl.operation.shl(rank,Shift),tcl.i32)

    @tcl.tensor_operation
    def priority_part(priority):
        return tcl.commit.typecast(tcl.operation.shl(priority,1),tcl.i32)

    @tcl.tensor_operation
    def combine(left,right):
        return tcl.commit.typecast(tcl.operation.bit_ori(left,right),tcl.i32)

    @tcl.tensor_operation
    def rank_part(bits, Shift):
        return tcl.commit.typecast(tcl.operation.shr_arith(bits,Shift),tcl.i32)

    @tcl.tensor_operation
    def recover_sign(bits):
        return tcl.commit.typecast(tcl.operation.shl(tcl.operation.bit_andi(bits,1),15),tcl.i32)

    @tcl.tensor_operation
    def restore_zero(rank,zero,raw):
        return tcl.commit.typecast(tcl.operation.where(rank==0,zero,raw),tcl.i32)

    @tcl.tensor_operation
    def restore_nan(rank,raw):
        return tcl.commit.typecast(tcl.operation.where(rank==32767,32704,raw),tcl.i32)


    @tcl.tensor_operation
    def spatial_priority(value, Last):
        return tcl.commit.typecast(tcl.operation.subi(Last,value),tcl.i32)

    @tcl.tensor_operation
    def broadcast_grid(value, Rows, Cols):
        return tcl.commit(tcl.fetch.broadcast(value,[Rows,Cols]))

    @tcl.tensor_operation
    def sum_offsets(rows,cols):
        return tcl.commit.typecast(tcl.operation.addi(rows,cols),tcl.i32)

    @tcl.tensor_operation
    def reorder3(value, A, B, C):
        return tcl.commit(tcl.fetch.broadcast(value,[A,B,C]))

    @tcl.tensor_operation
    def reorder4(value, A, B, C, D):
        return tcl.commit(tcl.fetch.broadcast(value,[A,B,C,D]))

    @tcl.tensor_operation
    def sign_extend16(value):
        # The 16 BF16 bits as a signed 32-bit value, so the narrowing below never saturates.
        return tcl.commit.typecast(tcl.operation.shr_arith(tcl.operation.shl(value,16),16),tcl.i32)

    @tcl.tensor_operation
    def narrow16(value):
        return tcl.commit.typecast(tcl.fetch.typecast(value,tcl.i16),tcl.i16)

    @tcl.tensor_operation
    def reduce_window(value,Win):
        return tcl.commit.typecast(tcl.operation.reduce(value,axes=[Win],op=tcl.Maxi),tcl.i32)

    b,c,h,w=shape
    kh,kw=kernel_size
    sh,sw=stride
    ph,pw=padding
    hp,wp=h+2*ph,w+2*pw
    u,v=(hp-kh)//sh+1,(wp-kw)//sw+1
    shift=(h*w-1).bit_length()+1

    @tcl.kernel
    def max_pool(value:tcl.bf16[B,C,H,W], U:tcl.Axis, V:tcl.Axis)->tcl.bf16[B,C,U,V]:
        Area=tcl.Axis(h*w)
        HP=tcl.Axis(hp)
        WP=tcl.Axis(wp)
        PH=tcl.Axis(ph)
        PW=tcl.Axis(pw)
        Spatial=tcl.Axis(hp*wp)
        KH=tcl.Axis(kh)
        KW=tcl.Axis(kw)
        Output=tcl.Axis(u*v)
        Window=tcl.Axis(kh*kw)
        Gathered=tcl.Axis(u*v*kh*kw)

        original:tcl.i16[B,C,H,W]=tcl.transmute(value)
        bits=widen(original)
        mag=magnitude(bits)
        ranks=nan_rank(mag,zero_rank(mag,order(bits)))
        positions:tcl.i32[Area]=tcl.arange(Area)
        reversed_positions=spatial_priority(positions,Last=h*w-1)
        grid:tcl.i32[H,W]=tcl.reshape(reversed_positions)
        priority=priority_part(grid)
        signs_and_ties=combine(zero_sign(bits),priority)
        keys=combine(high_part(ranks,Shift=shift),signs_and_ties)

        pad_width:tcl.i32[B,C,H,PW]=tcl.full(-2147483648)
        padded_w:tcl.i32[B,C,H,WP]=tcl.concat([pad_width,keys,pad_width],output_axis_at=(WP,3))
        pad_height:tcl.i32[B,C,PH,WP]=tcl.full(-2147483648)
        padded:tcl.i32[B,C,HP,WP]=tcl.concat([pad_height,padded_w,pad_height],output_axis_at=(HP,2))
        nchw:tcl.i32[B,C,Spatial]=tcl.reshape(padded)
        pixels:tcl.i32[B,Spatial,C]=reorder3(nchw,A=B,B=Spatial,C=C)

        frame_rows:tcl.i32[U]=tcl.arange(0,u*sh*wp,step=sh*wp,output_axis=U)
        frame_cols:tcl.i32[V]=tcl.arange(0,v*sw,step=sw,output_axis=V)
        frame_grid:tcl.i32[U,V]=sum_offsets(broadcast_grid(frame_rows,Rows=U,Cols=V),frame_cols)
        frames:tcl.i32[Output]=tcl.reshape(frame_grid)
        tap_rows:tcl.i32[KH]=tcl.arange(0,kh*wp,step=wp,output_axis=KH)
        tap_cols:tcl.i32[KW]=tcl.arange(0,kw,output_axis=KW)
        tap_grid:tcl.i32[KH,KW]=sum_offsets(broadcast_grid(tap_rows,Rows=KH,Cols=KW),tap_cols)
        taps:tcl.i32[Window]=tcl.reshape(tap_grid)
        gather_grid:tcl.i32[Output,Window]=sum_offsets(broadcast_grid(frames,Rows=Output,Cols=Window),taps)
        indices:tcl.i32[Gathered]=tcl.reshape(gather_grid)
        selected:tcl.i32[B,Gathered,C]=tcl.gather(pixels,indices,Spatial)
        windows:tcl.i32[B,Output,Window,C]=tcl.reshape(selected)
        packed:tcl.i32[B,Output,C,Window]=reorder4(windows,A=B,B=Output,C=C,D=Window)
        winning=reduce_window(packed,Win=Window)
        reordered:tcl.i32[B,C,Output]=reorder3(winning,A=B,B=C,C=Output)
        winner:tcl.i32[B,C,U,V]=tcl.reshape(reordered)

        rank=rank_part(winner,Shift=shift)
        raw=restore_nan(rank,restore_zero(rank,recover_sign(winner),order(rank)))
        # Narrow the 16 result bits with a typecast. Slicing the low half out of a bf16[...,2] view of each i32
        # looked equivalent but cost 3.6 ms of the 4.1 ms this kernel took for [1,128,20,20] on the NPU
        # (tests/hardware/probe_pool_decode.py); widening and narrowing with typecast costs nothing measurable.
        narrowed=narrow16(sign_extend16(raw))
        result:tcl.bf16[B,C,U,V]=tcl.transmute(narrowed)
        return copy(result)

    return tcl.specialize_kernel(max_pool,dict(B=b,C=c,H=h,W=w,U=u,V=v)).dsl


def build_coarse_fp32_pool(specs, attrs):
    """Candidate FP32 value-only pool; IEEE edge domains need NPU qualification.

    The 512 MiB bound counts declared logical tensors, not measured physical HBM.
    Callers retain the frozen-inference contract; explicit training specs fail.
    """
    from .coarse_padding import sentinel_patches
    from .tcl_conv2d import conv2d_geometry

    options = _attributes(attrs)
    if (len(specs) != 1 or specs[0].get('dtype') != 'float32'
            or specs[0].get('requires_grad', False) is not False):
        raise ValueError('Coarse MaxPool2d requires one frozen FP32 tensor')
    shape, stride = specs[0].get('shape'), specs[0].get('stride')
    if (not isinstance(shape, (tuple, list)) or len(shape) != 4
            or any(type(n) is not int or n < 1 for n in shape)
            or shape[0] != 1 or shape[1] < 2
            or not isinstance(stride, (tuple, list))
            or any(type(n) is not int for n in stride) or tuple(stride) != _strides(shape)):
        raise ValueError('Coarse MaxPool2d requires positive static dense batch-one NCHW with C>=2')
    kh, kw = options['kernel_size']
    weight_shape = [shape[1], 1, kh, kw]
    weight_spec = dict(shape=weight_shape, stride=list(_strides(weight_shape)), dtype='float32')
    dims, output = conv2d_geometry([specs[0], weight_spec], dict(
        stride=list(options['stride']), padding=list(options['padding']),
        dilation=list(options['dilation']), groups=shape[1]))
    c, t, p, g = dims['C'], dims['H']*dims['W'], dims['P'], dims['G']
    working = 4*(3*c*t + c*(t+1) + 3*c*g + 4*c*p
                 + 8*g + 2*dims['U']*kh + 2*dims['V']*kw)
    if working > 512 << 20:
        raise ValueError('Coarse MaxPool2d exceeds its 512 MiB logical budget')
    sizes = {name: dims[name] for name in ('B', 'C', 'H', 'W', 'KH', 'KW', 'U', 'V', 'P', 'R', 'G')}
    lines = sentinel_patches(dims, sizes)
    lines += [
        '    indices_by_patch: [P, R]/i32 = reshape(indices)',
        '    padded: [C, B, P, R]/f32 = tk.Elementwise(\n'
        '        %0 = read(packed)\n        %1 = read(indices_by_patch)\n'
        f'        %2 = ve.exec(if %1 < i{t} {{ %0 }} else {{ f-inf }})\n'
        '        write.to([C, B, P, R]/f32)\n    )',
        '    reduced: [C, B, P]/f32 = tk.ReduceByVe(\n'
        '        %0 = read(padded)\n        %1 = ve.exec(max_f t[R] %0)\n'
        '        write.to([C, B, P]/f32)\n    )',
        '    spatial: [C, B, U, V]/f32 = reshape(reduced)',
        '    result: [B, C, U, V]/f32 = tk.TensorOperation(\n'
        '        %0 = read(spatial)\n        write.to([B, C, U, V]/f32)\n    )',
        '    return result',
    ]
    axes = ', '.join(f'{name}={size}' for name, size in sizes.items())
    parameters = ['    x: [B, C, H, W]/f32']
    parameters += [f'    {name}: Axis' for name in sizes if name not in ('B', 'C', 'H', 'W')]
    assertions = [f'    assert {name} == {size}' for name, size in sizes.items()]
    source = (f'def max_pool<{axes}>(\n'+',\n'.join(parameters)+'\n) -> [B, C, U, V]/f32:\n'
              +'\n'.join(assertions+lines)+'\n')
    return PoolingProgram(source, tuple(output), dtype='float32')


def lower_coarse_fp32_pools(exported, inputs, decompositions):
    """Embed value-only FP32 pooling; observed index outputs stay native."""
    import operator
    from hashlib import sha256
    import torch
    import furiosa.torch as sdk
    from .spatial_convolution import _coarse_dense_specs
    module = exported.module()
    module.graph.eliminate_dead_code()
    changes = []
    for node in list(module.graph.nodes):
        if node.target not in (torch.ops.aten.max_pool2d.default, torch.ops.aten.max_pool2d_with_indices.default):
            continue
        with_indices = node.target == torch.ops.aten.max_pool2d_with_indices.default
        users = list(node.users)
        if with_indices and any(u.target != operator.getitem or u.args != (node, 0) or u.kwargs for u in users):
            continue
        if not 2 <= len(node.args) <= 6:
            continue
        attrs = dict(zip(_OPTIONS, node.args[1:]))
        if set(attrs) & set(node.kwargs):
            raise ValueError('duplicate pooling attribute')
        attrs.update(node.kwargs)
        value = node.args[0].meta.get('val')
        if not isinstance(value, torch.Tensor) or value.dtype != torch.float32:
            continue
        source = build_coarse_fp32_pool(_coarse_dense_specs([value]), attrs)
        name = f'_fury_coarse_pool_{len(changes)}'
        if hasattr(module, name):
            raise ValueError('coarse pooling module name conflict')
        module.add_module(name, sdk.TclModule(source.dsl))
        with module.graph.inserting_before(node):
            packed = module.graph.call_module(name, (node.args[0],))
            output = module.graph.call_function(operator.getitem, (packed, 0))
        if with_indices:
            for user in users:
                output.meta = dict(user.meta)
                user.replace_all_uses_with(output)
                module.graph.erase_node(user)
        else:
            output.meta = dict(node.meta)
            node.replace_all_uses_with(output)
        module.graph.erase_node(node)
        changes.append({'node': node.name, 'module': name, 'tcl_sha256': sha256(source.dsl.encode()).hexdigest()})
    if not changes:
        return exported, changes
    module.graph.lint()
    module.recompile()
    return torch.export.export(module, tuple(inputs), strict=False).run_decompositions(decompositions), changes


AVERAGE_TARGETS = {
    f'aten.{prefix}{rank}d.default': (rank, adaptive)
    for rank in (1, 2, 3)
    for prefix, adaptive in (('avg_pool', False), ('adaptive_avg_pool', True))
}
AVERAGE_TARGETS['aten._adaptive_avg_pool3d.default'] = (3, True)


def average_pool_request(node):
    """Prove positive window geometry directly against the inferred output."""
    from torch.fx import Node

    rank, adaptive = AVERAGE_TARGETS[str(node.target)]
    keys = ('output_size',) if adaptive else (
        'kernel_size', 'stride', 'padding', 'ceil_mode', 'count_include_pad', 'divisor_override')
    options = dict(zip(keys, node.args[1:]))
    if (not 1 <= len(node.args) <= len(keys)+1 or not isinstance(node.args[0], Node)
            or set(node.kwargs)-set(keys) or options.keys() & node.kwargs.keys()):
        raise ValueError('average pooling needs one input and static windows')
    options.update(node.kwargs)
    if keys[0] not in options:
        raise ValueError('missing average pooling window geometry')

    def axes(value):
        if type(value) is int:
            return (value,)*rank
        if not isinstance(value, (tuple, list)) or len(value) not in (1, rank):
            raise ValueError('average pooling needs static spatial geometry')
        return tuple(value)*rank if len(value) == 1 else tuple(value)

    source = node.args[0]
    spatial = source.meta['val'].shape[-rank:]
    shape = node.meta['val'].shape
    if not adaptive and rank == 3 and str(source.meta['val'].dtype) != 'torch.float32':
        raise ValueError('regular 3D average pooling has a qualified FP32 reference only')
    if adaptive:
        output = axes(options['output_size'])
        if (any(type(size) is not int or size < 1 for size in (*spatial, *output))
                or any(size % count for size, count in zip(spatial, output))):
            raise ValueError('adaptive windows must be uniform')
        kernel = stride = tuple(size//count for size,count in zip(spatial,output))
        padding = (0,)*rank
        divisor = None
    else:
        kernel = axes(options['kernel_size'])
        stride = options.get('stride', ())
        stride = kernel if isinstance(stride, (tuple, list)) and not stride else axes(stride)
        padding = axes(options.get('padding', 0))
        divisor = options.get('divisor_override')
        ceil = options.get('ceil_mode', False)
        include_padding = options.get('count_include_pad', True)
        if type(ceil) is not bool or type(include_padding) is not bool:
            raise ValueError('average pooling flags must be static')
        if len(shape) < rank or any(type(n) is not int or n < 1 for n in shape):
            raise ValueError('average pooling needs a static output shape')
        output = tuple(shape[-rank:])
        if divisor is None and (any(padding) or ceil):
            raise ValueError('border windows require an explicit constant divisor')
    return [source], {'kernel': list(kernel), 'stride': list(stride), 'padding': list(padding),
                      'output': list(output), 'divisor': divisor}


def lower_padded_average_pool(exported):
    """Keep explicit zero padding outside the gather EDF when it has a fixed divisor."""
    import torch

    aten = torch.ops.aten
    graph = exported.graph
    changed = 0
    for node in tuple(graph.nodes):
        target = str(node.target)
        if target not in AVERAGE_TARGETS or AVERAGE_TARGETS[target][1]:
            continue
        try:
            (source,), attrs = average_pool_request(node)
            rank = len(attrs['kernel'])
            if attrs['divisor'] is None:
                continue
            meta = source.meta['val']
            if (meta.dtype not in (torch.float32, torch.bfloat16) or not meta.is_contiguous()
                    or any(type(n) is not int or n <= 0 for n in meta.shape)):
                continue
            support = [(o-1)*s+k for o,s,k in zip(attrs['output'],attrs['stride'],attrs['kernel'])]
            pairs = [(left, max(left, need-size-left))
                     for left,need,size in zip(attrs['padding'], support, meta.shape[-rank:])]
            if not any(left or right for left,right in pairs):
                continue
            padding = [n for pair in reversed(pairs) for n in pair]
            padded = aten.constant_pad_nd.default(meta, padding, 0.)
            args = (attrs['kernel'], attrs['stride'], [0]*rank, False, True, attrs['divisor'])
            result = node.target(padded, *args)
            if (result.shape != node.meta['val'].shape or result.dtype != node.meta['val'].dtype
                    or result.stride() != node.meta['val'].stride()):
                continue
        except (ValueError, RuntimeError, TypeError, AttributeError):
            continue
        with graph.inserting_before(node):
            value = graph.call_function(aten.constant_pad_nd.default, (source, padding, 0.))
            value.meta['val'] = padded
        node.args, node.kwargs = (value, *args), {}
        changed += 1
    if changed:
        graph.lint()
        exported.graph_module.recompile()
    return changed


def build_average_pool(specs, attrs):
    from .tcl_layout import _dense, _shape, emit_flat_gather

    if len(specs) != 1 or set(attrs) != {'kernel', 'stride', 'padding', 'output', 'divisor'}:
        raise ValueError('average pooling needs one tensor and checked window attributes')
    spec = specs[0]
    shape = _shape(spec['shape'])
    kernel, stride, out = (_shape(attrs[key]) for key in ('kernel', 'stride', 'output'))
    padding = tuple(attrs['padding'])
    rank = len(kernel)
    divisor = prod(kernel) if attrs['divisor'] is None else attrs['divisor']
    if (spec['dtype'] not in ('float32', 'bfloat16') or not _dense(shape, spec['stride'])
            or not 1 <= rank == len(stride) == len(out) == len(padding) <= 3
            or len(shape) not in (rank+1, rank+2) or len(spec['stride']) != len(shape)
            or any(type(p) is not int or p < 0 or 2*p > k for k,p in zip(kernel,padding))
            or type(divisor) is not int or not 0 < divisor <= 2**31-1
            or prod(kernel) > 512):
        raise ValueError('average pooling needs dense floating values and bounded static windows')
    original_spatial, prefix_shape = shape[-rank:], shape[:-rank]
    support = [(n-1)*s+k for n,s,k in zip(out,stride,kernel)]
    if any(size > n+2*p+s-1 or (o-1)*s >= n+p
           for size,n,p,s,o in zip(support,original_spatial,padding,stride,out)):
        raise ValueError('average pooling window is outside the qualified extent')
    if any(padding) or any(n > size for n,size in zip(support,original_spatial)):
        raise ValueError('average pooling needs an explicit supported zero-padding boundary')
    result = (*prefix_shape, *out)
    fields = (prod(prefix_shape), *out, *kernel)
    count, reads, positions = prod(shape), prod(fields), prod(result)
    if (count + reads)*16 > 64 << 20:
        raise ValueError('average pooling exceeds the bounded gather working set')
    dtype = 'f32' if spec['dtype'] == 'float32' else 'bf16'
    input_axes = [f'I{i}' for i in range(len(shape))]
    output_axes = [f'O{i}' for i in range(len(result))]
    grid_axes = [f'G{i}' for i in range(len(fields))]
    sizes = dict(zip(input_axes, shape)) | dict(zip(output_axes, result)) | dict(zip(grid_axes, fields))
    sizes.update(F=positions, W=prod(kernel), Q=reads, V=count, P=4 if dtype == 'f32' else 8, K=1)

    def typed(axes, element=dtype):
        return '[' + ', '.join(axes) + ']/' + element

    dense_strides = _strides(original_spatial)
    coefficients = [prod(original_spatial), *(s*d for s,d in zip(stride,dense_strides)), *dense_strides]
    grid = typed(grid_axes,'i32')
    previous = 'base'
    lines = [f'    base: {grid} = full(0)']
    for i,(axis,size,scale) in enumerate(zip(grid_axes,fields,coefficients)):
        if size == 1:
            continue
        name = f'index{i}'
        coordinate = f'[{axis}]/i32'
        lines.extend([f'    coord{i}: {coordinate} = arange(start=0, {size}, step=1)',
                      f'    weight{i}: {coordinate} = tk.Elementwise(',
                      f'        %0 = read(coord{i})', f'        %1 = ve.exec(%0 *_i i{scale})',
                      f'        write.to({coordinate})', '    )',
                      f'    {name}: {grid} = tk.Elementwise(',
                      f'        %0 = read({previous})', f'        %1 = read(weight{i})',
                      '        %2 = ve.exec(%0 +_fxp %1)', f'        write.to({grid})', '    )'])
        previous = name
    lines.append(f'    linear: [Q]/i32 = reshape({previous})')
    values = emit_flat_gather(lines, table='x', index='linear', size_axis='V', count_axis='Q',
                              pad_axis='P', first_axis='K', dtype=dtype, output_axes=['F','W'], prefix='p_')
    lines += [
        f'    sums: [F]/f32 = tk.ReduceByVe(\n        %0 = read({values})',
        '        %1 = ve.exec(+ t[W] %0)\n        write.to([F]/f32)\n    )',
        f'    averaged: [F]/{dtype} = tk.Elementwise(\n        %0 = read(sums)',
        f'        %1 = ve.exec(%0 / f{float(divisor)!r})\n        write.to([F]/{dtype})\n    )',
        f'    y: {typed(output_axes)} = reshape(averaged)', '    return y',
    ]
    bindings = ', '.join(f'{axis}={size}' for axis,size in sizes.items())
    params = ', '.join([f'x: {typed(input_axes)}', *(f'{axis}: Axis' for axis in sizes if axis not in input_axes)])
    source = f'def average_pool<{bindings}>({params}) -> {typed(output_axes)}:\n'
    source += ''.join(f'    assert {axis} == {size}\n' for axis,size in sizes.items())
    return PoolingProgram(source+'\n'.join(lines)+'\n',result,spec['dtype'])


def compile_average_pool(specs, attrs, *, artifact_root=None):
    from .tcl_compiler import compile_source

    program = build_average_pool(specs, attrs)
    base = {'inputs': [dict(specs[0], name='p0', kind='user_input', user_index=0)],
            'outputs': [{'name': 'y', 'shape': list(program.shape), 'dtype': program.dtype,
                         'stride': list(_strides(program.shape))}],
            'source_identity': {'kind': 'static-average-pool', 'attributes': attrs},
            'tcl_rule': 'axis_average_gather_v1'}
    return compile_source(program.dsl, base, artifact_root=artifact_root).contract
