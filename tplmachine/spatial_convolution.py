"""Public Torch spatial packing for unsupported static, ungrouped convolution paths."""


def _replace_node(exported, node, out):
    """Replace node everywhere, including the exported output signature when node is a model output."""
    from dataclasses import replace
    from torch.export.graph_signature import TensorArgument
    specs = exported.graph_signature.output_specs
    for index, spec in enumerate(specs):
        if isinstance(spec.arg, TensorArgument) and spec.arg.name == node.name:
            specs[index] = replace(spec, arg=TensorArgument(out.name))
    node.replace_all_uses_with(out)
    node.graph.erase_node(node)


def _static_pair(value):
    if type(value) is int:
        return value, value
    if isinstance(value, (tuple, list)) and len(value) == 2 and all(type(n) is int for n in value):
        return tuple(value)
    raise ValueError('Convolution arguments must be static integer pairs')


def _transpose_request(node):
    if str(node.target) == 'aten.convolution.default' and len(node.args) == 9 and not node.kwargs:
        x, weight, bias, stride, padding, dilation, transposed, out_padding, groups = node.args
        if transposed is not True:
            raise ValueError('Expected transposed convolution')
    elif str(node.target) == 'aten.conv_transpose2d.input' and 2 <= len(node.args) <= 8:
        x, weight = node.args[:2]
        defaults = dict(bias=None, stride=(1, 1), padding=(0, 0), output_padding=(0, 0),
                        groups=1, dilation=(1, 1))
        positional = dict(zip(defaults, node.args[2:]))
        if set(node.kwargs) - set(defaults) or set(node.kwargs) & set(positional):
            raise ValueError('Unknown or duplicate transposed convolution attribute')
        options = defaults | positional | dict(node.kwargs)
        bias = options['bias']
        stride, padding, dilation = (options[key] for key in ('stride', 'padding', 'dilation'))
        out_padding, groups = options['output_padding'], options['groups']
    else:
        raise ValueError('Unsupported transposed convolution schema')
    if _static_pair(out_padding) != (0, 0):
        raise ValueError('Output padding needs a transposed-convolution overlap rule')
    operands = (x, weight) if bias is None else (x, weight, bias)
    return operands, dict(stride=stride, padding=padding, dilation=dilation, groups=groups)


def lower_bounded_spatial_convolutions(exported):
    """Lower finite dense FP32 convolutions into bounded spatial affine strips.

    Ordinary convolution preserves [channel, kernel height, kernel width] in
    the contraction axis. Nonoverlapping transposed convolution projects one
    pixel into a packed output patch and places it with a static permutation.
    Both routes reuse the FP32 linear planner for each strip.
    """
    import torch
    from torch.fx.node import map_arg

    from .concat_rules import join_tiles
    from .tcl_conv2d import conv2d_geometry, conv2d_request, fp32_patch_tiles

    def dense(node, *, allow_channels_last=False):
        value = node.meta.get('val') if isinstance(node, torch.fx.Node) else None
        if (isinstance(value, torch.Tensor) and value.layout == torch.strided
                and value.device.type == 'cpu' and value.dtype == torch.float32
                and not value.requires_grad and (value.is_contiguous()
                    or allow_channels_last and value.is_contiguous(memory_format=torch.channels_last))
                and all(type(n) is int and n > 0 for n in value.shape)):
            return value
        raise ValueError('Spatial lowering needs dense, static, frozen CPU FP32 metadata')

    aten = torch.ops.aten
    graph = exported.graph
    changes = []
    for node in list(graph.nodes):
        if node.op != 'call_function' or node.target not in (
                aten.conv2d.default, aten.conv_transpose2d.input, aten.convolution.default):
            continue
        transposed = node.target == aten.conv_transpose2d.input or (
            node.target == aten.convolution.default and len(node.args) == 9 and node.args[6] is True)
        try:
            operands, attrs = _transpose_request(node) if transposed else conv2d_request(node)
            values = [dense(operands[0], allow_channels_last=True), *(dense(arg) for arg in operands[1:])]
            result = dense(node, allow_channels_last=True)
            x, weight = operands[:2]
            bias = operands[2] if len(operands) == 3 else None
            b, channels, height, width = values[0].shape
            wt0, wt1, kh, kw = values[1].shape
            sh, sw = _static_pair(attrs['stride'])
            ph, pw = _static_pair(attrs['padding'])
            if (type(attrs['groups']) is not int or attrs['groups'] != 1
                    or _static_pair(attrs['dilation']) != (1, 1) or min(sh, sw) <= 0
                    or min(ph, pw) < 0 or b != 1 or kh * kw > 49):
                continue
            if transposed:
                if (wt0 != channels or (sh, sw) != (kh, kw) or ph or pw):
                    continue
                outputs, oh, ow = wt1, height * kh, width * kw
            else:
                if wt1 != channels:
                    continue
                outputs = wt0
                oh, ow = (height + 2 * ph - kh) // sh + 1, (width + 2 * pw - kw) // sw + 1
                specs = [{'shape': list(v.shape), 'dtype': 'float32', 'stride': list(v.stride())}
                         for v in values]
                if result.is_contiguous():
                    try:
                        dims, _ = conv2d_geometry(specs, attrs)
                        fp32_patch_tiles(dims, bias=bias is not None)
                    except ValueError:
                        pass
                    else:
                        continue
            if (min(oh, ow) <= 0 or tuple(result.shape) != (b, outputs, oh, ow)
                    or (bias is not None and tuple(values[2].shape) != (outputs,))):
                continue
        except (TypeError, ValueError):
            continue

        # Keep each patch/pixel pack small, even though the complete image may
        # exceed a single kernel's intermediate budget. Keep total I/O bounded.
        largest_value = max(value.numel() * value.element_size() for value in (*values, result))
        bytes_per_row = 4 * (width * (channels + outputs * kh * kw) if transposed else
                             (ow * (channels * kh * kw + outputs) + sh * (width + 2 * pw) * channels))
        if largest_value > 128 << 20 or bytes_per_row > 8 << 20:
            continue
        row_count = height if transposed else oh
        strip_rows = min(row_count, (8 << 20) // bytes_per_row)
        if (row_count + strip_rows - 1) // strip_rows > 256:
            continue

        inserted = []

        def emit(op, *args, **kwargs):
            metadata = op(*map_arg(args, lambda arg: arg.meta['val']), **kwargs)
            new = graph.call_function(op, args, kwargs)
            new.meta = {key: value for key, value in node.meta.items() if key not in ('val', 'tensor_meta')}
            new.meta['val'] = metadata
            inserted.append(new)
            return new

        def pack(value):
            if value.meta['val'].is_contiguous():
                return value
            return emit(aten.clone.default, value, memory_format=torch.contiguous_format)

        def crop(value, dim, begin, end, step=1):
            if begin == 0 and end == value.meta['val'].shape[dim] and step == 1:
                return value
            return emit(aten.slice.Tensor, value, dim, begin, end, step)

        def permute(value, order):
            return emit(aten.permute.default, value, order)

        try:
            with graph.inserting_before(node):
                features = channels * kh * kw
                image = pack(permute(x, [0, 2, 3, 1])) if transposed else pack(x)
                if transposed:
                    filters = emit(aten.view.default, pack(permute(weight, [2, 3, 1, 0])),
                                   [outputs * kh * kw, channels])
                else:
                    filters = emit(aten.view.default, weight, [outputs, features])
                strips = []
                for top in range(0, row_count, strip_rows):
                    rows = min(strip_rows, row_count - top)
                    if transposed:
                        pixels = pack(crop(image, 1, top, top + rows))
                        pixels = emit(aten.view.default, pixels, [rows * width, channels])
                        y = emit(aten.linear.default, pixels, filters)
                        y = emit(aten.view.default, y, [rows, width, kh, kw * outputs])
                        y = pack(permute(y, [0, 2, 1, 3]))
                        y = emit(aten.view.default, y, [rows * kh * ow, outputs])
                        if bias is not None:
                            y = emit(aten.add.Tensor, y, bias)
                    else:
                        start = top * sh - ph
                        end = start + (rows - 1) * sh + kh
                        clipped_start, clipped_end = max(0, start), min(height, end)
                        if clipped_start >= clipped_end:
                            raise ValueError('A strip must touch at least one input row')
                        strip = pack(crop(image, 2, clipped_start, clipped_end))
                        pad = [pw, pw, clipped_start - start, end - clipped_end]
                        if any(pad):
                            strip = emit(aten.constant_pad_nd.default, strip, pad, 0.)
                        taps = []
                        for i in range(kh):
                            for j in range(kw):
                                tap = crop(strip, 2, i, i + (rows - 1) * sh + 1, sh)
                                tap = crop(tap, 3, j, j + (ow - 1) * sw + 1, sw)
                                tap = pack(permute(tap, [0, 2, 3, 1]))
                                taps.append(emit(aten.view.default, tap, [rows * ow, channels]))
                        if len(taps) == 1:
                            patches = taps[0]
                        else:
                            # Fuse the singleton expansion into stack's EDF ABI.
                            patches = emit(aten.stack.default, taps, 2)
                            patches = emit(aten.view.default, patches, [rows * ow, features])
                        y = emit(aten.linear.default, patches, filters, bias)
                    strips.append(y)
                pixels = join_tiles(strips, lambda parts: emit(aten.cat.default, parts, 0))
                pixels = emit(aten.view.default, pixels, [1, oh, ow, outputs])
                replacement = permute(pixels, [0, 3, 1, 2])
                if result.is_contiguous():
                    replacement = pack(replacement)
            value = replacement.meta['val']
            if (value.shape != result.shape or value.dtype != result.dtype
                    or any(size != 1 and a != b for size, a, b in zip(result.shape, value.stride(), result.stride()))):
                raise ValueError('Convolution lowering changes the output tensor contract')
        except (RuntimeError, TypeError, ValueError):
            for intermediate in reversed(inserted):
                graph.erase_node(intermediate)
            continue
        node.target, node.args, node.kwargs = replacement.target, replacement.args, replacement.kwargs
        graph.erase_node(replacement)
        changes.append({'node': node.name, 'transposed': transposed, 'strip_rows': strip_rows,
                        'strips': len(strips), 'output': list(result.shape)})
    if changes:
        graph.lint()
        exported.graph_module.recompile()
    return changes

def convolution_as_matmul(x,weight,bias,stride,padding,dilation,transposed,output_padding,groups):
    import torch
    import torch.nn.functional as F
    if x.ndim!=4 or groups!=1 or transposed or tuple(dilation)!=(1,1) or any(output_padding):
        raise NotImplementedError('spatial route requires ordinary ungrouped 2D convolution')
    n,c,h,w=x.shape;out,channels,kh,kw=weight.shape
    if channels!=c:raise ValueError('convolution channel contract differs')
    oh=(h+2*padding[0]-kh)//stride[0]+1;ow=(w+2*padding[1]-kw)//stride[1]+1
    padded=F.pad(x,(padding[1],padding[1],padding[0],padding[0]))
    columns=[]
    for i in range(kh):
        for j in range(kw):
            tile=padded[:,:,i:i+oh*stride[0]:stride[0],j:j+ow*stride[1]:stride[1]]
            columns.append(tile.permute(0,2,3,1).reshape(n*oh*ow,c))
    packed=torch.cat(columns,dim=1)
    filters=weight.permute(0,2,3,1).reshape(out,-1)
    return F.linear(packed,filters,bias).reshape(n,oh,ow,out).permute(0,3,1,2).contiguous()


def _coarse_dense_specs(values):
    """Canonicalize only inert singleton strides for local TCL geometry checks.

    Keep graph operands, captured metadata, storage offsets and external ABI
    contracts untouched; the SDK remains responsible for internal layout binding.
    """
    import torch
    from .tcl_layout import _dense, _strides
    specs = []
    for value in values:
        if (not isinstance(value, torch.Tensor) or value.layout != torch.strided
                or value.dtype != torch.float32 or value.device.type != 'cpu'
                or value.requires_grad or value.is_conj() or value.is_neg()):
            raise ValueError('Coarse TCL requires frozen dense CPU FP32 metadata')
        shape, stride = tuple(value.shape), tuple(value.stride())
        if (len(shape) != len(stride) or not shape
                or any(type(n) is not int or n <= 0 for n in shape)
                or any(type(s) is not int or s < 0 for s in stride)
                or not _dense(shape, stride)):
            raise ValueError('Coarse TCL requires explicit packing for non-dense operands')
        specs.append({'shape': list(shape), 'stride': list(_strides(shape)), 'dtype': 'float32'})
    return specs


def lower_coarse_spatial_convolutions(exported, inputs, decompositions, *, native_pointwise=True):
    """Experimental embedding of FP32 spatial TCL, without per-op EDFs.

    The caller still submits the complete graph to the SDK. Unsupported contracts
    fail admission; grouped/depthwise native 1x1 convolutions, ordinary native
    1x1 convolutions with power-of-two output widths, and other operators stay intact.
    Qualification is per geometry; this is not a default export path.
    """
    import operator
    from hashlib import sha256
    import torch
    import furiosa.torch as sdk
    from .tcl_conv2d import (conv2d_request, conv2d_geometry, build_conv2d,
                             coarse_output_channel_tiles, dyadic_channel_blocks)

    module = exported.module()
    changes = []
    for node in list(module.graph.nodes):
        if node.op != 'call_function' or node.target not in (
                torch.ops.aten.convolution.default, torch.ops.aten.conv2d.default):
            continue
        operands, attrs = conv2d_request(node)
        values = [arg.meta.get('val') for arg in operands]
        if any(not isinstance(v, torch.Tensor) or v.dtype != torch.float32 for v in values):
            continue
        if native_pointwise and tuple(values[1].shape[-2:]) == (1, 1):
            channels = values[1].shape[0]
            if attrs['groups'] != 1 or (type(channels) is int and channels > 0 and (channels & (channels-1)) == 0):
                continue
        try:
            specs = _coarse_dense_specs(values)
            dims, _ = conv2d_geometry(specs, attrs)
            tiles = coarse_output_channel_tiles(dims)
        except ValueError as error:
            metadata = [{'shape': list(v.shape), 'stride': list(v.stride())} for v in values]
            raise ValueError(f'{node.name}: {error}; operands={metadata}; attributes={attrs}') from error
        blocks = [(0, dims['K'])] if 'Groups' in dims else dyadic_channel_blocks(dims['K'])
        roots, outputs, bias_groups = [], [], []
        with module.graph.inserting_before(node):
            for block_start, block_end in blocks:
                group_tiles = [(start, end) for start, end in tiles if block_start <= start and end <= block_end]
                joined_bias = len(group_tiles) > 1 and len(operands) == 3
                group_outputs = []
                for start, end in group_tiles:
                    source = build_conv2d(dims | {'K': end-start}, bias=len(operands) == 3 and not joined_bias,
                                          dtype='float32', coarse=True)
                    name = f'_fury_coarse_conv_{len(changes)}_{len(roots)}'
                    if hasattr(module, name):
                        raise ValueError('coarse TCL module name conflict')
                    module.add_module(name, sdk.TclModule(source))
                    args = list(operands[:2] if joined_bias else operands)
                    if len(tiles) > 1:
                        for i in range(1, len(args)):
                            part = module.graph.call_function(torch.ops.aten.slice.Tensor, (args[i], 0, start, end))
                            part.meta = dict(args[i].meta)
                            part.meta['val'] = torch.ops.aten.slice.Tensor(args[i].meta['val'], 0, start, end)
                            args[i] = part
                    packed = module.graph.call_module(name, tuple(args))
                    result = module.graph.call_function(operator.getitem, (packed, 0))
                    group_outputs.append(result)
                    roots.append({'module': name, 'tcl_sha256': sha256(source.encode()).hexdigest()})
                group = (group_outputs[0] if len(group_outputs) == 1 else
                         module.graph.call_function(torch.ops.aten.cat.default, (group_outputs, 1)))
                if joined_bias:
                    # Bias each logical block after its FP32 tile projections.
                    bias = operands[2]
                    if (block_start, block_end) != (0, dims['K']):
                        bias = module.graph.call_function(torch.ops.aten.slice.Tensor, (bias, 0, block_start, block_end))
                        bias.meta['val'] = torch.ops.aten.slice.Tensor(operands[2].meta['val'], 0, block_start, block_end)
                    shape = [1, block_end-block_start, 1, 1]
                    view = module.graph.call_function(torch.ops.aten.view.default, (bias, shape))
                    view.meta['val'] = torch.ops.aten.view.default(bias.meta['val'], shape)
                    group = module.graph.call_function(torch.ops.aten.add.Tensor, (group, view))
                outputs.append(group)
                bias_groups.append({'range': [block_start, block_end],
                                    'placement': 'after_channel_concat' if joined_bias else ('inside_tcl' if len(operands) == 3 else 'none')})
            out = (outputs[0] if len(outputs) == 1 else
                   module.graph.call_function(torch.ops.aten.cat.default, (outputs, 1)))
            out.meta = dict(node.meta)
        node.replace_all_uses_with(out)
        module.graph.erase_node(node)
        changes.append({'node': node.name, 'route': 'experimental_coarse_fp32_tcl',
                        'tcl_roots': roots, 'output_channel_tiles': tiles,
                        'bias_groups': bias_groups,
                        'bias_placement': bias_groups[0]['placement'] if len(bias_groups) == 1 else 'grouped',
                        'output_shape': [dims[k] for k in ('B', 'K', 'U', 'V')]})
    if not changes:
        return exported, changes
    module.graph.lint()
    module.recompile()
    return torch.export.export(module, tuple(inputs), strict=False).run_decompositions(decompositions), changes


def max_pool_values(x,kernel,stride,padding,dilation,ceil_mode):
    """Diagnostic candidate only: SDK 2026.4 rejects its nonzero padding."""
    import torch
    import torch.nn.functional as F
    if ceil_mode or tuple(dilation)!=(1,1):raise NotImplementedError('pool route requires floor mode and dilation1')
    stride=stride or kernel
    h=(x.shape[-2]+2*padding[0]-kernel[0])//stride[0]+1
    w=(x.shape[-1]+2*padding[1]-kernel[1])//stride[1]+1
    padded=F.pad(x,(padding[1],padding[1],padding[0],padding[0]),value=float('-inf'))
    result=None
    for i in range(kernel[0]):
        for j in range(kernel[1]):
            tile=padded[:,:,i:i+h*stride[0]:stride[0],j:j+w*stride[1]:stride[1]]
            result=tile if result is None else torch.maximum(result,tile)
    return result.contiguous()


def lower_spatial_convolutions(exported,inputs,decompositions):
    """Re-export only eligible Conv2d nodes; leave all other operations unchanged."""
    import torch
    module=exported.module();count=0
    for node in module.graph.nodes:
        if node.op!='call_function' or node.target!=torch.ops.aten.convolution.default:continue
        x,weight,bias,stride,padding,dilation,transposed,output_padding,groups=node.args
        value=x.meta.get('val')
        if (value is not None and value.ndim==4 and groups==1 and not transposed
                and tuple(dilation)==(1,1) and not any(output_padding)):
            node.target=convolution_as_matmul;count+=1
    if not count:raise NotImplementedError('no eligible static Conv2d graph')
    module.graph.lint();module.recompile()
    return torch.export.export(module,tuple(inputs),strict=False).run_decompositions(decompositions),count


def lower_large_pointwise_convolutions(exported):
    """Split 1x1 convolutions over the patch-packing budget into row strips.

    A 1x1, stride-1, unpadded convolution reads one pixel per output pixel, so
    slicing rows, convolving and concatenating rows is exact for any dtype.
    """
    import torch
    from torch.fx.node import map_arg

    from .tcl_conv2d import conv2d_geometry, conv2d_request
    from .tcl_layout import _strides

    aten, graph, changes = torch.ops.aten, exported.graph, []
    for node in list(graph.nodes):
        if node.op != 'call_function' or node.target != aten.conv2d.default:
            continue
        try:
            operands, attrs = conv2d_request(node)
        except ValueError:
            continue
        values = [o.meta.get('val') for o in operands]
        if (not all(isinstance(v, torch.Tensor) for v in values) or values[0].ndim != 4
                or tuple(values[1].shape[2:]) != (1, 1) or list(attrs['stride']) != [1, 1]
                or list(attrs['padding']) != [0, 0] or attrs['groups'] != 1
                or any(type(n) is not int for v in values for n in v.shape)):
            continue
        b, c, h, w = values[0].shape

        def fits(rows):
            shapes = [(b, c, rows, w), *(tuple(v.shape) for v in values[1:])]
            try:
                conv2d_geometry([{'shape': list(s), 'stride': list(_strides(s)), 'dtype': str(values[0].dtype).removeprefix('torch.')}
                                 for s in shapes], attrs)
                return True
            except ValueError:
                return False
        if fits(h):
            continue
        rows = max((r for r in range(1, h) if fits(r)), default=0)
        if not rows:
            continue

        def emit(op, *args):
            result = graph.call_function(op, args)
            result.meta = {k: v for k, v in node.meta.items() if k not in ('val', 'tensor_meta')}
            result.meta['val'] = op(*map_arg(args, lambda operand: operand.meta['val']))
            return result
        sizes = [min(rows, h - start) for start in range(0, h, rows)]
        with graph.inserting_before(node):
            parts, start = [], 0
            for size in sizes:
                strip = emit(aten.slice.Tensor, operands[0], 2, start, start + size)
                parts.append(emit(aten.conv2d.default, strip, *operands[1:]))
                start += size
            out = emit(aten.cat.default, parts, 2)
        _replace_node(exported, node, out)
        changes.append({'node': node.name, 'rows': sizes})
    if changes:
        graph.lint()
        exported.graph_module.recompile()
    return changes


def _emitter(graph, node, inserted):
    from torch.fx.node import map_arg

    def emit(op, *args, **kwargs):
        val = op(*map_arg(args, lambda n: n.meta['val']), **kwargs)
        new = graph.call_function(op, args, kwargs)
        new.meta = {k: v for k, v in node.meta.items() if k not in ('val', 'tensor_meta')}
        new.meta['val'] = val
        inserted.append(new)
        return new
    return emit


def _bf16_patch_transpose(graph, node):
    """A transposed convolution whose kernel equals its stride (no overlap) is one BF16 matmul.

    y[k, i*s+u, j*t+v] = sum_c x[c, i, j] w[c, k, u, v] + b[k]: the DPE computes
    [K*s*t, C] @ [C, H*W] with FP32 accumulation, then a permutation interleaves
    the taps into the output pixels.
    """
    import torch
    from .batched_matmul import build_batched_matmul
    from .tcl_layout import _strides
    aten = torch.ops.aten
    try:
        operands, attrs = _transpose_request(node)
        stride, padding, dilation = (_static_pair(attrs[key]) for key in ('stride', 'padding', 'dilation'))
    except ValueError:
        return None
    x, weight = operands[:2]
    xv, wv = x.meta['val'], weight.meta['val']
    if (attrs['groups'] != 1 or padding != (0, 0) or dilation != (1, 1) or xv.ndim != 4 or xv.shape[0] != 1
            or tuple(wv.shape[2:]) != stride or wv.shape[0] != xv.shape[1]):
        return None
    _, c, h, w = xv.shape
    k, s, t = wv.shape[1], *stride
    specs = [{'shape': list(shape), 'stride': list(_strides(shape)), 'dtype': 'bfloat16'}
             for shape in ((1, 1, k * s * t, c), (1, 1, c, h * w))]
    try:
        build_batched_matmul(specs)
    except ValueError:
        return None
    inserted = []
    emit = _emitter(graph, node, inserted)
    taps = emit(aten.clone.default, emit(aten.permute.default, weight, [1, 2, 3, 0]),
                memory_format=torch.contiguous_format)  # [K, s, t, C], folded at load
    taps = emit(aten.view.default, taps, [1, 1, k * s * t, c])
    pixels = emit(aten.view.default, x if xv.is_contiguous() else emit(
        aten.clone.default, x, memory_format=torch.contiguous_format), [1, 1, c, h * w])
    product = emit(aten.view.default, emit(aten.matmul.default, taps, pixels), [k, s, t, h, w])
    image = emit(aten.clone.default, emit(aten.permute.default, product, [0, 3, 1, 4, 2]),
                 memory_format=torch.contiguous_format)  # [K, H, s, W, t]
    out = emit(aten.view.default, image, [1, k, h * s, w * t])
    if len(operands) == 3:
        out = emit(aten.add.Tensor, out, emit(aten.view.default, operands[2], [1, k, 1, 1]))
    if out.meta['val'].shape != node.meta['val'].shape:
        for new in reversed(inserted):
            graph.erase_node(new)
        return None
    return out, {'matmul': [k * s * t, c, h * w]}


def _bf16_row_strips(graph, node):
    """Split a BF16 convolution over the patch-packing budget into output-row strips.

    Each strip reads its rows plus the filter halo from the explicitly padded
    input, so every output pixel is the same dot product as the whole convolution.
    """
    import torch
    from .concat_rules import join_tiles
    from .tcl_conv2d import conv2d_geometry, conv2d_request
    from .tcl_layout import _strides
    aten = torch.ops.aten
    try:
        operands, attrs = conv2d_request(node)
    except ValueError:
        return None
    x = operands[0]
    xv, wv = x.meta['val'], operands[1].meta['val']
    (ph, pw), (sh, _) = attrs['padding'], attrs['stride']
    kh = wv.shape[2]
    b, c, h, w = xv.shape
    hp = h + 2 * ph
    rows_out = (hp - kh) // sh + 1

    def spec(shape):
        return {'shape': list(shape), 'stride': list(_strides(shape)), 'dtype': 'bfloat16'}

    def fits(rows):
        shape = (b, c, (rows - 1) * sh + kh, w + 2 * pw)
        try:
            conv2d_geometry([spec(shape)] + [spec(o.meta['val'].shape) for o in operands[1:]],
                            attrs | {'padding': [0, 0]})
            return True
        except ValueError:
            return False

    rows = next((r for r in range(rows_out - 1, 0, -1) if fits(r)), None)
    if rows is None:
        return None
    count = -(-rows_out // rows)
    rows = -(-rows_out // count)  # equal strips; the last one may be shorter
    inserted = []
    emit = _emitter(graph, node, inserted)
    padded = emit(aten.constant_pad_nd.default, x, [pw, pw, ph, ph], 0.0) if (ph or pw) else x
    bias = operands[2] if len(operands) == 3 else None
    strips = []
    for start in range(0, rows_out, rows):
        stop = min(rows_out, start + rows)
        piece = emit(aten.clone.default, emit(aten.slice.Tensor, padded, 2, start * sh, (stop - 1) * sh + kh),
                     memory_format=torch.contiguous_format)
        strips.append(emit(aten.conv2d.default, piece, operands[1], bias, attrs['stride'], [0, 0],
                           attrs['dilation'], attrs['groups']))
    out = join_tiles(strips, lambda chunk: emit(aten.cat.default, chunk, 2))
    if out.meta['val'].shape != node.meta['val'].shape:
        for new in reversed(inserted):
            graph.erase_node(new)
        return None
    return out, {'strips': len(strips), 'strip_rows': rows}


def widen_unrouted_bf16_convolutions(exported):
    """Run BF16 convolutions with no BF16 route through the FP32 spatial lowering.

    Transposed convolutions have no BF16 rule, and ordinary BF16 convolutions
    over the patch-packing budget cannot be packed. Widening is exact for the
    operands; the FP32 result is rounded back to BF16 once.
    """
    import torch
    from torch.fx.node import map_arg

    from .tcl_conv2d import conv2d_geometry, conv2d_request
    from .tcl_layout import _strides

    import os
    aten, graph, changes = torch.ops.aten, exported.graph, []
    for node in list(graph.nodes):
        if node.op != 'call_function' or node.target not in (aten.conv2d.default, aten.conv_transpose2d.input):
            continue
        result = node.meta.get('val')
        tensors = [a for a in node.args if isinstance(a, torch.fx.Node)]
        vals = [a.meta.get('val') for a in tensors]
        if (not isinstance(result, torch.Tensor) or result.dtype != torch.bfloat16
                or not all(isinstance(v, torch.Tensor) and v.dtype == torch.bfloat16 for v in vals)
                or any(isinstance(v, torch.fx.Node) for v in node.kwargs.values())):
            continue
        if node.target == aten.conv2d.default:
            try:
                operands, attrs = conv2d_request(node)
                shapes = [tuple(o.meta['val'].shape) for o in operands]
                conv2d_geometry([{'shape': list(s), 'stride': list(_strides(s)), 'dtype': 'bfloat16'} for s in shapes], attrs)
                continue  # BF16 rule applies
            except ValueError as error:
                if 'exceeds 128 MiB' not in str(error):
                    continue

        def emit(op, args, kwargs, val):
            new = graph.call_function(op, args, kwargs)
            new.meta = {k: v for k, v in node.meta.items() if k not in ('val', 'tensor_meta')}
            new.meta['val'] = val
            return new
        bf16 = None
        if os.environ.get('FURYNO5_BF16_CONV', '1') != '0':
            with graph.inserting_before(node):
                bf16 = (_bf16_patch_transpose(graph, node) if node.target == aten.conv_transpose2d.input
                        else _bf16_row_strips(graph, node))
        if bf16 is not None:
            _replace_node(exported, node, bf16[0])
            changes.append({'node': node.name, 'bf16': str(node.target), **bf16[1]})
            continue
        with graph.inserting_before(node):
            wide = {a: emit(aten._to_copy.default, (a,), {'dtype': torch.float32}, a.meta['val'].to(torch.float32))
                    for a in tensors}
            args = map_arg(node.args, lambda a: wide[a])
            conv = emit(node.target, args, dict(node.kwargs),
                        node.target(*map_arg(args, lambda a: a.meta['val']), **node.kwargs))
            out = emit(aten._to_copy.default, (conv,), {'dtype': torch.bfloat16}, result)
        _replace_node(exported, node, out)
        changes.append({'node': node.name, 'widened': str(node.target)})
    if changes:
        graph.lint()
        exported.graph_module.recompile()
    return changes


def split_narrow_bf16_conv_padding(exported):
    """Pad narrow BF16 convolution inputs in their own kernel.

    With fewer than 64 BF16 channels (128-byte rows), the SDK rejects a padded
    convolution's patch gather ("Inconsistent tensor group offsets"); the same
    convolution without padding compiles. Constant padding first is exact.
    """
    import torch
    from torch.fx.node import map_arg

    from .tcl_conv2d import conv2d_request

    aten, graph, changes = torch.ops.aten, exported.graph, []
    for node in list(graph.nodes):
        if node.op != 'call_function' or node.target != aten.conv2d.default or node.kwargs:
            continue
        try:
            operands, attrs = conv2d_request(node)
        except ValueError:
            continue
        x = operands[0].meta.get('val')
        ph, pw = attrs['padding']
        if (not isinstance(x, torch.Tensor) or x.dtype != torch.bfloat16 or x.ndim != 4
                or x.shape[1] >= 64 or not (ph or pw) or len(node.args) < 5):
            continue
        with graph.inserting_before(node):
            pad = graph.call_function(aten.constant_pad_nd.default, (node.args[0], [pw, pw, ph, ph], 0.0))
            pad.meta = {k: v for k, v in node.meta.items() if k not in ('val', 'tensor_meta')}
            pad.meta['val'] = aten.constant_pad_nd.default(x, [pw, pw, ph, ph], 0.0)
        args = list(node.args)
        args[0], args[4] = pad, [0, 0]
        node.args = tuple(args)
        changes.append({'node': node.name, 'channels': x.shape[1], 'padding': [ph, pw]})
    if changes:
        graph.lint()
        exported.graph_module.recompile()
    return changes
