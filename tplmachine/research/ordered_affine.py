"""Opt-in FP32 affine reference for a measured CPU panel order."""
from pathlib import Path


def ordered_affine(x, weight, bias, panel_width, fma):
    """Accumulate equal-length panels together and merge their dots in order."""
    rows, features = x.shape
    columns = weight.shape[0]
    if (tuple(weight.shape) != (columns, features) or bias.shape != (columns,)
            or not 1 <= panel_width <= features):
        raise ValueError('invalid ordered affine geometry')

    def dots(left, right, count, width):
        steps_left = left.reshape(rows, count, width).permute(2, 1, 0).contiguous()
        steps_right = right.reshape(columns, count, width).permute(2, 1, 0).contiguous()
        total = left.new_zeros((count, rows, columns))
        for step, (lhs, rhs) in enumerate(zip(steps_left.unbind(), steps_right.unbind())):
            total = fma(f'{width}::{step}', lhs.unsqueeze(-1), rhs.unsqueeze(-2), total)
        return total.unbind()

    count, tail = divmod(features, panel_width)
    boundary = count * panel_width
    parts = dots(x[:, :boundary], weight[:, :boundary], count, panel_width)
    if tail:
        parts += dots(x[:, boundary:], weight[:, boundary:], 1, tail)
    value = parts[0] + bias
    for part in parts[1:]:
        value = value + part
    return value


def compile_ordered_affine_fmas(rows, features, columns, panel_width, *, artifact_root):
    from ..accurate_layer_norm import precision_probe_source
    from ..tcl_compiler import compile_source
    from .ordered_layer_norm import signature

    if (not all(type(size) is int and size > 0 for size in (rows, features, columns, panel_width))
            or panel_width > features or rows*columns < 32):
        raise ValueError('invalid ordered affine FMA geometry')
    count, tail = divmod(features, panel_width)
    lengths = {rows*columns*count}
    if tail:
        lengths.add(rows*columns)
    if max(lengths)*4 > 64 << 20:
        raise ValueError('ordered affine FMA tile exceeds 64 MiB')
    result = {}
    for size in sorted(lengths):
        inputs = [signature(f'p{i}', size, kind='user_input', user_index=i) for i in range(3)]
        contract = compile_source(precision_probe_source('compensated_odd', size),
                                  {'inputs': inputs, 'outputs': [signature('y', size)],
                                   'source_identity': {'kind': 'research-ordered-affine-fma'}},
                                  artifact_root=artifact_root).contract
        result[size] = contract['edf_path']
    return result


def load_ordered_affine_fmas(paths, device):
    import furiosa.torch as sdk
    import torch
    from furiosa.torch.profiler import RecordFunction

    if sdk.config.get_cpu_fallback():
        raise ValueError('ordered affine requires CPU fallback disabled')
    kernels = {
        size: sdk.Runnable(sdk.ir.Runnable.from_serialized_edf(Path(path).read_bytes())).to(device)
        for size, path in paths.items()
    }

    def fma(site, left, right, total):
        with RecordFunction('ordered_affine::fma::' + site, propagate=True):
            values = torch.broadcast_tensors(left, right, total)
            packed = tuple(value.contiguous().view(-1) for value in values)
            output, = kernels[total.numel()](*packed)
            return output.view(total.shape)

    return fma
