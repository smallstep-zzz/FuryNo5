"""Public FP32 confidence features from finite softmax probabilities.

Each input row contains probabilities in [0, 1], with masking already applied.
Keep is used for the number of choices, and any nonzero int32 value counts.
The output columns are top probability, top-two gap, normalized entropy, and
the clamped number of choices divided by 255. A singleton has second value zero.
"""

from .tcl_layout import _strides


def _shape(specs):
    if len(specs) != 2:
        raise ValueError('confidence features require probabilities and a keep tensor')
    shape = tuple(specs[0]['shape'])
    if (len(shape) != 2 or any(type(n) is not int or n < 1 for n in shape)
            or shape[1] > 4096 or shape[0] * (shape[1] * 32 + 32) > 128 << 20):
        raise ValueError('confidence features require bounded positive static rank-two inputs')
    for spec, dtype in zip(specs, ('float32', 'int32')):
        strides = tuple(spec['stride'])
        if (tuple(spec['shape']) != shape or spec['dtype'] != dtype or len(strides) != 2
                or any(type(s) is not int or s < 0 or n != 1 and s != dense
                       for n, s, dense in zip(shape, strides, _strides(shape)))):
            raise ValueError('confidence inputs must be matching dense FP32 probabilities and int32 keep')
    return shape


def build_confidence_features(specs):
    """Generate one public TCL kernel specialized to the static tensor ABI."""
    rows, choices = _shape(specs)
    source = f'''def confidence_features<B={rows}, C={choices}, One=1, F=4>(
    probabilities: [B, C]/f32,
    keep: [B, C]/i32,
    One: Axis, F: Axis
) -> [B, F]/f32:
    assert B == {rows}
    assert C == {choices}
    assert One == 1
    assert F == 4
    top: [B]/f32 = tk.ReduceByVe(
        %0 = read(probabilities)
        %1 = ve.exec(max_f t[C] %0)
        write.to([B]/f32)
    )
'''
    if choices == 1:
        source += '    gap: [B]/f32 = reshape(top)\n'
    else:
        # The public VE lowers comparisons to a literal. XOR preserves exact FP32 ties.
        source += '''    probability_bits: [B, C]/i32 = transmute(probabilities)
    top_bits: [B]/i32 = transmute(top)
    top_grid: [B, C]/i32 = tk.TensorOperation(
        %0 = read(top_bits, broadcast_to=[B, C])
        write.to([B, C]/i32)
    )
    difference: [B, C]/i32 = tk.Elementwise(
        %0 = read(probability_bits)
        %1 = read(top_grid)
        %2 = ve.exec(%0 ^_i %1)
        write.to([B, C]/i32)
    )
    lower_bits: [B, C]/i32 = tk.Elementwise(
        %0 = read(probability_bits)
        %1 = read(difference)
        %2 = ve.exec(if %1 == i0 { i0 } else { %0 })
        write.to([B, C]/i32)
    )
    lower_values: [B, C]/f32 = transmute(lower_bits)
    other: [B]/f32 = tk.ReduceByVe(
        %0 = read(lower_values)
        %1 = ve.exec(max_f t[C] %0)
        write.to([B]/f32)
    )
    top_flags: [B, C]/f32 = tk.Elementwise(
        %0 = read(difference)
        %1 = ve.exec(if %0 == i0 { f1.0 } else { f0.0 })
        write.to([B, C]/f32)
    )
    ties: [B]/f32 = tk.ReduceByVe(
        %0 = read(top_flags)
        %1 = ve.exec(+ t[C] %0)
        write.to([B]/f32)
    )
    gap: [B]/f32 = tk.Elementwise(
        %0 = read(top)
        %1 = read(other)
        %2 = read(ties)
        %3 = ve.exec(%0 - %1)
        %4 = ve.exec(if %2 > f1.0 { f0.0 } else { %3 })
        write.to([B]/f32)
    )
'''
    return source + '''    count: [B]/f32 = tk.ReduceByVe(
        %0 = read(keep)
        %1 = ve.exec(if %0 != i0 { f1.0 } else { f0.0 })
        %2 = ve.exec(+ t[C] %1)
        %3 = ve.exec(%2 max_f f2.0)
        write.to([B]/f32)
    )
    negative_entropy: [B]/f32 = tk.ReduceByVe(
        %0 = read(probabilities)
        %1 = ve.exec(%0 max_f f0.000000001)
        %2 = ve.exec(log %1)
        %3 = ve.exec(%0 * %2)
        %4 = ve.exec(+ t[C] %3)
        write.to([B]/f32)
    )
    log_count: [B]/f32 = tk.Elementwise(
        %0 = read(count)
        %1 = ve.exec(log %0)
        write.to([B]/f32)
    )
    entropy: [B]/f32 = tk.Elementwise(
        %0 = read(negative_entropy)
        %1 = read(log_count)
        %2 = ve.exec(%0 / %1)
        %3 = ve.exec(neg_f %2)
        write.to([B]/f32)
    )
    count_feature: [B]/f32 = tk.Elementwise(
        %0 = read(count)
        %1 = ve.exec(%0 / f255.0)
        write.to([B]/f32)
    )
    c0: [B, One]/f32 = reshape(top)
    c1: [B, One]/f32 = reshape(gap)
    c2: [B, One]/f32 = reshape(entropy)
    c3: [B, One]/f32 = reshape(count_feature)
    joined: [B, F]/f32 = concat([c0, c1, c2, c3])
    output: [B, F]/f32 = tk.TensorOperation(
        %0 = read(joined)
        write.to([B, F]/f32)
    )
    return output
'''


def compile_confidence_features(specs, attrs=None, *, artifact_root=None):
    """Compile the public TCL region and return its retained EDF contract."""
    from .tcl_compiler import compile_source

    if attrs is not None and attrs != {}:
        raise ValueError('confidence features take no attributes')
    source = build_confidence_features(specs)
    rows, choices = _shape(specs)
    base = {
        'inputs': [dict(spec, name=f'p{i}', kind='user_input', user_index=i) for i, spec in enumerate(specs)],
        'outputs': [{'name': 'y', 'shape': [rows, 4], 'stride': [4, 1], 'dtype': 'float32'}],
        'source_identity': {'kind': 'public-confidence-features', 'choices': choices,
                            'probabilities': 'finite softmax values in [0, 1]'},
        'tcl_rule': 'fp32_confidence_features_v1',
    }
    return compile_source(source, base, artifact_root=artifact_root).contract
