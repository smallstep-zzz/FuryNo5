"""Generate integer and floating vector operations without changing tensor geometry."""


def _emitter(axes):
    shape = '[' + ', '.join(axes) + ']'
    lines = []

    def transform(name, typ, src):
        lines.append(f'    {name}: {shape}/{typ} = transmute({src})')
        return name

    def op(name, typ, reads, expr=None):
        tag = f'{shape}/{typ}'
        lines.append(f'    {name}: {tag} = tk.Elementwise(')
        lines.extend(f'        %{i} = read({src})' for i, src in enumerate(reads))
        if expr is not None:
            lines.append(f'        %{len(reads)} = ve.exec({expr})')
        lines.extend([f'        write.to({tag})', '    )'])
        return name

    return lines, transform, op


def rounding_body(operation, value, axes, dtype):
    """Round FP32 or BF16 to an integer-valued float with the original IEEE sign."""
    lines, transform, op = _emitter(axes)
    width = 32 if dtype == 'f32' else 16
    word = f'i{width}'
    bits = transform('raw', word, value)
    if width == 16:
        bits = op('wide_bits', 'i32', [bits], '%0 << i16')
    magnitude = op('magnitude', 'i32', [bits], '%0 &_i i2147483647')
    sign = op('signbit', 'i32', [bits], '%0 &_i i-2147483648')
    positive = transform('positive', 'f32', magnitude)
    translated = op('translated', 'f32', [positive], '%0 + f8388608.0')
    nearest = op('nearest', 'f32', [translated], '%0 - f8388608.0')
    result = nearest
    if operation != 'round':
        nearest_bits = transform('nearest_bits', 'i32', nearest)
        difference = op('difference', 'i32', [nearest_bits, magnitude], '%0 -_fxp %1')
        smaller = op('smaller', 'f32', [nearest], '%0 - f1.0')
        lower = op('lower', 'f32', [difference, smaller, nearest], 'if %0 > i0 { %1 } else { %2 }')
        result = lower
        if operation != 'trunc':
            larger = op('larger', 'f32', [nearest], '%0 + f1.0')
            upper = op('upper', 'f32', [difference, larger, nearest], 'if %0 < i0 { %1 } else { %2 }')
            if operation == 'floor':
                upper, lower = lower, upper
            result = op('directed', 'f32', [sign, lower, upper], 'if %0 < i0 { %1 } else { %2 }')
    rounded = transform('rounded', 'i32', result)
    # 2**23 and larger are already integral. This also preserves infinities and NaNs.
    chosen = op('unchanged_large', 'i32', [magnitude, rounded],
                'if %0 > i1258291199 { %0 } else { %1 }')
    signed = op('signed', 'i32', [chosen, sign], '%0 |_i %1')
    if width == 16:
        signed = op('narrow_bits', 'i16', [signed], '%0 >> i16')
    result = transform('rounded_result', dtype, signed)
    return lines, result


def logarithm_body(operation, value, axes, dtype):
    """Supply the VE log with a positive normal value and restore IEEE boundaries."""
    lines, transform, op = _emitter(axes)
    raw = transform('lograw', 'i16' if dtype == 'bf16' else 'i32', value)
    if dtype == 'bf16':
        raw = op('logwide', 'i32', [raw], '%0 << i16')
    absolute = op('logabs', 'i32', [raw], '%0 &_i i2147483647')
    positive = transform('lognormals', 'f32', absolute)
    subnormal = op('logscaled', 'f32', [absolute], '%0 to_f31')
    selected = op('logselected', 'f32', [absolute, positive, subnormal],
                  'if %0 < i8388608 { %2 } else { %1 }')
    native = op('lognative', 'f32', [selected], 'log %0')
    corrected = op('logsubnormal', 'f32', [native], '%0 - f103.27892990343184')
    result = op('lognatural', 'f32', [absolute, native, corrected],
                'if %0 < i8388608 { %2 } else { %1 }')
    if operation != 'log':
        scale = {'log2': 1.4426950408889634, 'log10': 0.4342944819032518}[operation]
        result = op('logscaled_base','f32', [result], f'%0 * f{scale!r}')
    words = transform('logwords', 'i32', result)
    words = op('logpos', 'i32', [absolute, words], 'if %0 == i2139095040 { %0 } else { %1 }')
    words = op('lognegative', 'i32', [raw, words], 'if %0 < i0 { i2143289344 } else { %1 }')
    words = op('logzero', 'i32', [absolute, words], 'if %0 == i0 { i-8388608 } else { %1 }')
    words = op('logieee', 'i32', [absolute, raw, words],
               'if %0 > i2139095040 { %1 } else { %2 }')
    result = transform('logresult', 'f32', words)
    if dtype == 'bf16':
        result = op('logbf16','bf16',[result])
    return lines, result


def near_one_body(operation, value, axes, dtype):
    """Compute exp(x)-1 and log(1+x) with a stable small-argument branch."""
    lines, transform, op = _emitter(axes)
    raw = transform('near_bits', 'i16' if dtype == 'bf16' else 'i32', value)
    wide_bits = op('near_wide_bits', 'i32', [raw], '%0 << i16') if dtype == 'bf16' else raw
    x = transform('near_input', 'f32', wide_bits) if dtype == 'bf16' else value
    magnitude = op('near_abs', 'i32', [wide_bits], '%0 &_i i2147483647')

    if operation == 'expm1':
        from math import factorial
        approximate = op('exp_1', 'f32', [x], 'exp %0')
        ordinary = op('exp_difference', 'f32', [approximate], '%0 - f1.0')
        # Degree-eight Taylor at the origin, used only for |x| < 0.25.
        tail = None
        for degree in range(8, 1, -1):
            prefix = f'exp_poly_{degree}'
            if tail is None:
                tail = op(prefix, 'f32', [x], f'%0 * f{1/factorial(degree)!r}')
            else:
                added = op(prefix+'a', 'f32', [tail], f'%0 + f{1/factorial(degree)!r}')
                tail = op(prefix, 'f32', [x, added], '%0 * %1')
        scale = op('exp_scale', 'f32', [tail], '%0 + f1.0')
        local = op('exp_local', 'f32', [x, scale], '%0 * %1')
        value = op('exp_choice', 'f32', [magnitude, local, ordinary],
                   'if %0 < i1048576000 { %1 } else { %2 }')
        bits = transform('exp_words', 'i32', value)
        bits = op('exp_neg_inf', 'i32', [wide_bits, bits],
                  'if %0 == i-8388608 { i-1082130432 } else { %1 }')
    else:
        shifted = op('log1p_shifted', 'f32', [x], '%0 + f1.0')
        logarithm, ordinary = logarithm_body('log', shifted, axes, 'f32')
        lines.extend(logarithm)
        delta = op('log1p_delta', 'f32', [shifted], '%0 - f1.0')
        lost = op('log1p_lost', 'f32', [x, delta], '%0 - %1')
        correction = op('log1p_correction', 'f32', [lost, shifted], '%0 / %1')
        total = op('log1p_total', 'f32', [ordinary, correction], '%0 + %1')
        value = op('log1p_choice', 'f32', [wide_bits, ordinary, total],
                   'if %0 == i-1082130432 { %1 } else { %2 }')
        bits = transform('log1p_words', 'i32', value)

    # Preserve both signs of zero, subnormals and IEEE specials without VE comparisons.
    bits = op('near_tiny', 'i32', [magnitude, wide_bits, bits],
              'if %0 < i864026624 { %1 } else { %2 }')
    if operation == 'log1p':
        bits = op('log1p_posinf', 'i32', [wide_bits,bits], 'if %0 == i2139095040 { %0 } else { %1 }')
    else:
        bits = op('exp_posinf', 'i32', [wide_bits,bits], 'if %0 == i2139095040 { %0 } else { %1 }')
    bits = op('near_nan', 'i32', [magnitude, wide_bits, bits],
              'if %0 > i2139095040 { %1 } else { %2 }')
    result = transform('near_result', 'f32', bits)
    if dtype == 'bf16':
        rounded = op('near_bf16', 'bf16', [result])
        words = transform('near_bf16_words', 'i16', rounded)
        selected = op('near_bf16_tiny', 'i16', [magnitude,raw,words],
                      'if %0 < i864026624 { %1 } else { %2 }')
        result = transform('near_bf16_result','bf16',selected)
    return lines, result
