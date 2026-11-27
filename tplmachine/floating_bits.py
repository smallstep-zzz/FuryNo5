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


HYPERBOLIC = frozenset(('sinh','cosh','asinh','acosh','atanh'))
INVERSE_TRIG = frozenset(('atan','asin','acos','atan2'))


def hyperbolic_body(operation,value,axes,dtype):
    """Evaluate well-conditioned positive arguments, then restore IEEE sign/domain."""
    from math import factorial

    lines,transform,op=_emitter(axes)
    raw=transform('hyper_raw','i16' if dtype=='bf16' else 'i32',value)
    bits=op('hyper_wide','i32',[raw],'%0 << i16') if dtype=='bf16' else raw
    mag=op('hyper_mag','i32',[bits],'%0 &_i i2147483647')
    a=transform('hyper_positive','f32',mag)
    odd=operation not in ('cosh','acosh')
    if operation in ('sinh','cosh'):
        half=op('hyper_half','f32',[a],'%0 * f0.5')
        scale=op('hyper_scale','f32',[half],'exp %0')
        double=op('hyper_double','f32',[scale],'%0 * f0.5')
        upper=op('hyper_upper','f32',[scale,double],'%0 * %1')
        lower=op('hyper_lower','f32',[upper],'f0.25 / %0')
        ordinary=op('hyper_ordinary','f32',[upper,lower],'%0 - %1' if odd else '%0 + %1')
        square=op('hyper_square','f32',[a],'%0 * %0')
        tail=None
        first=1 if odd else 0
        for degree in range(8+first,first-1,-2):
            coefficient=f'f{1/factorial(degree)!r}'
            name=f'hyper_term_{degree}'
            if tail is None:
                tail=op(name,'f32',[square],f'%0 * {coefficient}')
            else:
                total=op(name+'_add','f32',[tail],f'%0 + {coefficient}')
                tail=op(name,'f32',[square,total],'%0 * %1') if degree!=first else total
        local=op('hyper_small','f32',[a,tail],'%0 * %1') if odd else tail
        result=op('hyper_choose','f32',[mag,local,ordinary],'if %0 < i1065353216 { %1 } else { %2 }')
    else:
        if operation=='asinh':
            square=op('hyper_square','f32',[a],'%0 * %0')
            plus=op('hyper_plus','f32',[square],'%0 + f1.0')
            root=op('hyper_root','f32',[plus],'sqrt %0')
            divisor=op('hyper_divisor','f32',[root],'%0 + f1.0')
            fraction=op('hyper_fraction','f32',[square,divisor],'%0 / %1')
            inner=op('hyper_inner','f32',[a,fraction],'%0 + %1')
        elif operation=='acosh':
            lower=op('hyper_lower','f32',[a],'%0 - f1.0')
            upper=op('hyper_upper','f32',[a],'%0 + f1.0')
            square=op('hyper_square','f32',[lower,upper],'%0 * %1')
            root=op('hyper_root','f32',[square],'sqrt %0')
            inner=op('hyper_inner','f32',[lower,root],'%0 + %1')
        else:
            twice=op('hyper_twice','f32',[a],'%0 * f2.0')
            divisor=op('hyper_divisor','f32',[a],'f1.0 - %0')
            inner=op('hyper_inner','f32',[twice,divisor],'%0 / %1')
        instructions,local=near_one_body('log1p',inner,axes,'f32')
        lines.extend(instructions)
        if operation=='atanh':
            result=op('hyper_atanh','f32',[local],'%0 * f0.5')
        else:
            far=op('hyper_far_log','f32',[a],'log %0')
            far=op('hyper_far','f32',[far],'%0 + f0.6931471805599453')
            result=op('hyper_choose','f32',[mag,far,local],'if %0 > i1166016512 { %1 } else { %2 }')

    words=transform('hyper_words','i32',result)
    if operation=='atanh':
        words=op('hyper_pole','i32',[mag,words],'if %0 == i1065353216 { i2139095040 } else { %1 }')
        words=op('hyper_domain','i32',[mag,words],'if %0 > i1065353216 { i2143289344 } else { %1 }')
    else:
        words=op('hyper_infinity','i32',[mag,words],'if %0 == i2139095040 { %0 } else { %1 }')
    if operation=='acosh':
        words=op('hyper_acosh_magnitude','i32',[mag,words],'if %0 < i1065353216 { i2143289344 } else { %1 }')
        words=op('hyper_acosh_sign','i32',[bits,words],'if %0 < i0 { i2143289344 } else { %1 }')
    if odd:
        words=op('hyper_tiny','i32',[mag,words],'if %0 < i864026624 { %0 } else { %1 }')
        sign=op('hyper_sign','i32',[bits],'%0 &_i i-2147483648')
        words=op('hyper_signed','i32',[words,sign],'%0 |_i %1')
    words=op('hyper_nan','i32',[mag,bits,words],'if %0 > i2139095040 { %1 } else { %2 }')
    result=transform('hyper_float','f32',words)
    if dtype=='bf16':
        result=op('hyper_bf16','bf16',[result])
        if odd:
            rounded=transform('hyper_rounded','i16',result)
            selected=op('hyper_bf16_bits','i16',[mag,raw,rounded],'if %0 < i864026624 { %1 } else { %2 }')
            result=transform('hyper_result','bf16',selected)
    return lines,result


def inverse_trig_body(operation,values,axes,dtype):
    """Reduce inverse trigonometric arguments to the small atan polynomial."""
    lines,transform,op=_emitter(axes)

    def unpack(name,value):
        raw=transform(name+'_bits','i16' if dtype=='bf16' else 'i32',value)
        bits=op(name+'_wide','i32',[raw],'%0 << i16') if dtype=='bf16' else raw
        mag=op(name+'_mag','i32',[bits],'%0 &_i i2147483647')
        return raw,bits,mag,transform(name+'_abs','f32',mag)

    raw,x_bits,x_mag,x=unpack('input',values[0])
    argument=x
    if operation in ('asin','acos'):
        lower=op('trig_lower','f32',[x],'f1.0 - %0')
        upper=op('trig_upper','f32',[x],'f1.0 + %0')
        distance=op('trig_distance','f32',[lower,upper],'%0 * %1')
        root=op('trig_root','f32',[distance],'sqrt %0')
        operands=[x,root] if operation=='asin' else [root,x]
        argument=op('trig_ratio','f32',operands,'%0 / %1')
    if operation=='atan2':
        _,y_bits,y_mag,y=unpack('other',values[1])

        def scaled(name,mag,value):
            mantissa=op(name+'_mantissa','f32',[mag],'%0 to_f31')
            denormal=op(name+'_denorm','f32',[mantissa],'%0 * f2.350988701644575e-38')
            normal=op(name+'_norm','f32',[value],'%0 * f16777216.0')
            return op(name+'_scaled','f32',[mag,denormal,normal],
                      'if %0 < i8388608 { %1 } else { %2 }')

        normal_ratio=op('normal_ratio','f32',[x,y],'%0 / %1')
        scaled_ratio=op('scaled_ratio','f32',[scaled('input',x_mag,x),scaled('other',y_mag,y)],'%0 / %1')
        ratio=op('minuscule_ratio','f32',[y_mag,scaled_ratio,normal_ratio],
                 'if %0 < i8388608 { %1 } else { %2 }')
        argument=op('trig_ratio','f32',[x_mag,scaled_ratio,ratio],
                    'if %0 < i8388608 { %1 } else { %2 }')

    reciprocal=op('trig_reciprocal','f32',[argument],'f1.0 / %0')
    reduced=op('trig_reduced','f32',[argument,reciprocal],'if %0 > f1.0 { %1 } else { %0 }')
    shifted=op('trig_shifted','f32',[reduced],'%0 - f1.0')
    raised=op('trig_raised','f32',[reduced],'%0 + f1.0')
    centered=op('trig_centered','f32',[shifted,raised],'%0 / %1')
    core=op('trig_core','f32',[reduced,centered],'if %0 > f0.41421356237309503 { %1 } else { %0 }')
    square=op('trig_square','f32',[core],'%0 * %0')
    tail=None
    for power in range(7,-1,-1):
        name=f'atan_term_{power}'
        coefficient=f'f{(-1)**power/(2*power+1)!r}'
        if tail is None:
            tail=op(name,'f32',[square],f'%0 * {coefficient}')
        else:
            coefficient_sum=op(name+'_sum','f32',[tail],f'%0 + {coefficient}')
            tail=op(name,'f32',[square,coefficient_sum],'%0 * %1') if power else coefficient_sum
    polynomial=op('trig_polynomial','f32',[tail,core],'%0 * %1')
    translated=op('trig_translated','f32',[polynomial],'%0 + f0.7853981633974483')
    primary=op('trig_primary','f32',[reduced,translated,polynomial],
               'if %0 > f0.41421356237309503 { %1 } else { %2 }')
    opposite=op('trig_opposite','f32',[primary],'f1.5707963267948966 - %0')
    result=op('trig_reconstructed','f32',[argument,opposite,primary],
              'if %0 > f1.0 { %1 } else { %2 }')
    if operation=='acos':
        complement=op('trig_complement','f32',[result],'f3.141592653589793 - %0')
        result=op('trig_cos_angle','f32',[x_bits,complement,result],'if %0 < i0 { %1 } else { %2 }')
    words=transform('trig_words','i32',result)
    if operation=='atan2':
        words=op('trig_y_inf','i32',[x_mag,words],'if %0 == i2139095040 { i1070141403 } else { %1 }')
        words=op('trig_x_zero','i32',[y_mag,words],'if %0 == i0 { i1070141403 } else { %1 }')
        words=op('trig_y_zero','i32',[x_mag,words],'if %0 == i0 { i0 } else { %1 }')
        both_inf=op('trig_both_inf','i32',[x_mag,words],'if %0 == i2139095040 { i1061752795 } else { %1 }')
        only_x_inf=op('trig_x_inf','i32',[y_mag,both_inf,words],
                      'if %0 == i2139095040 { %1 } else { %2 }')
        # For an infinite denominator, the finite-numerator angle is zero.
        ref=op('trig_finite_over_inf','i32',[x_mag,only_x_inf],
               'if %0 < i2139095040 { i0 } else { %1 }')
        words=op('trig_inf_denominator','i32',[y_mag,ref,words],
                 'if %0 == i2139095040 { %1 } else { %2 }')
        unsigned=transform('trig_unsigned','f32',words)
        angle=op('trig_quadrant','f32',[unsigned],'f3.141592653589793 - %0')
        supplement=transform('trig_supplement','i32',angle)
        words=op('trig_quadrant_bits','i32',[y_bits,supplement,words],'if %0 < i0 { %1 } else { %2 }')
        words=op('trig_other_nan','i32',[y_mag,y_bits,words],'if %0 > i2139095040 { %1 } else { %2 }')
    elif operation in ('asin','acos'):
        words=op('trig_domain','i32',[x_mag,words],'if %0 > i1065353216 { i2143289344 } else { %1 }')
    tiny=operation in ('atan','asin')
    if tiny:
        words=op('trig_tiny','i32',[x_mag,words],'if %0 < i864026624 { %0 } else { %1 }')
    if operation!='acos':
        sign=op('trig_sign','i32',[x_bits],'%0 &_i i-2147483648')
        words=op('trig_signed','i32',[words,sign],'%0 |_i %1')
    words=op('trig_nan','i32',[x_mag,x_bits,words],'if %0 > i2139095040 { %1 } else { %2 }')
    result=transform('trig_result','f32',words)
    if dtype=='bf16':
        result=op('trig_bf16','bf16',[result])
        if tiny:
            rounded=transform('trig_rounded','i16',result)
            selected=op('trig_bf16_bits','i16',[x_mag,raw,rounded],'if %0 < i864026624 { %1 } else { %2 }')
            result=transform('trig_bf16_result','bf16',selected)
    return lines,result


def power_of_two_modulus(operation,value,axes,dtype,divisor):
    """Apply a static binary modulus without dividing floating input values."""
    from math import frexp

    exponent=frexp(divisor)[1]-1
    boundary=(exponent+127)<<23
    lines,transform,op=_emitter(axes)
    raw=transform('mod_raw','i16' if dtype=='bf16' else 'i32',value)
    bits=op('mod_wide','i32',[raw],'%0 << i16') if dtype=='bf16' else raw
    mag=op('mod_magnitude','i32',[bits],'%0 &_i i2147483647')
    field=op('mod_exponent','i32',[mag],'%0 >>> i23')
    distance=op('mod_shift','i32',[field],f'i{exponent+150} -_fxp %0')
    bounded=op('mod_bounded','i32',[distance],'if %0 > i23 { i23 } else { %0 }')
    shift=op('mod_safe_shift','i32',[bounded],'if %0 < i0 { i0 } else { %0 }')
    limit=op('mod_limit','i32',[shift],'i1 << %0')
    mask=op('mod_mask','i32',[limit],'%0 -_fxp i1')
    residue=op('mod_residue','i32',[mask,mag],'%0 &_i %1')
    numerator=op('mod_numerator','f32',[residue],'%0 to_f31')
    scale_field=op('mod_scale_field','i32',[field],'%0 -_fxp i23')
    scale_bits=op('mod_scale_bits','i32',[scale_field],'%0 << i23')
    scale=transform('mod_scale','f32',scale_bits)
    positive=op('mod_positive','f32',[numerator,scale],'%0 * %1')
    truncated=transform('mod_truncated','i32',positive)
    # A very large exponent automatically yields a signed zero, independent
    # of the floating scale produced for that unselected arithmetic branch.
    truncated=op('mod_no_fraction','i32',[distance,truncated],'if %0 <= i0 { i0 } else { %1 }')
    selected=op('mod_below','i32',[mag,truncated],f'if %0 < i{boundary} {{ %0 }} else {{ %1 }}')
    sign=op('mod_sign','i32',[bits],'%0 &_i i-2147483648')
    signed=op('mod_signed','i32',[selected,sign],'%0 |_i %1')
    if operation=='remainder':
        abs_float=transform('mod_abs_result','f32',selected)
        adjusted=op('mod_adjusted','f32',[abs_float],f'f{float(divisor)!r} - %0')
        adjusted_bits=transform('mod_adjusted_bits','i32',adjusted)
        candidate=op('mod_negative','i32',[sign,adjusted_bits,signed],'if %0 < i0 { %1 } else { %2 }')
        signed=op('mod_zero','i32',[selected,signed,candidate],'if %0 == i0 { %1 } else { %2 }')
    special=op('mod_infinity','i32',[mag,signed],'if %0 == i2139095040 { i2143289344 } else { %1 }')
    result=op('mod_special','i32',[mag,bits,special],'if %0 > i2139095040 { %1 } else { %2 }')
    if dtype=='bf16':
        # The adjusted negative remainder is not always exactly BF16. All
        # other cases already carry exact BF16 words, including subnormals.
        if operation=='remainder':
            computed=transform('mod_adjusted_float','f32',result)
            rounded=op('mod_rounded','bf16',[computed])
            rounded_bits=transform('mod_rounded_bits','i16',rounded)
            exact=op('mod_exact','i16',[result],'%0 >> i16')
            rounded_case=op('mod_rounding','i16',[sign,rounded_bits,exact],'if %0 < i0 { %1 } else { %2 }')
            result=op('mod_bf16_result','i16',[selected,exact,rounded_case],'if %0 == i0 { %1 } else { %2 }')
        else:
            result=op('mod_narrow','i16',[result],'%0 >> i16')
    return lines,transform('mod_output',dtype,result)


def exp2_body(value,axes,dtype):
    """Scale a normal mantissa by integer exponents, including subnormal output."""
    import struct

    def bits(number):
        return int.from_bytes(struct.pack('!f',number),'big',signed=True)

    underflow=-150. if dtype=='f32' else -134.
    lines,transform,op=_emitter(axes)
    raw=transform('power_raw','i16' if dtype=='bf16' else 'i32',value)
    words=op('power_wide','i32',[raw],'%0 << i16') if dtype=='bf16' else raw
    mag=op('power_magnitude','i32',[words],'%0 &_i i2147483647')
    x=transform('power_input','f32',words) if dtype=='bf16' else value
    hi=op('power_high','f32',[x],'if %0 > f128.0 { f128.0 } else { %0 }')
    bounded=op('power_bounded','f32',[hi],f'if %0 < f{underflow!r} {{ f{underflow!r} }} else {{ %0 }}')
    nearest=op('power_nearest','i32',[bounded],'%0 to_i31')
    nearest_float=op('power_nearest_float','f32',[nearest],'%0 to_f31')
    remainder=op('power_residual','f32',[bounded,nearest_float],'%0 - %1')
    prev=op('power_previous','i32',[nearest],'%0 -_fxp i1')
    whole=op('power_whole','i32',[remainder,prev,nearest],'if %0 < f0.0 { %1 } else { %2 }')
    ahead=op('power_fraction_next','f32',[remainder],'%0 + f1.0')
    fraction=op('power_fraction','f32',[remainder,ahead],'if %0 < f0.0 { %1 } else { %0 }')
    scaled=op('power_ln','f32',[fraction],'%0 * f0.6931471805599453')
    mantissa=op('power_mantissa','f32',[scaled],'exp %0')
    mantissa_words=transform('power_mantissa_words','i32',mantissa)
    normalized=op('power_scale','i32',[whole],'%0 << i23')
    normal=op('power_normal','i32',[mantissa_words,normalized],'%0 +_fxp %1')
    if dtype=='bf16':
        upper=op('power_bf16_high','i32',[normal],'%0 >>> i16')
        tie=op('power_bf16_tie','i32',[upper],'%0 &_i i1')
        add=op('power_bf16_increment','i32',[tie],'%0 +_fxp i32767')
        rounded=op('power_bf16_round','i32',[normal,add],'%0 +_fxp %1')
        normal=op('power_bf16_normal','i32',[rounded],'%0 >>> i16')
    sub_factor=op('power_sub_factor','i32',[whole],f'%0 +_fxp i{int(126-underflow)}')
    sub_scale=op('power_sub_scale','i32',[sub_factor],'%0 << i23')
    sub_scale=transform('power_sub_float','f32',sub_scale)
    sub_value=op('power_sub_value','f32',[mantissa,sub_scale],'%0 * %1')
    sub=op('power_sub','i32',[sub_value],'%0 to_i31')
    chosen=op('power_selected','i32',[whole,sub,normal],'if %0 < i-126 { %1 } else { %2 }')
    under=op('power_underflow_bound','i32',[words,chosen],f'if %0 >= i{bits(underflow)} {{ i0 }} else {{ %1 }}')
    chosen=op('power_underflow','i32',[words,under,chosen],'if %0 < i0 { %1 } else { %2 }')
    chosen=op('power_overflow','i32',[words,chosen],
              f'if %0 >= i{bits(128.)} {{ i{32640 if dtype=="bf16" else 2139095040} }} else {{ %1 }}')
    payload=op('power_payload','i32',[words],'%0 >> i16') if dtype=='bf16' else words
    chosen=op('power_result','i32',[mag,payload,chosen],'if %0 > i2139095040 { %1 } else { %2 }')
    if dtype=='bf16':chosen=op('power_narrow','i16',[chosen],'%0 |_i i0')
    return lines,transform('power_output',dtype,chosen)
