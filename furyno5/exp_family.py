"""Qualified exp/default-softplus families and separate precision research.

Only the typed build/compile admission API is qualified; no default registration
is performed here. Unaligned small FP32 and nondefault-softplus remain outside the admitted domain.

The existing exp tolerances remain fixed: zero absolute tolerance, relative
3e-5 for FP32 and .01 for BF16, with nonzero subnormal outputs required.
"""
from __future__ import annotations
from dataclasses import dataclass
from math import isfinite, prod


RESEARCH_ONLY = True
TOLERANCES = {'float32': {'atol': 0., 'rtol': 3e-5},
              'bfloat16': {'atol': 0., 'rtol': .01}}


def attributes(operation, options=None):
    options = {} if options is None else dict(options)
    if operation == 'exp':
        if options:raise ValueError('exp has no qualified scalar attributes')
        return {}
    if operation != 'softplus' or set(options) - {'beta', 'threshold'}:
        raise ValueError('only explicit exp/softplus research attributes are accepted')
    result = {'beta': options.get('beta', 1.), 'threshold': options.get('threshold', 20.)}
    if any(type(value) not in (int, float) or not isfinite(value) for value in result.values()):
        raise ValueError('softplus beta/threshold must be finite static real scalars')
    if result['beta'] <= 0:raise ValueError('softplus research requires positive beta')
    return {key: float(value) for key, value in result.items()}


def public_probe_sources(size):
    """Emit only installed official EDSL; these are mechanism probes, not exp rules."""
    if type(size) is not int or not 16 <= size <= 65536:
        raise ValueError('public precision probe width must be16..65536')
    import furiosa.tcl as tcl

    @tcl.tensor_operation
    def copy_value(value):
        return tcl.commit(tcl.fetch(value))

    @tcl.tensor_operation
    def integer_conversion(value):
        return tcl.commit.typecast(tcl.operation.to_int(value), tcl.i32)

    @tcl.tensor_operation
    def double_exp(value):
        wide = tcl.fetch.typecast(value, tcl.f64)
        return tcl.commit.typecast(tcl.operation.exp(wide), tcl.f32)

    @tcl.kernel
    def bitcast32(value: tcl.Tensor[tcl.i32, [M]]) -> tcl.Tensor[tcl.f32, [M]]:
        floats = tcl.transmute(value, element_type=tcl.f32)
        return copy_value(floats)

    @tcl.kernel
    def converted_subnormal(value: tcl.Tensor[tcl.f32, [M]]) -> tcl.Tensor[tcl.f32, [M]]:
        integers = integer_conversion(value)
        floats = tcl.transmute(integers, element_type=tcl.f32)
        return copy_value(floats)

    @tcl.kernel
    def bitcast16(value: tcl.Tensor[tcl.i32, [M]]) -> tcl.Tensor[tcl.bf16, [M]]:
        One = tcl.Axis(1)
        Two = tcl.Axis(2)
        expanded: tcl.Tensor[tcl.i32, [M, One]] = tcl.reshape(value)
        packed: tcl.Tensor[tcl.bf16, [M, Two]] = tcl.transmute(expanded)
        wanted: tcl.Tensor[tcl.bf16, [M]] = tcl.slice(packed, Two, 0)
        return copy_value(wanted)

    @tcl.kernel
    def fp64_exp(value: tcl.Tensor[tcl.f32, [M]]) -> tcl.Tensor[tcl.f32, [M]]:
        return double_exp(value)

    result = {}
    for name, kernel in (('bitcast32', bitcast32), ('converted_subnormal', converted_subnormal),
                         ('bitcast16', bitcast16), ('fp64_exp', fp64_exp)):
        try:result[name] = {'status': 'source', 'dsl': tcl.specialize_kernel(kernel, {'M': size}).dsl}
        except Exception as error:result[name] = {'status': 'unsupported_public_edsl', 'error_type': type(error).__name__, 'error': str(error)[:1200]}
    return result


def cpu_exp_candidate(value, *, output_dtype=None, divisor=1., strategy="ve"):
    """Research oracle for the proposed NPU bit algorithm; never a runtime route."""
    import torch
    if type(divisor) not in (int, float) or not isfinite(divisor) or not 2**-16 <= divisor <= 2**16:
        raise ValueError('research normal-mantissa divisor must be within[2^-16,2^16]')
    target = value.dtype if output_dtype is None else output_dtype
    if value.dtype not in (torch.float32, torch.bfloat16) or target not in (torch.float32, torch.bfloat16):
        raise ValueError('exp research requires BF16/FP32')
    original = value.float()
    work = original.clamp(-128., 128.)
    scaled = work * 1.4426950408889634
    n = (scaled.sign()*torch.floor(scaled.abs()+.5)).to(torch.int32)
    q = n.float()
    reduced = (work - q * .693145751953125) - q * 1.4286068203094172e-6
    if strategy == "ve":mantissa = torch.exp(reduced)
    elif strategy == "taylor10":
        from math import factorial
        mantissa = torch.full_like(reduced, 1/factorial(10))
        for k in range(9, -1, -1):mantissa = mantissa * reduced + 1/factorial(k)
    else:raise ValueError("unknown research exp strategy")
    mantissa = mantissa / divisor
    raw = mantissa.contiguous().view(torch.int32)
    exponent = ((raw >> 23) & 255) + n
    normal = raw + (n << 23)
    significand = (raw & 0x7fffff) | 0x800000
    shift = (1-exponent).clamp(1, 24)
    parity = (significand >> shift) & 1
    bias = (1 << (shift-1)) - 1
    subnormal = (significand + bias + parity) >> shift
    bits = torch.where(exponent > 0, normal, subnormal)
    bits = torch.where(exponent > 254, 0x7f800000, bits)
    bits = torch.where(exponent < -23, 0, bits)
    if divisor == 1.:
        bits = torch.where(original >= 88.72283935546875, 0x7f800000, bits)
    bits = torch.where(torch.isnan(original), 0x7fc00000, bits).to(torch.int32)
    if target == torch.bfloat16:
        bits = (bits + 0x7fff + ((bits >> 16) & 1)) >> 16
        return bits.to(torch.int16).view(torch.bfloat16)
    return bits.view(torch.float32)



def cpu_exp_double_candidate(value):
    """Unregistered double-float Horner candidate, with one subnormal rounding."""
    import torch
    from math import factorial
    from .fp32_compensation import two_product, two_sum
    if value.dtype != torch.float32:raise ValueError('double-float exp research requires FP32')
    original=value
    bounded=value.clamp(-128.,128.)
    scaled=bounded*1.4426950408889634
    n=(scaled.sign()*torch.floor(scaled.abs()+.5)).to(torch.int32)
    q=n.float()
    high=bounded-q*.693145751953125
    coefficient=1.4286068203094172e-6
    coefficient_high=float(torch.tensor(coefficient,dtype=torch.float32))
    low_product,low_error=two_product(q,torch.full_like(q,coefficient_high))
    r,r_low=two_sum(high,-low_product)
    correction=low_error+q*(coefficient-coefficient_high)
    r,r_low=two_sum(r,r_low-correction)
    hi=torch.full_like(r,1/factorial(10))
    lo=torch.full_like(r,1/factorial(10)-float(torch.tensor(1/factorial(10),dtype=torch.float32)))
    for k in range(9,-1,-1):
        coefficient=1/factorial(k)
        c=torch.full_like(r,coefficient)
        c_low=torch.full_like(r,coefficient-float(torch.tensor(coefficient,dtype=torch.float32)))
        product,error=two_product(hi,r)
        total,sum_error=two_sum(product,c)
        residual=(((error+lo*r)+hi*r_low)+sum_error)+c_low
        hi,lo=two_sum(total,residual)
    # The exponent scale is normal-sized. Integer bits are the final F32
    # subnormal result, avoiding both FTZ and an intermediate mantissa rounding.
    scale=torch.pow(2.,(n+149).clamp(-100,100).float())
    q_hi=hi*scale; q_lo=lo*scale
    rounded=torch.floor(q_hi+.5).clamp(0,2147483520).to(torch.int32)
    delta=q_hi-rounded.float()
    tie=delta==-.5
    down=(q_lo<0)|((q_lo==0)&((rounded&1)!=0))
    rounded=torch.where(tie&down,rounded-1,rounded)
    raw=(hi+lo).contiguous().view(torch.int32)
    exponent=((raw>>23)&255)+n
    normal=raw+(n<<23)
    bits=torch.where(exponent>0,normal,rounded)
    bits=torch.where(exponent>254,0x7f800000,bits)
    bits=torch.where(exponent < -23,0,bits)
    bits=torch.where(original>=88.72283935546875,0x7f800000,bits)
    bits=torch.where(torch.isnan(original),0x7fc00000,bits).to(torch.int32)
    return bits.view(torch.float32)

def cpu_softplus_candidate(value, *, beta=1., threshold=20.):
    """CPU simulation for precision rejection before spending compiler/device time."""
    import torch
    from .public_decompositions import stable_log1p
    options = attributes('softplus', {'beta': beta, 'threshold': threshold})
    beta, threshold = options['beta'], options['threshold']
    if not 2**-16 <= beta <= 2**16 or not 1 <= threshold <= 3.4028234663852886e38:
        raise ValueError('research beta/threshold are outside the bounded numerical candidate contract')
    original = value.float()
    z = original * beta
    tiny = torch.exp(-z.abs())
    core = (torch.relu(z) + stable_log1p(tiny)) / beta
    tail = cpu_exp_double_candidate(z) if beta == 1. else cpu_exp_candidate(z, output_dtype=torch.float32, divisor=beta)
    bits = torch.where(z < -18., tail.view(torch.int32), core.contiguous().view(torch.int32))
    # Preserve Torch's explicit threshold branch, including overflow when a
    # caller sets a threshold above exp's finite FP32 range.
    bits = torch.where(z >= 88.72283935546875, 0x7f800000, bits)
    bits = torch.where(z > threshold, original.contiguous().view(torch.int32), bits)
    bits = torch.where(torch.isnan(original), 0x7fc00000, bits).to(torch.int32)
    if value.dtype == torch.bfloat16:
        return ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16).to(torch.int16).view(torch.bfloat16)
    return bits.view(torch.float32)



SOFTPLUS_USER_ATOL = 4 * 2**-149


def softplus_gate(actual, reference, mathematical):
    """Record strict and explicitly authorized tiny-tail verdicts separately.

    This CPU evidence helper never participates in a generated NPU program.
    Finite classes and mathematically representable nonzero tails remain hard
    requirements; the four-minimum-F32-unit allowance applies only to softplus.
    """
    import torch
    if any(value.dtype != torch.float32 for value in (actual,reference,mathematical)):
        raise ValueError('softplus user tolerance evidence requires FP32')
    if not actual.shape == reference.shape == mathematical.shape:raise ValueError('shape mismatch')
    finite=torch.isfinite(actual)&torch.isfinite(reference)
    same_nan=torch.isnan(actual)&torch.isnan(reference)
    same_inf=torch.isinf(actual)&torch.isinf(reference)&(torch.signbit(actual)==torch.signbit(reference))
    classes=finite|same_nan|same_inf
    difference=(actual.double()-reference.double()).abs()
    original=finite&(difference<=3e-5*reference.double().abs())|same_nan|same_inf
    finite_oracles=torch.isfinite(reference)&torch.isfinite(mathematical)
    tiny=finite_oracles&((reference.abs()<torch.finfo(torch.float32).tiny)|(mathematical.abs()<torch.finfo(torch.float32).tiny))
    normal=finite_oracles&~tiny
    # At most four units in the tiny tail, regardless of relative magnitude.
    user=torch.where(tiny,finite&(difference<=SOFTPLUS_USER_ATOL),original)
    flushed=(mathematical>0)&(actual==0)
    negative=(actual<0)|((actual==0)&torch.signbit(actual))
    true_underflow_nonzero=(mathematical==0)&(actual!=0)
    user=user&classes&~flushed&~negative&~true_underflow_nonzero
    tiny_units=difference[tiny]/2**-149
    mathematical_units=((actual.double()-mathematical.double()).abs()[tiny])/2**-149
    def maximum(values):
        if not values.numel():return 0.
        result=float(values.max())
        return result if isfinite(result) else None
    return {'original_strict_mismatches':int((~original).sum()),
            'original_strict_passed':bool(original.all()),
            'user_tolerance_mismatches':int((~user).sum()),'user_tolerance_passed':bool(user.all()),
            'user_atol_minimum_f32_units':4,'normal_rtol':3e-5,
            'normal_strict_mismatches':int((normal&~original).sum()),
            'normal_strict_passed':not bool((normal&~original).any()),
            'max_normal_relative':maximum(difference[normal]/reference.double()[normal].abs()),
            'max_tiny_absolute_minimum_f32_units':maximum(tiny_units),
            'max_tiny_math_absolute_minimum_f32_units':maximum(mathematical_units),
            'mathematical_nonzero_flushed':int(flushed.sum()),
            'mathematical_zero_nonzero_outputs':int(true_underflow_nonzero.sum()),
            'nonfinite_class_mismatches':int((~classes).sum()),'negative_output_violations':int(negative.sum())}

def _official_exp_kernels(divisor=1., strategy="ve"):
    """Public EDSL only; integer RNE and final transmute avoid float-write FTZ."""
    import furiosa.tcl as tcl

    @tcl.tensor_operation
    def copy_value(value):return tcl.commit(tcl.fetch(value))

    @tcl.tensor_operation
    def widen(value):return tcl.commit.typecast(tcl.fetch.typecast(value, tcl.f32), tcl.f32)

    @tcl.tensor_operation
    def clamp(value):
        low = tcl.operation.maxf(value, -128.)
        return tcl.commit.typecast(tcl.operation.minf(low, 128.), tcl.f32)

    @tcl.tensor_operation
    def quotient(value):
        scaled = tcl.operation.mulf(value, 1.4426950408889634)
        return tcl.commit.typecast(tcl.operation.to_int(scaled), tcl.i32)

    @tcl.tensor_operation
    def quotient_float(value):return tcl.commit.typecast(tcl.operation.to_float(value), tcl.f32)

    @tcl.tensor_operation
    def subtract_high(q, value):
        high = tcl.operation.mulf(q, .693145751953125)
        return tcl.commit.typecast(tcl.operation.subf(value, high), tcl.f32)

    @tcl.tensor_operation
    def subtract_low(q, value):
        low = tcl.operation.mulf(q, 1.4286068203094172e-6)
        return tcl.commit.typecast(tcl.operation.subf(value, low), tcl.f32)

    @tcl.tensor_operation
    def normal_mantissa(value):
        result = tcl.operation.exp(value)
        if divisor != 1.:result = tcl.operation.divf(result, divisor)
        return tcl.commit.typecast(result, tcl.f32)

    def polynomial_step(coefficient):
        @tcl.tensor_operation
        def step(value, previous):
            product = tcl.operation.mulf(value, previous)
            return tcl.commit.typecast(tcl.operation.addf(product, coefficient), tcl.f32)
        return step

    @tcl.tensor_operation
    def polynomial_start(value):
        product = tcl.operation.mulf(value, 1/3628800)
        return tcl.commit.typecast(tcl.operation.addf(product, 1/362880), tcl.f32)

    step8 = polynomial_step(1/40320)
    step7 = polynomial_step(1/5040)
    step6 = polynomial_step(1/720)
    step5 = polynomial_step(1/120)
    step4 = polynomial_step(1/24)
    step3 = polynomial_step(1/6)
    step2 = polynomial_step(.5)
    step1 = polynomial_step(1.)
    step0 = polynomial_step(1.)

    @tcl.kernel
    def polynomial_exp(value: tcl.Tensor[tcl.f32, [M]]) -> tcl.Tensor[tcl.f32, [M]]:
        p9 = polynomial_start(value)
        p8 = step8(value, p9)
        p7 = step7(value, p8)
        p6 = step6(value, p7)
        p5 = step5(value, p6)
        p4 = step4(value, p5)
        p3 = step3(value, p4)
        p2 = step2(value, p3)
        p1 = step1(value, p2)
        return step0(value, p1)

    @tcl.tensor_operation
    def exponent(bits, n):
        field = tcl.operation.shr_logical(bits, 23)
        return tcl.commit.typecast(tcl.operation.addi(field, n), tcl.i32)

    @tcl.tensor_operation
    def normal_bits(n, bits):
        offset = tcl.operation.shl(n, 23)
        return tcl.commit.typecast(tcl.operation.addi(offset, bits), tcl.i32)

    @tcl.tensor_operation
    def significand(bits):
        fraction = tcl.operation.bit_andi(bits, 0x7fffff)
        return tcl.commit.typecast(tcl.operation.bit_ori(fraction, 0x800000), tcl.i32)

    @tcl.tensor_operation
    def shift_count(e):
        shift = tcl.operation.subi(1, e)
        low = tcl.operation.maxi(shift, 1)
        return tcl.commit.typecast(tcl.operation.mini(low, 24), tcl.i32)

    @tcl.tensor_operation
    def parity(significand, shift):
        truncated = tcl.operation.shr_logical(significand, shift)
        return tcl.commit.typecast(tcl.operation.bit_andi(truncated, 1), tcl.i32)

    @tcl.tensor_operation
    def bias(shift):
        before = tcl.operation.subi(shift, 1)
        half = tcl.operation.shl(1, before)
        return tcl.commit.typecast(tcl.operation.subi(half, 1), tcl.i32)

    @tcl.tensor_operation
    def add_integer(left, right):return tcl.commit.typecast(tcl.operation.addi(left, right), tcl.i32)

    @tcl.tensor_operation
    def shift_right(value, shift):return tcl.commit.typecast(tcl.operation.shr_logical(value, shift), tcl.i32)

    @tcl.tensor_operation
    def choose_normal(e, normal, subnormal):
        return tcl.commit.typecast(tcl.operation.where(e > 0, normal, subnormal), tcl.i32)

    @tcl.tensor_operation
    def overflow(e, bits):return tcl.commit.typecast(tcl.operation.where(e > 254, 0x7f800000, bits), tcl.i32)

    @tcl.tensor_operation
    def underflow(e, bits):return tcl.commit.typecast(tcl.operation.where(e < -23, 0, bits), tcl.i32)

    @tcl.tensor_operation
    def overflow_boundary(value, bits):
        return tcl.commit.typecast(tcl.operation.where(value >= 88.72283935546875, 0x7f800000, bits), tcl.i32)

    @tcl.tensor_operation
    def magnitude(bits):return tcl.commit.typecast(tcl.operation.bit_andi(bits, 0x7fffffff), tcl.i32)

    @tcl.tensor_operation
    def canonical_nan(magnitude, bits):
        return tcl.commit.typecast(tcl.operation.where(magnitude > 0x7f800000, 0x7fc00000, bits), tcl.i32)

    @tcl.tensor_operation
    def bf16_parity(bits):
        upper = tcl.operation.shr_logical(bits, 16)
        return tcl.commit.typecast(tcl.operation.bit_andi(upper, 1), tcl.i32)

    @tcl.tensor_operation
    def bf16_bias(bits):return tcl.commit.typecast(tcl.operation.addi(bits, 0x7fff), tcl.i32)

    @tcl.tensor_operation
    def bf16_upper(bits):return tcl.commit.typecast(tcl.operation.shr_logical(bits, 16), tcl.i32)

    @tcl.kernel
    def exp_bits(value: tcl.Tensor[tcl.f32, [M]]) -> tcl.Tensor[tcl.i32, [M]]:
        bounded = clamp(value)
        n = quotient(bounded)
        q = quotient_float(n)
        high = subtract_high(q, bounded)
        reduced = subtract_low(q, high)
        if strategy == "ve":
            mantissa = normal_mantissa(reduced)
        else:
            mantissa = polynomial_exp(reduced)
        raw: tcl.Tensor[tcl.i32, [M]] = tcl.transmute(mantissa)
        e = exponent(raw, n)
        normal = normal_bits(n, raw)
        significant = significand(raw)
        shift = shift_count(e)
        odd = parity(significant, shift)
        half = bias(shift)
        biased = add_integer(significant, half)
        rounded = add_integer(biased, odd)
        subnormal = shift_right(rounded, shift)
        selected = choose_normal(e, normal, subnormal)
        high_clipped = overflow(e, selected)
        clipped = underflow(e, high_clipped)
        if divisor == 1.:
            final = overflow_boundary(value, clipped)
        else:
            final = clipped
        input_bits: tcl.Tensor[tcl.i32, [M]] = tcl.transmute(value)
        absolute = magnitude(input_bits)
        return canonical_nan(absolute, final)

    @tcl.kernel
    def bf16_bits(bits: tcl.Tensor[tcl.i32, [M]]) -> tcl.Tensor[tcl.i32, [M]]:
        odd = bf16_parity(bits)
        biased = bf16_bias(bits)
        rounded = add_integer(biased, odd)
        return bf16_upper(rounded)

    @tcl.kernel
    def pack_bf16(bits: tcl.Tensor[tcl.i32, [M]]) -> tcl.Tensor[tcl.bf16, [M]]:
        One = tcl.Axis(1)
        Two = tcl.Axis(2)
        expanded: tcl.Tensor[tcl.i32, [M, One]] = tcl.reshape(bits)
        packed: tcl.Tensor[tcl.bf16, [M, Two]] = tcl.transmute(expanded)
        wanted: tcl.Tensor[tcl.bf16, [M]] = tcl.slice(packed, Two, 0)
        return copy_value(wanted)

    @tcl.kernel
    def exp_float32(value: tcl.Tensor[tcl.f32, [M]]) -> tcl.Tensor[tcl.f32, [M]]:
        bits = exp_bits(value)
        floats: tcl.Tensor[tcl.f32, [M]] = tcl.transmute(bits)
        return copy_value(floats)

    @tcl.kernel
    def exp_bfloat16(value: tcl.Tensor[tcl.bf16, [M]]) -> tcl.Tensor[tcl.bf16, [M]]:
        work = widen(value)
        bits = exp_bits(work)
        rounded = bf16_bits(bits)
        return pack_bf16(rounded)

    return {'float32': exp_float32, 'bfloat16': exp_bfloat16, 'bits': exp_bits,
            'bf16_bits': bf16_bits, 'pack_bf16': pack_bf16, 'copy': copy_value, 'widen': widen,
            'clamp': clamp, 'quotient': quotient, 'quotient_float': quotient_float,
            'subtract_high': subtract_high, 'subtract_low': subtract_low, 'exponent': exponent,
            'normal_bits': normal_bits, 'choose_normal': choose_normal, 'overflow': overflow,
            'underflow': underflow, 'overflow_boundary': overflow_boundary,
            'magnitude': magnitude, 'canonical_nan': canonical_nan}


def official_exp_source(dtype, size, *, strategy="ve"):
    if dtype not in TOLERANCES or type(size) is not int or not 16 <= size <= 65536:
        raise ValueError('exp research requires bounded16..65536 BF16/FP32 values')
    if strategy not in ('ve', 'taylor10') or dtype == 'bfloat16' and strategy != 've':
        raise ValueError('BF16 qualified strategy is fixed; FP32 Taylor remains research')
    import furiosa.tcl as tcl
    return tcl.specialize_kernel(_official_exp_kernels(strategy=strategy)[dtype], {'M': size}).dsl


@dataclass(frozen=True)
class ExpFamilyProgram:
    dsl: str
    shape: tuple
    dtype: str


def exp_family_request(node):
    """Canonical unary exp/default-softplus requests; no ignored attributes."""
    target=str(node.target)
    if target=='aten.exp.default' and len(node.args)==1 and not node.kwargs:
        return [node.args[0]],{'operation':'exp'}
    if target!='aten.softplus.default' or not 1<=len(node.args)<=3:
        raise ValueError('only qualified exp/default-softplus overloads are admitted')
    positional=dict(zip(('beta','threshold'),node.args[1:]))
    options=dict(node.kwargs)
    if set(options)-{'beta','threshold'} or set(options)&set(positional):
        raise ValueError('unknown or duplicate softplus attributes')
    options=attributes('softplus',positional|options)
    if options!={'beta':1.,'threshold':20.}:
        raise ValueError('qualified softplus requires beta1 and threshold20 exactly')
    return [node.args[0]],dict(options,operation='softplus')


def validate_exp_family(specs, attrs):
    """Cheap pure metadata admission; imports neither Torch nor the public SDK."""
    if (not isinstance(specs,(list,tuple)) or len(specs)!=1 or not isinstance(specs[0],dict)
            or not isinstance(attrs,dict)):
        raise ValueError('qualified exp/default-softplus requires one tensor and explicit static attributes')
    operation=attrs.get('operation')
    if operation=='exp':
        if attrs!={'operation':'exp'}:raise ValueError('exp has no qualified scalar attributes')
    elif operation=='softplus':
        if set(attrs)!={'operation','beta','threshold'}:
            raise ValueError('default softplus requires explicit beta and threshold')
        if attributes('softplus',{key:attrs[key] for key in ('beta','threshold')})!={'beta':1.,'threshold':20.}:
            raise ValueError('qualified softplus requires beta1 and threshold20 exactly')
    else:raise ValueError('unqualified exp-family operation')
    spec = specs[0]
    shape, stride, dtype = spec.get('shape'), spec.get('stride'), spec.get('dtype')
    if (type(dtype) is not str or dtype not in ('bfloat16','float32') or not isinstance(shape, (list, tuple))
            or not 1 <= len(shape) <= 5 or any(type(n) is not int or n < 1 for n in shape)
            or not 16 <= prod(shape) <= 65536):
        raise ValueError('qualified exp requires static rank1..5 BF16/FP32 and16..65536 elements')
    if operation=='softplus' and dtype!='float32':
        raise ValueError('qualified default-softplus currently requires FP32')
    elements=prod(shape)
    if dtype=='float32' and elements<1024 and elements%16:
        raise ValueError('small FP32 exp-family inputs need an element count divisible by16')
    if (not isinstance(stride, (list, tuple)) or len(stride) != len(shape)
            or any(type(n) is not int or n < 0 for n in stride)
            or any(n != 1 and a != b for n, a, b in zip(shape, stride, (prod(shape[i+1:]) for i in range(len(shape)))))):
        raise ValueError('qualified exp requires dense input; pack views explicitly')
    if spec.get('requires_grad', False) is not False:
        raise ValueError('qualified exp is inference only')
    return {'shape':tuple(shape),'dtype':dtype,'operation':operation}


def plan_exp_tiles(spec, attrs):
    """Reuse the qualified elementwise kernel on bounded outer-axis tiles."""
    if attrs != {'operation': 'exp'}:
        raise ValueError('only exp has a tiled route')
    from .concat_rules import build_concat
    from .tcl_layout import _strides

    shape = list(spec['shape'])
    if (not 2 <= len(shape) <= 5 or any(type(n) is not int or n < 1 for n in shape)
            or spec.get('requires_grad', False) is not False
            or len(spec['stride']) != len(shape)
            or any(type(s) is not int or s < 0 for s in spec['stride'])
            or any(n > 1 and s != dense for n, s, dense in zip(shape, spec['stride'], _strides(shape)))
            or not 65536 < prod(shape) <= 16 * 65536):
        raise ValueError('exp tiling requires a bounded dense tensor above the single-kernel limit')
    axis = next(i for i, n in enumerate(shape) if n > 1)
    rows_per_tile = 65536 // prod(shape[axis+1:])
    if rows_per_tile < 1:
        raise ValueError('one exp row exceeds the qualified kernel budget')
    tiles = []
    for start in range(0, shape[axis], rows_per_tile):
        stop = min(start + rows_per_tile, shape[axis])
        part = shape.copy()
        part[axis] = stop - start
        part_spec = {'shape':part,'stride':list(_strides(part)),'dtype':spec['dtype']}
        validate_exp_family([part_spec], attrs)
        tiles.append((start, stop, part_spec))
    build_concat([part for _, _, part in tiles], {'dim':axis, 'pack_suffix':True})
    return axis, tiles


def _ranked_bf16_source(shape):
    import furiosa.tcl as tcl
    exp = _official_exp_kernels()['bfloat16']

    @tcl.kernel
    def rank1(value: tcl.Tensor[tcl.bf16, [A]], M: tcl.Axis) -> tcl.Tensor[tcl.bf16, [A]]:
        flat: tcl.Tensor[tcl.bf16, [M]] = tcl.reshape(value)
        result = exp(flat)
        restored: tcl.Tensor[tcl.bf16, [A]] = tcl.reshape(result)
        return restored

    @tcl.kernel
    def rank2(value: tcl.Tensor[tcl.bf16, [A, B]], M: tcl.Axis) -> tcl.Tensor[tcl.bf16, [A, B]]:
        flat: tcl.Tensor[tcl.bf16, [M]] = tcl.reshape(value)
        result = exp(flat)
        restored: tcl.Tensor[tcl.bf16, [A, B]] = tcl.reshape(result)
        return restored

    @tcl.kernel
    def rank3(value: tcl.Tensor[tcl.bf16, [A, B, C]], M: tcl.Axis) -> tcl.Tensor[tcl.bf16, [A, B, C]]:
        flat: tcl.Tensor[tcl.bf16, [M]] = tcl.reshape(value)
        result = exp(flat)
        restored: tcl.Tensor[tcl.bf16, [A, B, C]] = tcl.reshape(result)
        return restored

    @tcl.kernel
    def rank4(value: tcl.Tensor[tcl.bf16, [A, B, C, D]], M: tcl.Axis) -> tcl.Tensor[tcl.bf16, [A, B, C, D]]:
        flat: tcl.Tensor[tcl.bf16, [M]] = tcl.reshape(value)
        result = exp(flat)
        restored: tcl.Tensor[tcl.bf16, [A, B, C, D]] = tcl.reshape(result)
        return restored

    @tcl.kernel
    def rank5(value: tcl.Tensor[tcl.bf16, [A, B, C, D, E]], M: tcl.Axis) -> tcl.Tensor[tcl.bf16, [A, B, C, D, E]]:
        flat: tcl.Tensor[tcl.bf16, [M]] = tcl.reshape(value)
        result = exp(flat)
        restored: tcl.Tensor[tcl.bf16, [A, B, C, D, E]] = tcl.reshape(result)
        return restored

    sizes = dict(zip('ABCDE', shape)); sizes['M'] = prod(shape)
    return tcl.specialize_kernel((rank1, rank2, rank3, rank4, rank5)[len(shape)-1], sizes).dsl


def build_exp_family(specs, attrs):
    metadata = validate_exp_family(specs, attrs)
    builder=_ranked_bf16_source if metadata['dtype']=='bfloat16' else _ranked_float32_source
    source=builder(metadata['shape']) if metadata['operation']=='exp' else builder(metadata['shape'],operation='softplus')
    return ExpFamilyProgram(source,metadata['shape'],metadata['dtype'])


def compile_exp_family(specs, attrs, *, artifact_root=None):
    from .tcl_compiler import compile_source
    program = build_exp_family(specs, attrs)
    base = {'inputs': [dict(specs[0], name='p0', kind='user_input', user_index=0)],
            'outputs': [{'name': 'y', 'shape': list(program.shape), 'dtype': program.dtype,
                         'stride': [prod(program.shape[i+1:]) for i in range(len(program.shape))]}],
            'source_identity': {'kind': 'public-bf16-exp-integer-reconstruction',
                                'strategy': 've-normal-exp-and-integer-rne-v1', 'operation': 'exp'},
            'numerical_contract': dict(TOLERANCES[program.dtype], inference_only=True, subnormal_nonzeros_required=True),
            'tcl_rule': 'bf16_exp_integer_reconstruction_v1'}
    if program.dtype=='float32':
        base['source_identity']={'kind':'public-fp32-exp-double-float-integer-reconstruction',
            'strategy':'double-float-range-reduction-horner-rne-v1','operation':'exp'}
        base['tcl_rule']='fp32_exp_double_float_integer_reconstruction_v1'
    if attrs['operation']=='softplus':
        base['source_identity']={'kind':'public-fp32-default-softplus-stable-core-and-double-float-tail',
            'strategy':'stable-log1p-mathematical-exp-tail-v1','operation':'softplus','beta':1.,'threshold':20.}
        base['numerical_contract']={'atol':SOFTPLUS_USER_ATOL,'rtol':3e-5,'normal_atol':0.,'normal_rtol':3e-5,
            'original_strict':dict(TOLERANCES['float32']),'user_atol_minimum_f32_units':4,
            'mathematical_nonzero_tails_required':True,'mathematical_underflow_zero_required':True,
            'nonfinite_class_match':True,'inference_only':True}
        base['tcl_rule']='fp32_default_softplus_stable_tail_v1'
    elements=prod(program.shape)
    if program.dtype=='float32' and elements<1024:
        base['source_identity']['width_adapter']={'kind':'right-zero-fill-then-prefix',
            'input_elements':elements,'inner_elements':1024,'padding_elements':1024-elements}
    return compile_source(program.dsl, base, artifact_root=artifact_root).contract


def _official_double_exp_kernel():
    """FP32 double-float Taylor plus one integer subnormal rounding."""
    from math import factorial
    import struct
    import furiosa.tcl as tcl
    from .fp32_compensation import public_precision_primitives
    primitives=public_precision_primitives()
    add,sub,mul,two_sum,two_product=(primitives[key] for key in ('add','sub','mul','two_sum','two_product'))
    common=_official_exp_kernels()
    clamp,quotient,qfloat,subtract_high,subtract_low,exponent,normal_bits,choose,overflow,underflow,boundary,magnitude,nan,copy=(common[key] for key in ('clamp','quotient','quotient_float','subtract_high','subtract_low','exponent','normal_bits','choose_normal','overflow','underflow','overflow_boundary','magnitude','canonical_nan','copy'))

    def coefficient(value):
        high=struct.unpack('f',struct.pack('f',value))[0]
        return high,value-high

    def horner_step(value,index):
        c_high,c_low=coefficient(value)
        def step(x: tcl.f32[N], x_low: tcl.f32[N], high: tcl.f32[N], low: tcl.f32[N]) -> tuple[tcl.f32[N],tcl.f32[N]]:
            c: tcl.f32[N]=tcl.full(c_high)
            c_residual: tcl.f32[N]=tcl.full(c_low)
            product,error=two_product(high,x)
            total,sum_error=two_sum(product,c)
            low_product: tcl.f32[N]=mul(low,x)
            input_residual: tcl.f32[N]=mul(high,x_low)
            first: tcl.f32[N]=add(error,low_product)
            second: tcl.f32[N]=add(first,input_residual)
            third: tcl.f32[N]=add(second,sum_error)
            residual: tcl.f32[N]=add(third,c_residual)
            result,result_low=two_sum(total,residual)
            return result,result_low
        step.__name__ = f"exp_horner_{index}"
        return tcl.kernel(step)

    step9,step8,step7,step6,step5,step4,step3,step2,step1,step0=(horner_step(1/factorial(k),k) for k in range(9,-1,-1))
    start_hi,start_lo=coefficient(1/factorial(10))

    reduction_hi,reduction_lo=coefficient(1.4286068203094172e-6)

    @tcl.tensor_operation
    def negate(value):return tcl.commit.typecast(tcl.operation.mulf(value,-1.),tcl.f32)

    @tcl.tensor_operation
    def scale_bits(n):
        e=tcl.operation.addi(n,276)
        lower=tcl.operation.maxi(e,27)
        bounded=tcl.operation.mini(lower,227)
        return tcl.commit.typecast(tcl.operation.shl(bounded,23),tcl.i32)

    @tcl.tensor_operation
    def integer(value):return tcl.commit.typecast(tcl.operation.to_int(value),tcl.i32)

    @tcl.tensor_operation
    def previous_integer(k):return tcl.commit.typecast(tcl.operation.subi(k,1),tcl.i32)

    @tcl.tensor_operation
    def even_integer(k):return tcl.commit.typecast(tcl.operation.bit_andi(k,-2),tcl.i32)

    @tcl.tensor_operation
    def adjusted_positive(low,k,even):
        return tcl.commit.typecast(tcl.operation.where(low > 0.,k,even),tcl.i32)

    @tcl.tensor_operation
    def adjusted_negative(low,previous,nonnegative):
        return tcl.commit.typecast(tcl.operation.where(low < 0.,previous,nonnegative),tcl.i32)

    @tcl.tensor_operation
    def tie(delta,adjusted,k):
        return tcl.commit.typecast(tcl.operation.where(delta == -.5,adjusted,k),tcl.i32)

    @tcl.kernel
    def double_exp(value: tcl.f32[M]) -> tcl.f32[M]:
        bounded=clamp(value)
        n=quotient(bounded)
        q=qfloat(n)
        high_reduced=subtract_high(q,bounded)
        reduction_constant: tcl.f32[M]=tcl.full(reduction_hi)
        reduction_residual: tcl.f32[M]=tcl.full(reduction_lo)
        low_product,low_error=two_product(q,reduction_constant)
        negative: tcl.f32[M]=negate(low_product)
        first_reduced,first_residual=two_sum(high_reduced,negative)
        constant_error: tcl.f32[M]=mul(q,reduction_residual)
        correction: tcl.f32[M]=add(low_error,constant_error)
        corrected_residual: tcl.f32[M]=sub(first_residual,correction)
        reduced,reduced_low=two_sum(first_reduced,corrected_residual)
        h: tcl.f32[M]=tcl.full(start_hi)
        l: tcl.f32[M]=tcl.full(start_lo)
        h9,l9=step9(reduced,reduced_low,h,l)
        h8,l8=step8(reduced,reduced_low,h9,l9)
        h7,l7=step7(reduced,reduced_low,h8,l8)
        h6,l6=step6(reduced,reduced_low,h7,l7)
        h5,l5=step5(reduced,reduced_low,h6,l6)
        h4,l4=step4(reduced,reduced_low,h5,l5)
        h3,l3=step3(reduced,reduced_low,h4,l4)
        h2,l2=step2(reduced,reduced_low,h3,l3)
        h1,l1=step1(reduced,reduced_low,h2,l2)
        hi,lo=step0(reduced,reduced_low,h1,l1)
        scaling=scale_bits(n)
        scale: tcl.f32[M]=tcl.transmute(scaling)
        q_hi: tcl.f32[M]=mul(hi,scale)
        q_lo: tcl.f32[M]=mul(lo,scale)
        k=integer(q_hi)
        k_float=qfloat(k)
        delta: tcl.f32[M]=sub(q_hi,k_float)
        previous=previous_integer(k)
        even=even_integer(k)
        nonnegative=adjusted_positive(q_lo,k,even)
        corrected=adjusted_negative(q_lo,previous,nonnegative)
        rounded=tie(delta,corrected,k)
        combined: tcl.f32[M]=add(hi,lo)
        raw: tcl.i32[M]=tcl.transmute(combined)
        e=exponent(raw,n)
        normal=normal_bits(n,raw)
        selected=choose(e,normal,rounded)
        high_clipped=overflow(e,selected)
        clipped=underflow(e,high_clipped)
        final=boundary(value,clipped)
        input_bits: tcl.i32[M]=tcl.transmute(value)
        absolute=magnitude(input_bits)
        bits=nan(absolute,final)
        floats: tcl.f32[M]=tcl.transmute(bits)
        return copy(floats)

    return double_exp


def official_double_exp_source(size):
    if type(size) is not int or not 16 <= size <= 65536:raise ValueError('bounded exp probe width required')
    import furiosa.tcl as tcl
    return tcl.specialize_kernel(_official_double_exp_kernel(),{'M':size}).dsl


def _ranked_float32_source(shape,operation='exp'):
    if operation not in ('exp','softplus'):raise ValueError('unsupported pointwise family')
    import furiosa.tcl as tcl
    exp = _official_double_exp_kernel() if operation=='exp' else _official_softplus_kernel()
    size=prod(shape)
    if size<1024:
        exp=_official_padded_pointwise_kernel(size,exp)
        if len(shape)==1:return tcl.specialize_kernel(exp,{'M':size}).dsl

    @tcl.kernel
    def rank1(value: tcl.Tensor[tcl.f32, [A]], M: tcl.Axis) -> tcl.Tensor[tcl.f32, [A]]:
        flat: tcl.Tensor[tcl.f32, [M]] = tcl.reshape(value)
        result = exp(flat)
        restored: tcl.Tensor[tcl.f32, [A]] = tcl.reshape(result)
        return restored

    @tcl.kernel
    def rank2(value: tcl.Tensor[tcl.f32, [A, B]], M: tcl.Axis) -> tcl.Tensor[tcl.f32, [A, B]]:
        flat: tcl.Tensor[tcl.f32, [M]] = tcl.reshape(value)
        result = exp(flat)
        restored: tcl.Tensor[tcl.f32, [A, B]] = tcl.reshape(result)
        return restored

    @tcl.kernel
    def rank3(value: tcl.Tensor[tcl.f32, [A, B, C]], M: tcl.Axis) -> tcl.Tensor[tcl.f32, [A, B, C]]:
        flat: tcl.Tensor[tcl.f32, [M]] = tcl.reshape(value)
        result = exp(flat)
        restored: tcl.Tensor[tcl.f32, [A, B, C]] = tcl.reshape(result)
        return restored

    @tcl.kernel
    def rank4(value: tcl.Tensor[tcl.f32, [A, B, C, D]], M: tcl.Axis) -> tcl.Tensor[tcl.f32, [A, B, C, D]]:
        flat: tcl.Tensor[tcl.f32, [M]] = tcl.reshape(value)
        result = exp(flat)
        restored: tcl.Tensor[tcl.f32, [A, B, C, D]] = tcl.reshape(result)
        return restored

    @tcl.kernel
    def rank5(value: tcl.Tensor[tcl.f32, [A, B, C, D, E]], M: tcl.Axis) -> tcl.Tensor[tcl.f32, [A, B, C, D, E]]:
        flat: tcl.Tensor[tcl.f32, [M]] = tcl.reshape(value)
        result = exp(flat)
        restored: tcl.Tensor[tcl.f32, [A, B, C, D, E]] = tcl.reshape(result)
        return restored

    sizes = dict(zip('ABCDE', shape)); sizes['M'] = prod(shape)
    return tcl.specialize_kernel((rank1, rank2, rank3, rank4, rank5)[len(shape)-1], sizes).dsl



def _official_softplus_kernel():
    """Default FP32 softplus; stable core and mathematical tail."""
    import furiosa.tcl as tcl
    common=_official_exp_kernels()
    tail_exp=_official_double_exp_kernel()
    magnitude,nan,copy=(common[key] for key in ('magnitude','canonical_nan','copy'))

    @tcl.tensor_operation
    def negative_absolute(value):
        negative=tcl.operation.negf(value)
        absolute=tcl.operation.maxf(value,negative)
        return tcl.commit.typecast(tcl.operation.negf(absolute),tcl.f32)

    @tcl.tensor_operation
    def exponential(value):return tcl.commit.typecast(tcl.operation.exp(value),tcl.f32)

    @tcl.tensor_operation
    def plus_one(value):return tcl.commit.typecast(tcl.operation.addf(value,1.),tcl.f32)

    @tcl.tensor_operation
    def minus_one(value):return tcl.commit.typecast(tcl.operation.subf(value,1.),tcl.f32)

    @tcl.tensor_operation
    def safe_delta(u,delta):return tcl.commit.typecast(tcl.operation.where(u == 1.,1.,delta),tcl.f32)

    @tcl.tensor_operation
    def divide(left,right):return tcl.commit.typecast(tcl.operation.divf(left,right),tcl.f32)

    @tcl.tensor_operation
    def logarithm(value):return tcl.commit.typecast(tcl.operation.log(value),tcl.f32)

    @tcl.tensor_operation
    def multiply(left,right):return tcl.commit.typecast(tcl.operation.mulf(left,right),tcl.f32)

    @tcl.tensor_operation
    def small_log(u,tiny,corrected):
        return tcl.commit.typecast(tcl.operation.where(u == 1.,tiny,corrected),tcl.f32)

    @tcl.tensor_operation
    def positive(value):return tcl.commit.typecast(tcl.operation.maxf(value,0.),tcl.f32)

    @tcl.tensor_operation
    def add(left,right):return tcl.commit.typecast(tcl.operation.addf(left,right),tcl.f32)

    @tcl.tensor_operation
    def choose_tail(value,tail,core):
        return tcl.commit.typecast(tcl.operation.where(value < -18.,tail,core),tcl.i32)

    @tcl.tensor_operation
    def choose_threshold(value,original,computed):
        return tcl.commit.typecast(tcl.operation.where(value > 20.,original,computed),tcl.i32)

    @tcl.kernel
    def default_softplus(value: tcl.f32[M]) -> tcl.f32[M]:
        negative=negative_absolute(value)
        tiny=exponential(negative)
        u=plus_one(tiny)
        delta=minus_one(u)
        safe=safe_delta(u,delta)
        ratio=divide(tiny,safe)
        log=logarithm(u)
        corrected=multiply(log,ratio)
        log1p=small_log(u,tiny,corrected)
        pos=positive(value)
        core=add(pos,log1p)
        tail=tail_exp(value)
        tail_bits: tcl.i32[M]=tcl.transmute(tail)
        core_bits: tcl.i32[M]=tcl.transmute(core)
        selected=choose_tail(value,tail_bits,core_bits)
        input_bits: tcl.i32[M]=tcl.transmute(value)
        threshold=choose_threshold(value,input_bits,selected)
        absolute=magnitude(input_bits)
        bits=nan(absolute,threshold)
        floats: tcl.f32[M]=tcl.transmute(bits)
        return copy(floats)

    return default_softplus


def official_softplus_source(size):
    if type(size) is not int or not 16<=size<=65536:raise ValueError('bounded softplus probe width required')
    import furiosa.tcl as tcl
    return tcl.specialize_kernel(_official_softplus_kernel(),{'M':size}).dsl


def _official_padded_pointwise_kernel(size,inner):
    """Layout-only adapter; the width1024 pointwise math is unchanged."""
    import furiosa.tcl as tcl
    copy=_official_exp_kernels()['copy']

    @tcl.kernel
    def padded_pointwise(value: tcl.f32[M]) -> tcl.f32[M]:
        Extra=tcl.Axis(1024-size)
        Wide=tcl.Axis(1024)
        zeros: tcl.f32[Extra]=tcl.full(0.)
        packed: tcl.f32[Wide]=tcl.concat([value,zeros])
        materialized=copy(packed)
        computed=inner(materialized)
        selected: tcl.f32[M]=tcl.slice(computed,Wide,0)
        return copy(selected)

    return padded_pointwise


def official_padded_pointwise_source(size,operation='exp'):
    if type(size) is not int or not 16<=size<1024 or size%16 or operation not in ('exp','softplus'):
        raise ValueError('padding needs16..1023 FP32 values aligned to16 and exp/default-softplus')
    import furiosa.tcl as tcl
    inner=_official_double_exp_kernel() if operation=='exp' else _official_softplus_kernel()
    return tcl.specialize_kernel(_official_padded_pointwise_kernel(size,inner),{'M':size}).dsl
