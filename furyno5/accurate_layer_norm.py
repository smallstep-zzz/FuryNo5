"""Precision candidates for LayerNorm; none is a registered NPU lowering.

Compensation is a research alternative to three-dynamic-input FMA. Its
underflow/overflow behavior must pass the original LayerNorm oracle on device.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite, prod

from .fp32_compensation import public_precision_primitives, two_product, two_sum


@dataclass(frozen=True)
class AccurateLayerNormProgram:
    dsl: str
    shape: tuple
    stats_shape: tuple
    precision: str = 'research_compensated_welford; unregistered; numerical_gate_required'


def build_accurate_layer_norm(shape, eps=1e-5):
    """Build a bounded BF16 research kernel with exposed FP32 statistics.

    Bounds control code size; they do not prove a finite-value range or grant
    universal native parity. Registration must remain disabled on a failed gate.
    """
    from .tcl_layout import _shape
    from .pointwise_rules import _cross_broadcast
    shape = _shape(shape)
    width, rows = shape[-1], prod(shape[:-1])
    if not 2 <= len(shape) <= 5 or not 1 <= rows <= 16 or width % 16 or not 16 <= width <= 768:
        raise ValueError('research LayerNorm needs rank2..5, <=16 rows and a width16..768 multiple of16')
    if type(eps) not in (int,float) or not isfinite(eps) or eps <= 0:
        raise ValueError('research LayerNorm requires finite positive epsilon')
    axes = {**{f'A{i}':size for i,size in enumerate(shape)}, 'Rows':rows,'W':width,'Two':2,'V':8,'One':1,'Block':16}
    lines, values = [], {}

    def typed(names,dtype='f32'):
        return '['+', '.join(names)+']/'+dtype

    def emit(names,expression,dtype='f32',name=None):
        name = name or f'v{len(values)}'
        lines.append(f'    {name}: {typed(names,dtype)} = {expression}')
        values[name] = (tuple(names),dtype)
        return name

    def arithmetic(operator,left,right=None):
        operands = [value for value in (left,right) if isinstance(value,str)]
        names = tuple(name for name in axes if any(name in values[value][0] for value in operands))
        if right is not None:
            if isinstance(left,str) and values[left][0] != names:
                left=emit(names,'tk.TensorOperation(\n'+f'        %0 = read({left}, broadcast_to=[{", ".join(names)}])\n'+f'        write.to({typed(names,values[left][1])})\n    )',values[left][1])
            if isinstance(right,str) and values[right][0] != names:
                right=emit(names,'tk.TensorOperation(\n'+f'        %0 = read({right}, broadcast_to=[{", ".join(names)}])\n'+f'        write.to({typed(names,values[right][1])})\n    )',values[right][1])
            operands = [value for value in (left,right) if isinstance(value,str)]
        body = [f'        %{i} = read({value})' for i,value in enumerate(operands)]
        references = iter(f'%{i}' for i in range(len(operands)))
        lhs = next(references) if isinstance(left,str) else 'f'+repr(float(left))
        if right is None:
            expression = f'{lhs} {operator}' if operator in ('as_i','as_f') else f'{operator} {lhs}'
        else:
            rhs = next(references) if isinstance(right,str) else ('i'+str(right) if operator == '&_i' else 'f'+repr(float(right)))
            expression = f'{lhs} {operator} {rhs}'
        dtype = 'i32' if operator in ('as_i','&_i') else 'f32'
        body += [f'        %{len(operands)} = ve.exec({expression})',f'        write.to({typed(names,dtype)})']
        tactic = 'EinsumByVe' if _cross_broadcast([values[value][0] for value in operands],names) else 'Elementwise'
        return emit(names,f'tk.{tactic}(\n'+'\n'.join(body)+'\n    )',dtype)

    def high(value):
        return arithmetic('as_f',arithmetic('&_i',arithmetic('as_i',value),-4096))

    def fma(addend,left,right):
        left_hi,right_hi = high(left),high(right)
        left_lo,right_lo = arithmetic('-',left,left_hi),arithmetic('-',right,right_hi)
        product = arithmetic('*',left,right)
        error1 = arithmetic('-',product,arithmetic('*',left_hi,right_hi))
        error2 = arithmetic('-',error1,arithmetic('*',left_lo,right_hi))
        error3 = arithmetic('-',error2,arithmetic('*',left_hi,right_lo))
        product_error = arithmetic('-',arithmetic('*',left_lo,right_lo),error3)
        total = arithmetic('+',product,addend)
        recovered = arithmetic('-',total,product)
        sum_error = arithmetic('+',arithmetic('-',product,arithmetic('-',total,recovered)),arithmetic('-',addend,recovered))
        return arithmetic('+',total,arithmetic('+',product_error,sum_error))

    def full(names,value):
        return emit(names,f'full({repr(float(value))})')

    def reshape(value,names):
        return emit(names,f'reshape({value})')

    def select(value,axis,index,names):
        sliced=emit([name if name != axis else 'One' for name in values[value][0]],f'slice({value}, {axis}, {index})')
        return reshape(sliced,names)

    def merge(a,b):
        count,mean,m2=a;extra,other_mean,other_m2=b
        total=count+extra
        delta=arithmetic('-',other_mean,mean)
        scaled=arithmetic('*',delta,extra/total if total else 0.)
        return total,arithmetic('+',mean,scaled),fma(arithmetic('+',m2,other_m2),arithmetic('*',delta,float(count)),scaled)

    original=list(axes)[:len(shape)]
    values.update(p0=(tuple(original),'bf16'),p1=(('W',),'bf16'),p2=(('W',),'bf16'))
    work=emit(original,'tk.TensorOperation(\n        %0 = read(p0, typecast_to=f32)\n'+f'        write.to({typed(original)})\n    )')
    work=reshape(work,['Rows','W'])
    weight=emit(['W'],'tk.TensorOperation(\n        %0 = read(p1, typecast_to=f32)\n        write.to([W]/f32)\n    )')
    bias=emit(['W'],'tk.TensorOperation(\n        %0 = read(p2, typecast_to=f32)\n        write.to([W]/f32)\n    )')
    vectors=width//16
    chunks=(vectors+15)//16
    depth=(chunks-1).bit_length()
    zero=full(['Rows','V'],0)
    stacks=[(0,zero,zero) for _ in range(max(depth,1))]
    for chunk in range(chunks):
        size=min(16,vectors-chunk*16)
        mean=full(['Rows','Two','V'],0);m2=full(['Rows','Two','V'],0)
        for j in range(size):
            start=chunk*256+j*16
            value=emit(['Rows','Block'],f'slice({work}, W, {start})')
            value=reshape(value,['Rows','Two','V'])
            delta=arithmetic('-',value,mean)
            mean=fma(mean,delta,full(['Rows','Two','V'],1/(j+1)))
            m2=fma(m2,delta,arithmetic('-',value,mean))
        for half in (0,1):
            stacks[0]=merge(stacks[0],(size,select(mean,'Two',half,['Rows','V']),select(m2,'Two',half,['Rows','V'])))
        mask=chunk+1;level=1
        while level<depth and mask&1==0:
            stacks[level]=merge(stacks[level],stacks[level-1]);stacks[level-1]=(0,zero,zero)
            level+=1;mask>>=1
    for level in range(1,depth):stacks[0]=merge(stacks[0],stacks[level])
    count=0;mean=full(['Rows'],0);m2=full(['Rows'],0)
    _,lane_mean,lane_m2=stacks[0]
    extra=vectors*2
    for lane in range(8):
        total=count+extra;coefficient=full(['Rows'],extra/total)
        delta=arithmetic('-',select(lane_mean,'V',lane,['Rows']),mean)
        mean=fma(mean,coefficient,delta)
        correction=fma(select(lane_m2,'V',lane,['Rows']),arithmetic('*',arithmetic('*',delta,delta),coefficient),full(['Rows'],count))
        m2=arithmetic('+',m2,correction);count=total
    variance=arithmetic('/',m2,float(width))
    root=arithmetic('sqrt',arithmetic('+',variance,float(eps)))
    rstd=arithmetic('/',1.,root)
    result=fma(arithmetic('*',arithmetic('*',rstd,mean),-1.),work,rstd)
    result=fma(bias,result,weight)
    packed=emit(['Rows','W'],'tk.TensorOperation(\n'+f'        %0 = read({result})\n        write.to([Rows, W]/bf16)\n    )','bf16')
    emit(original,f'reshape({packed})','bf16','y')
    stats_axes=original[:-1]+['One']
    emit(stats_axes,f'reshape({mean})','f32','mean')
    emit(stats_axes,f'reshape({rstd})','f32','rstd')
    header='def accurate_layer_norm<'+', '.join(f'{name}={size}' for name,size in axes.items())+'>('
    header+='\n    p0: '+typed(original,'bf16')+',\n    p1: [W]/bf16,\n    p2: [W]/bf16'
    used=set(original)|{'W'}
    header+=''.join(f',\n    {name}: Axis' for name in axes if name not in used)
    header+='\n) -> '+typed(original,'bf16')+', '+typed(stats_axes)+', '+typed(stats_axes)+':\n'
    header+=''.join(f'    assert {name} == {size}\n' for name,size in axes.items())
    return AccurateLayerNormProgram(header+'\n'.join(lines)+'\n    return y, mean, rstd\n',shape,shape[:-1]+(1,))


def compensated_addcmul(addend, left, right, *, value=1):
    """FP32 TwoProduct/TwoSum candidate, with ordinary nonfinite semantics.

    This is not a universal correctly rounded FMA: gradual underflow and a
    final double-rounding boundary can invalidate the error-free transform.
    """
    import torch
    if value != 1 or any(tensor.dtype != torch.float32 for tensor in (addend, left, right)):
        raise ValueError('compensated addcmul requires FP32 operands and value=1')
    product,product_error = two_product(left,right)
    total,sum_error = two_sum(product,addend)
    result = total+(product_error+sum_error)
    ordinary = product+addend
    finite = torch.isfinite(product) & torch.isfinite(total)
    result = torch.where(finite, result, ordinary)
    return torch.where((product == 0) & (addend == 0), ordinary, result)


def precision_probe_source(kind, width=32):
    """Serialize public-API-only FMA candidates; this does not admit a lowering.

    The compensated core deliberately has no special-value repair. Its device
    gate records those failures before considering a complete LayerNorm kernel.
    """
    if kind not in ('compensated', 'compensated_odd', 'f64') or type(width) is not int or width < 32:
        raise ValueError('precision probe needs a known candidate and static width >=32')
    import furiosa.tcl as tcl
    op = tcl.operation
    primitives=public_precision_primitives()
    split_high,multiply,add,subtract=(primitives[name] for name in ('split_high','mul','add','sub'))

    @tcl.tensor_operation
    def wide_core(left, right, addend):
        wide_left = tcl.fetch.typecast(left,tcl.f64)
        wide_right = tcl.fetch.typecast(right,tcl.f64)
        wide_addend = tcl.fetch.typecast(addend,tcl.f64)
        product = op.mulf(wide_left,wide_right)
        result = op.addf(product,wide_addend)
        return tcl.commit.typecast(result,tcl.f32)

    @tcl.tensor_operation
    def abs_bits(x):
        return tcl.commit.typecast(op.bit_andi(x, 0x7fffffff), tcl.i32)

    @tcl.tensor_operation
    def has_residual(magnitude):
        return tcl.commit.typecast(op.where(magnitude > 0, 1, 0), tcl.i32)

    @tcl.tensor_operation
    def even_bits(x):
        return tcl.commit.typecast(op.bit_andi(op.bit_xori(x, 1), 1), tcl.i32)

    @tcl.tensor_operation
    def mask_and(a, b):
        return tcl.commit.typecast(op.bit_andi(a, b), tcl.i32)

    @tcl.tensor_operation
    def signs_differ(hi, lo):
        return tcl.commit.typecast(op.shr_arith(op.bit_xori(hi, lo), 31), tcl.i32)

    @tcl.tensor_operation
    def decrement_twice(needed, signs):
        return tcl.commit.typecast(op.shl(op.bit_andi(needed, signs), 1), tcl.i32)

    @tcl.tensor_operation
    def step_bits(needed, decrement):
        return tcl.commit.typecast(op.subi(needed, decrement), tcl.i32)

    @tcl.tensor_operation
    def apply_odd(hi, step):
        return tcl.commit.typecast(op.addi(hi, step), tcl.i32)

    @tcl.kernel
    def probe(p0: tcl.f32[N], p1: tcl.f32[N], p2: tcl.f32[N]) -> tcl.f32[N]:
        if kind == 'f64':
            y: tcl.f32[N] = wide_core(p0,p1,p2)
        else:
            left_hi: tcl.f32[N] = split_high(p0)
            right_hi: tcl.f32[N] = split_high(p1)
            left_lo: tcl.f32[N] = subtract(p0,left_hi)
            right_lo: tcl.f32[N] = subtract(p1,right_hi)
            product: tcl.f32[N] = multiply(p0,p1)
            high_product: tcl.f32[N] = multiply(left_hi,right_hi)
            error1: tcl.f32[N] = subtract(product,high_product)
            low_high: tcl.f32[N] = multiply(left_lo,right_hi)
            error2: tcl.f32[N] = subtract(error1,low_high)
            high_low: tcl.f32[N] = multiply(left_hi,right_lo)
            error3: tcl.f32[N] = subtract(error2,high_low)
            low_product: tcl.f32[N] = multiply(left_lo,right_lo)
            product_error: tcl.f32[N] = subtract(low_product,error3)
            total: tcl.f32[N] = add(product,p2)
            recovered: tcl.f32[N] = subtract(total,product)
            first_part: tcl.f32[N] = subtract(total,recovered)
            first_error: tcl.f32[N] = subtract(product,first_part)
            second_error: tcl.f32[N] = subtract(p2,recovered)
            sum_error: tcl.f32[N] = add(first_error,second_error)
            correction: tcl.f32[N] = add(product_error,sum_error)
            if kind == 'compensated_odd':
                # An odd intermediate carries the sticky bit through the final addition.
                back: tcl.f32[N] = subtract(correction,product_error)
                prod_high: tcl.f32[N] = subtract(correction,back)
                prod_low: tcl.f32[N] = subtract(product_error,prod_high)
                sum_low: tcl.f32[N] = subtract(sum_error,back)
                low: tcl.f32[N] = add(prod_low,sum_low)
                hi: tcl.i32[N] = tcl.transmute(correction)
                lo: tcl.i32[N] = tcl.transmute(low)
                magnitude: tcl.i32[N] = abs_bits(lo)
                nonzero: tcl.i32[N] = has_residual(magnitude)
                even: tcl.i32[N] = even_bits(hi)
                needed: tcl.i32[N] = mask_and(nonzero,even)
                signs: tcl.i32[N] = signs_differ(hi,lo)
                decrement: tcl.i32[N] = decrement_twice(needed,signs)
                step: tcl.i32[N] = step_bits(needed,decrement)
                rounded: tcl.i32[N] = apply_odd(hi,step)
                odd: tcl.f32[N] = tcl.transmute(rounded)
                y: tcl.f32[N] = add(total,odd)
            else:
                y: tcl.f32[N] = add(total,correction)
        return y

    return tcl.specialize_kernel(probe,{'N':width}).dsl
