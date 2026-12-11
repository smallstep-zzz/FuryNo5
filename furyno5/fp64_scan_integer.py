"""Experimental FP64 cumsum state expressed exclusively in bounded I32 ops.

The finite FP64 state for <=64 FP32 inputs is zero or normal, on the 2**-149
grid, with exponent at most134. Two positive28-bit limbs retain53 significand
bits and3 guard/round/sticky bits. Each add rounds to53 bits; each output rounds
to FP32. This is a candidate generator, not an admitted operator or CPU fallback.
"""
from dataclasses import dataclass
from math import prod

from .prefix_scan import build_prefix_scan, PrefixScanProgram


@dataclass(frozen=True)
class _Ref:
    index: int


def _scalar(op, args):
    if op == 'add':return args[0]+args[1]
    if op == 'sub':return args[0]-args[1]
    if op == 'and':return args[0] & args[1]
    if op == 'or':return args[0] | args[1]
    if op == 'shl':return args[0] << args[1]
    if op == 'shr':return args[0] >> args[1]
    if op == 'eq':return int(args[0] == args[1])
    if op == 'lt':return int(args[0] < args[1])
    if op == 'where':return args[1] if args[0] else args[2]
    raise ValueError(op)


class _I32Graph:
    """One fixed add graph, also evaluated mechanically by CPU-only tests."""
    def __init__(self):
        self.nodes = []
        self.cache = {}

    def input(self, name):
        ref = _Ref(len(self.nodes));self.nodes.append(('input', (name,)))
        return ref

    def op(self, op, *args):
        # Hardware tags compare one materialized tensor with an immediate.
        # Differences here stay signed-I32; the diagnostic evaluator checks it.
        if op in ('eq','lt') and isinstance(args[1],_Ref):
            return self.op(op,self.op('sub',args[0],args[1]),0)
        if all(type(x) is int for x in args):return _scalar(op, args)
        if op == 'where' and type(args[0]) is int:return args[1] if args[0] else args[2]
        if op == 'where' and args[1] == args[2]:return args[1]
        key = op, args
        if key not in self.cache:
            self.cache[key] = _Ref(len(self.nodes));self.nodes.append(key)
        return self.cache[key]

    def evaluate(self, inputs, outputs):
        """Diagnostic evaluation, checking every node fits signed I32."""
        import torch
        values = []
        for op, args in self.nodes:
            if op == 'input':value = inputs[args[0]]
            else:
                a = [values[x.index] if isinstance(x, _Ref) else x for x in args]
                if op == 'where':
                    if isinstance(a[0], torch.Tensor):
                        value = torch.where(a[0] != 0, a[1], a[2])
                    else:value = a[1] if a[0] else a[2]
                elif op == 'eq':value = (a[0] == a[1]).long() if isinstance(a[0], torch.Tensor) or isinstance(a[1], torch.Tensor) else int(a[0] == a[1])
                elif op == 'lt':value = (a[0] < a[1]).long() if isinstance(a[0], torch.Tensor) or isinstance(a[1], torch.Tensor) else int(a[0] < a[1])
                else:value = _scalar(op, a)
            if isinstance(value, torch.Tensor):
                if value.numel() and (int(value.min()) < -(1 << 31) or int(value.max()) >= 1 << 31):
                    raise ValueError(f'unsafe I32 intermediate {op}')
            elif not -(1 << 31) <= value < 1 << 31:raise ValueError(f'unsafe I32 constant {value}')
            values.append(value)
        return tuple(values[x.index] if isinstance(x, _Ref) else x for x in outputs)


def integer_add_graph():
    g = _I32Graph()
    add = lambda a,b:g.op('add',a,b)
    sub = lambda a,b:g.op('sub',a,b)
    band = lambda a,b:g.op('and',a,b)
    bor = lambda a,b:g.op('or',a,b)
    shl = lambda a,b:g.op('shl',a,b)
    shr = lambda a,b:g.op('shr',a,b)
    eq = lambda a,b:g.op('eq',a,b)
    lt = lambda a,b:g.op('lt',a,b)
    choose = lambda c,a,b:g.op('where',c,a,b)
    nonzero = lambda a:sub(1,eq(a,0))
    clamp = lambda a,lo,hi:choose(lt(a,lo),lo,choose(lt(hi,a),hi,a))
    mask = (1 << 28)-1
    word, ah, al, ae, asign, special = [g.input(n) for n in ('word','hi','lo','exponent','sign','special')]
    xs = lt(word,0)
    absolute = band(word,0x7fffffff)
    raw_exp, fraction = shr(absolute,23), band(absolute,0x7fffff)
    xm = choose(eq(raw_exp,0),fraction,bor(fraction,1 << 23))
    xe = choose(eq(raw_exp,0),-126,sub(raw_exp,127))
    # Normalize a24-bit input. For zero the arbitrary exponent is ignored.
    for n in (16,8,4,2,1):
        move = lt(xm,1 << (24-n))
        xm = choose(move,shl(band(xm,(1 << (24-n))-1),n),xm)
        xe = sub(xe,choose(move,n,0))
    xh, xl = shl(xm,4), 0
    az, xz = eq(bor(ah,al),0), eq(xm,0)
    a_less = bor(lt(ae,xe),band(eq(ae,xe),bor(lt(ah,xh),band(eq(ah,xh),lt(al,xl)))))
    swap = choose(az,1,choose(xz,0,a_less))
    bh, bl, be, bs = [choose(swap,x,a) for x,a in ((xh,ah),(xl,al),(xe,ae),(xs,asign))]
    h, l, e, ss = [choose(swap,a,x) for x,a in ((xh,ah),(xl,al),(xe,ae),(xs,asign))]
    distance = clamp(sub(be,e),0,300)
    d, k = clamp(distance,0,28), clamp(sub(distance,28),0,28)
    low_mask = sub(shl(1,d),1)
    low = bor(shr(l,d),shl(band(h,low_mask),sub(28,d)))
    low = bor(low,nonzero(band(l,low_mask)))
    high = shr(h,d)
    long_low = bor(shr(h,k),bor(nonzero(l),nonzero(band(h,sub(shl(1,k),1)))))
    low = choose(lt(distance,28),low,choose(lt(distance,56),long_low,nonzero(bor(h,l))))
    high = choose(lt(distance,28),high,0)
    total_low = add(bl,low)
    sum_high = add(add(bh,high),shr(total_low,28))
    sum_low = band(total_low,mask)
    diff_high = sub(sub(bh,high),lt(bl,low))
    diff_low = band(sub(bl,low),mask)
    same_sign = eq(bs,ss)
    h,l = choose(same_sign,sum_high,diff_high),choose(same_sign,sum_low,diff_low)
    carry = sub(1,lt(h,1 << 28))
    lshift = bor(bor(shr(l,1),shl(band(h,1),27)),band(l,1))
    h,l = choose(carry,shr(h,1),h),choose(carry,lshift,l)
    e = add(be,carry)
    # A subtraction may cancel nearly all bits. Mask BEFORE left shifts so even
    # unselected operands remain within positive28-bit bounds.
    move = eq(h,0)
    h,l = choose(move,l,h),choose(move,0,l)
    e = sub(e,choose(move,28,0))
    for n in (16,8,4,2,1):
        move = lt(h,1 << (28-n))
        hh = bor(shl(band(h,(1 << (28-n))-1),n),shr(l,28-n))
        ll = shl(band(l,(1 << (28-n))-1),n)
        h,l = choose(move,hh,h),choose(move,ll,l)
        e = sub(e,choose(move,n,0))
    tail = band(l,7)
    increment = bor(lt(4,tail),band(eq(tail,4),band(shr(l,3),1)))
    rounded_low = add(l,shl(increment,3))
    h,l = add(h,shr(rounded_low,28)),band(rounded_low,mask ^ 7)
    carry = sub(1,lt(h,1 << 28))
    h,l = choose(carry,shr(h,1),h),choose(carry,bor(shr(l,1),shl(band(h,1),27)),l)
    e = add(e,carry)
    zero = eq(bor(h,l),0)
    s,e = choose(zero,0,bs),choose(zero,0,e)
    # FP32 normal output: retain top24 of56 bits; round discarded32 bits.
    top, tail_hi = shr(h,4),band(h,15)
    increment = bor(lt(8,tail_hi),band(eq(tail_hi,8),bor(nonzero(l),band(top,1))))
    rounded = add(top,increment)
    carry = sub(1,lt(rounded,1 << 24))
    out_exp = add(e,carry)
    rounded = choose(carry,shr(rounded,1),rounded)
    normal = bor(shl(band(add(out_exp,127),255),23),band(rounded,0x7fffff))
    normal = choose(lt(127,out_exp),0x7f800000,normal)
    # Subnormal FP32 output: the FP64 state stays normal; its exponent decides
    # the output shift. This never uses floating arithmetic or FTZ-sensitive ops.
    k = clamp(sub(-122,e),1,28)
    top = shr(h,k)
    tail_hi = band(h,sub(shl(1,k),1))
    half = shl(1,sub(k,1))
    increment = bor(lt(half,tail_hi),band(eq(tail_hi,half),bor(nonzero(l),band(top,1))))
    subnormal = add(top,increment)
    output = bor(choose(s,-(1 << 31),0),choose(lt(e,-126),subnormal,normal))
    output = choose(zero,0,output)
    incoming_special = add(xs,1)
    is_nan = band(eq(raw_exp,255),nonzero(fraction))
    is_inf = band(eq(raw_exp,255),eq(fraction,0))
    conflict = band(nonzero(special),sub(1,eq(special,incoming_special)))
    next_special = choose(is_inf,choose(conflict,3,incoming_special),special)
    next_special = choose(bor(eq(special,3),is_nan),3,next_special)
    output = choose(eq(next_special,1),0x7f800000,output)
    output = choose(eq(next_special,2),-8388608,output)
    output = choose(eq(next_special,3),0x7fc00000,output)
    return g,(h,l,e,s,next_special,output)


def evaluate_integer_chunk(value, state=None):
    """CPU diagnostic for stateful chunk ABI: FP32 prefix, I32[5, rows] state.

    This helper is an oracle only. Runtime state provenance must be an inputless
    zero preparation or the previous NPU chunk's own state output.
    """
    import torch
    if value.dtype != torch.float32:raise ValueError('CPU oracle needs FP32 input')
    g,outputs = integer_add_graph()
    rows = value.view(torch.int32).reshape(-1,value.shape[-1]).long()
    if state is None:state = torch.zeros((5,rows.shape[0]),dtype=torch.int32)
    if state.dtype != torch.int32 or tuple(state.shape) != (5,rows.shape[0]):
        raise ValueError('CPU oracle state ABI is I32[5, rows]')
    state = list(state.long().unbind(0))
    result = []
    for i in range(rows.shape[1]):
        result_state = g.evaluate(dict(zip(('word','hi','lo','exponent','sign','special'),[rows[:,i]]+state)),outputs)
        state = list(result_state[:5]);result.append(result_state[5])
    return (torch.stack(result,dim=1).int().view(torch.float32).reshape(value.shape),
            torch.stack(state,dim=0).int())


def evaluate_integer_scan(value):
    """CPU diagnostic for exactly the bounded I32 DAG emitted below."""
    return evaluate_integer_chunk(value)[0]


@dataclass(frozen=True)
class IntegerChunkProgram:
    dsl: str
    shape: tuple
    state_shape: tuple
    dim: int
    dtype: str = 'float32'
    qualified: bool = False
    state_provenance: str = 'inputless_zero_preparation_or_previous_chunk_output'


def _build_integer_program(spec, attrs, stateful):
    """Materialize every integer DAG node through public TCL operations."""
    if not isinstance(attrs,dict) or set(attrs)-{'dim'}:
        raise ValueError('software FP64 scan requires only a static dimension')
    checked = build_prefix_scan(spec,dict(attrs,strategy='native'))
    if checked.dim != len(checked.shape)-1:
        raise ValueError('software FP64 scan candidate currently requires the last dimension')
    rows,width = prod(checked.shape[:-1]),checked.shape[-1]
    if width > 4:
        raise ValueError('software FP64 compilation is bounded to chunk<=4; wider axes require a resident chunk plan')
    axes = [f'A{i}' for i in range(len(checked.shape))]
    sizes = dict(zip(axes,checked.shape)) | {'R':rows,'C':width,'One':1}
    if stateful:sizes['Five'] = 5
    typed = lambda names,dt='i32':'['+', '.join(names)+']/'+dt
    name = 'integer_prefix_chunk' if stateful else 'integer_prefix'
    source = 'def '+name+'<' + ', '.join(f'{a}={n}' for a,n in sizes.items()) + '>(\n'
    source += f'    x: {typed(axes,"f32")},\n'
    if stateful:source += '    state: [Five, R]/i32,\n'
    source += '    R: Axis,\n    C: Axis,\n    One: Axis\n) -> '+typed(axes,'f32')
    source += ', [Five, R]/i32:\n' if stateful else ':\n'
    source += ''.join(f'    assert {a} == {n}\n' for a,n in sizes.items())
    source += '    packed: [R, C]/f32 = reshape(x)\n    bits: [R, C]/i32 = transmute(packed)\n'
    graph,outputs = integer_add_graph()
    state,results = [0]*5,[]
    if stateful:
        for i in range(5):
            source += f'    statepart{i}: [One, R]/i32 = slice(state, Five, {i})\n'
            source += f'    statein{i}: [R]/i32 = reshape(statepart{i})\n'
        state = [f'statein{i}' for i in range(5)]
    counter = 0
    symbols = {'add':'+_fxp','sub':'-_fxp','and':'&_i','or':'|_i','shl':'<<','shr':'>>>'}
    for column in range(width):
        source += f'    part{column}: [R, One]/i32 = slice(bits, C, {column})\n'
        source += f'    col{column}: [R]/i32 = reshape(part{column})\n'
        source += f'    input{column}: [R]/i32 = tk.TensorOperation(\n        %0 = read(col{column})\n        write.to([R]/i32)\n    )\n'
        bindings = dict(zip(('word','hi','lo','exponent','sign','special'),[f'input{column}']+state))
        emitted = []
        for op,args in graph.nodes:
            if op == 'input':emitted.append(bindings[args[0]]);continue
            args = tuple(emitted[a.index] if isinstance(a,_Ref) else a for a in args)
            if all(type(a) is int for a in args):emitted.append(_scalar(op,args));continue
            if op == 'where' and type(args[0]) is int:
                emitted.append(args[1] if args[0] else args[2]);continue
            parameters = list(dict.fromkeys(a for a in args if isinstance(a,str)))
            local = {name:f'%{i}' for i,name in enumerate(parameters)}
            operands = [local[a] if isinstance(a,str) else 'i'+str(a) for a in args]
            output = '%'+str(len(parameters))
            if op in ('eq','lt'):
                condition = operands[0]+(' == ' if op == 'eq' else ' < ')+operands[1]
                expression = f'if {condition} {{ i1 }} else {{ i0 }}'
            elif op == 'where':expression = f'if {operands[0]} != i0 {{ {operands[1]} }} else {{ {operands[2]} }}'
            else:expression = f'{operands[0]} {symbols[op]} {operands[1]}'
            name = f'v{counter}';counter += 1
            source += f'    {name}: [R]/i32 = tk.Elementwise(\n'
            source += ''.join(f'        %{i} = read({param})\n' for i,param in enumerate(parameters))
            source += f'        {output} = ve.exec({expression})\n        write.to([R]/i32)\n    )\n'
            emitted.append(name)
        result = [emitted[a.index] if isinstance(a,_Ref) else a for a in outputs]
        state = result[:5]
        source += f'    out{column}: [R, One]/i32 = reshape({result[5]})\n'
        results.append(f'out{column}')
    joined = 'concat(['+', '.join(results)+'])' if width > 1 else f'reshape({results[0]})'
    source += f'    joined: [R, C]/i32 = {joined}\n'
    source += '    copied: [R, C]/i32 = tk.TensorOperation(\n        %0 = read(joined)\n        write.to([R, C]/i32)\n    )\n'
    source += '    floats: [R, C]/f32 = transmute(copied)\n'
    source += f'    y: {typed(axes,"f32")} = reshape(floats)\n'
    if stateful:
        for i,value in enumerate(state):
            source += f'    stateout{i}: [One, R]/i32 = reshape({value})\n'
        source += '    statejoined: [Five, R]/i32 = concat(['+', '.join(f'stateout{i}' for i in range(5))+'])\n'
        source += '    finalstate: [Five, R]/i32 = tk.TensorOperation(\n        %0 = read(statejoined)\n        write.to([Five, R]/i32)\n    )\n'
        source += '    return y, finalstate\n'
        return IntegerChunkProgram(source,checked.shape,(5,rows),checked.dim)
    source += '    return y\n'
    return PrefixScanProgram(source,checked.shape,checked.dim,'software_fp64')


def build_integer_prefix_scan(spec, attrs):
    return _build_integer_program(spec,attrs,False)


def build_integer_prefix_chunk(spec, attrs):
    """Two-output candidate; caller must prove the private state's provenance."""
    return _build_integer_program(spec,attrs,True)


def build_packed_integer_add(rows=16):
    """One unqualified add, packing arithmetic between condition boundaries.

    Raw TCL and the public Python checker both require conditions to consume
    materialized tactic inputs. Every such boundary is retained mechanically.
    This prototype returns one FP32 prefix, not the next private state.
    """
    if type(rows) is not int or not 1 <= rows <= 256:
        raise ValueError('packed add research requires1..256 rows')
    graph,outputs = integer_add_graph()
    output = outputs[-1]
    needed = set()
    def visit(ref):
        if not isinstance(ref,_Ref) or ref.index in needed:return
        needed.add(ref.index)
        for arg in graph.nodes[ref.index][1]:visit(arg)
    visit(output)
    roots = {output.index}
    for i in needed:
        op,args = graph.nodes[i]
        if op in ('eq','lt'):roots.update(a.index for a in args if isinstance(a,_Ref))
        if op == 'where' and isinstance(args[0],_Ref):roots.add(args[0].index)
    roots = {i for i in roots if graph.nodes[i][0] != 'input'}
    source = f'''def packed_integer_add<R={rows}, Five=5, One=1>(
    x: [R]/f32,
    state: [Five, R]/i32,
    One: Axis
) -> [R]/f32:
    assert R == {rows}
    assert Five == 5
    assert One == 1
    words: [R]/i32 = transmute(x)
'''
    for i in range(5):
        source += f'    statepart{i}: [One, R]/i32 = slice(state, Five, {i})\n'
        source += f'    statein{i}: [R]/i32 = reshape(statepart{i})\n'
    bindings = dict(zip(('word','hi','lo','exponent','sign','special'),['words']+[f'statein{i}' for i in range(5)]))
    materialized = {i:bindings[args[0]] for i,(op,args) in enumerate(graph.nodes) if op == 'input'}
    symbols = {'add':'+_fxp','sub':'-_fxp','and':'&_i','or':'|_i','shl':'<<','shr':'>>>'}
    for root in sorted(roots):
        reads,operations,local,known = [],[],{},{}
        serial = [0]
        def register():
            value = '%'+str(serial[0]);serial[0] += 1;return value
        def emit(ref):
            if type(ref) is int:return 'i'+str(ref)
            if ref.index in known:return known[ref.index]
            if ref.index in materialized:
                name = materialized[ref.index]
                if name not in local:
                    local[name] = register();reads.append(f'        {local[name]} = read({name})\n')
                return local[name]
            op,args = graph.nodes[ref.index]
            args = [emit(a) for a in args]
            if op in ('eq','lt'):
                expression = f'if {args[0]} '+('== ' if op == 'eq' else '< ')+f'{args[1]} {{ i1 }} else {{ i0 }}'
            elif op == 'where':expression = f'if {args[0]} != i0 {{ {args[1]} }} else {{ {args[2]} }}'
            else:expression = f'{args[0]} {symbols[op]} {args[1]}'
            out = register();operations.append(f'        {out} = ve.exec({expression})\n');known[ref.index] = out
            return out
        emit(_Ref(root))
        name = 'packed'+str(root)
        source += f'    {name}: [R]/i32 = tk.Elementwise(\n'+''.join(reads+operations)
        source += '        write.to([R]/i32)\n    )\n'
        materialized[root] = name
    source += f'    reinterpreted: [R]/f32 = transmute({materialized[output.index]})\n'
    source += '    y: [R]/f32 = tk.TensorOperation(\n        %0 = read(reinterpreted)\n        write.to([R]/f32)\n    )\n    return y\n'
    return PrefixScanProgram(source,(rows,),0,'packed_add_condition_segments')
