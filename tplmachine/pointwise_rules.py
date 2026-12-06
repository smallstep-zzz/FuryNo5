"""Shape-polymorphic rule family, specialized to exact static SDK ABIs.

No tensor values, implicit BF16 downcasts, model names or host arithmetic.
"""
from dataclasses import dataclass
from math import frexp,prod,isfinite
from .floating_bits import HYPERBOLIC, INVERSE_TRIG

_ROUNDING = {'ceil', 'floor', 'round', 'trunc'}

TARGETS = {"aten.add.Tensor": "add", "aten.sub.Tensor": "sub",
           "aten.mul.Tensor": "mul", "aten.neg.default": "neg",
           "aten.div.Tensor": "div", "aten.div.Scalar": "div",
           "aten.div.Tensor_mode": "div", "aten.div.Scalar_mode": "div",
           "aten.rsub.Scalar": "rsub", "aten.abs.default": "abs", "aten.sign.default": "sign",
           "aten.clamp.default": "clamp", "aten.clamp_min.default": "clamp",
           "aten.clamp_max.default": "clamp", "aten.log.default": "log", "aten.log2.default": "log2",
           "aten.log10.default": "log10",
           "aten.expm1.default": "expm1", "aten.log1p.default": "log1p",
           "aten.fmod.Scalar":"fmod", "aten.remainder.Scalar":"remainder",
           "aten.sqrt.default": "sqrt", "aten.erf.default": "erf", "aten.reciprocal.default": "reciprocal",
           "aten.tanh.default": "tanh", "aten.hardtanh.default": "clamp",
           "aten.leaky_relu.default": "leaky_relu", "aten.elu.default": "elu",
           "aten.relu.default": "relu", "aten.silu.default":"silu", "aten.sigmoid.default":"sigmoid", "aten.rsqrt.default":"rsqrt",
           "aten.gelu.default":"gelu", "aten.pow.Tensor_Scalar":"square",
           "aten.pow.Scalar":"exp2",
           "aten.add.Scalar":"add", "aten.sub.Scalar":"sub", "aten.mul.Scalar":"mul", "aten._to_copy.default": "cast", "aten.to.dtype": "cast", "aten.type_as.default":"cast"}
TARGETS.update({f'aten.{op}.default': op for op in sorted(_ROUNDING | HYPERBOLIC | INVERSE_TRIG)})
DTYPES = {"bfloat16": "bf16", "float32": "f32"}
_FP32_MAX = 3.4028234663852886e38
_FP32_TINY = 2**-126
_FP32_EPSILON = 2**-23
# Public to_f31 consumes i32; i64 needs a separate verified conversion.
# int8 is the stored form of weight-only int8 quantization (q.to(bf16) * scale in the graph);
# its cast to BF16/FP32 was checked on NPU against the CPU reference (Qwen4-35B-A3B experts, bench in FuryFast).
INTEGER_DTYPES = {"int32": "i32", "int8": "i8"}
# SDK2026.4 exp flushes subnormal outputs in the strict NPU probe. Keep its
# candidate callable for research, but never select it in normal graph lowering.
# Standalone sin/cos also failed finite-input NPU accuracy; range/port behavior
# needs a validated common rule before either primitive becomes a default.
RESEARCH_TARGETS = {"aten.exp.default":"exp", "aten.sin.default":"sin", "aten.cos.default":"cos"}

_UNARY = frozenset(("neg", "relu", "cast", "rsqrt", "gelu", "square", "silu",
                    "sigmoid", "exp", "sin", "cos", "abs", "sign", "clamp", "log", "log2", "log10",
                    "sqrt", "erf", "reciprocal", "tanh", "leaky_relu", "elu",
                    "expm1", "log1p", "exp2")) | _ROUNDING | HYPERBOLIC | (INVERSE_TRIG-{'atan2'})


def _finite_fp32_literal(value):
    return type(value) in (int, float) and abs(value) <= _FP32_MAX and isfinite(value)


def _floating_literal(value):
    if not _finite_fp32_literal(value):
        raise ValueError("scalar requires a finite FP32-representable Python number")
    return 'f' + repr(float(value))

@dataclass(frozen=True)
class PointwiseProgram:
    dsl: str
    shape: tuple
    dtype: str


def _cross_broadcast(operand_axes, output_axes):
    """Match the public EDSL's rank-growing binary EinsumByVe case."""
    full=set(output_axes)
    return (len(operand_axes)==2 and all(set(axes)<full for axes in operand_axes)
            and set(operand_axes[0])|set(operand_axes[1])==full)


def build_pointwise(operation, specs, attrs=None):
    attrs = attrs or {}
    scalar=attrs.get("scalar") if "scalar" in attrs else None
    has_scalar="scalar" in attrs
    arity = 1 if operation in _UNARY or has_scalar else 2
    if operation not in set(TARGETS.values())|set(RESEARCH_TARGETS.values()) or len(specs) != arity:
        raise ValueError("unsupported pointwise operation/arity")
    if operation=="cast":
        if set(attrs)!={"dtype"} or attrs["dtype"] not in DTYPES:
            raise ValueError("cast requires explicit BF16/FP32 dtype only")
    elif operation == "clamp":
        if not attrs or set(attrs) - {"min", "max"}:
            raise ValueError("clamp needs static scalar bounds")
        for value in attrs.values():
            _floating_literal(value)
    elif operation in ('log', 'log2', 'log10'):
        if (attrs != {'guarded_log': True}
                and (operation == 'log10' or attrs != {'proved_positive': True})):
            raise ValueError('log requires IEEE guards or a graph-proved positive normal FP32 input')
    elif operation in ('leaky_relu', 'elu'):
        if set(attrs) != {'coefficient'}:
            raise ValueError('activation needs a static coefficient')
        _floating_literal(attrs['coefficient'])
    elif operation in ('fmod','remainder'):
        if (set(attrs)!={'scalar'} or not _finite_fp32_literal(scalar) or not 2.**-100<=scalar<=2.**100
                or frexp(scalar)[0] != .5):
            raise ValueError('scalar modulus needs a bounded positive power-of-two divisor')
    else:
        allowed={"alpha"} if operation in ("add","sub","rsub") else set()
        if operation in ("add","sub","rsub","mul","div"):allowed.add("scalar")
        if operation == "div" and attrs.get("rounding_mode") == "trunc":
            allowed.add("rounding_mode")
        if set(attrs)-allowed or attrs.get("alpha",1)!=1:
            raise ValueError("unqualified pointwise attributes")
        if has_scalar:
            _floating_literal(scalar)
        if operation == "rsub" and not has_scalar:
            raise ValueError("reverse subtraction requires a finite scalar")
    shapes = [tuple(s["shape"]) for s in specs]
    if any(not 1 <= len(s) <= 8 or any(type(n) is not int or n <= 0 for n in s) for s in shapes):
        raise ValueError("pointwise requires positive static rank 1..8")
    integers = [i for i, s in enumerate(specs) if s["dtype"] in INTEGER_DTYPES]
    integer_promotion = (operation in ("add", "sub", "mul") and not has_scalar and len(integers) == 1
                         and all(s["dtype"] in DTYPES | INTEGER_DTYPES for s in specs)
                         and prod(shapes[integers[0]]) > 1)
    if (any(s["dtype"] not in DTYPES | INTEGER_DTYPES for s in specs)
            or integers and not (operation == "cast" or integer_promotion)):
        raise ValueError("pointwise requires BF16/FP32; int32 needs an explicit cast or nonscalar mixed add/sub/mul")
    if operation=='atan2' and specs[0]['dtype']!=specs[1]['dtype']:
        raise ValueError('atan2 requires explicitly matched floating operand dtypes')
    if operation=='atan2' and shapes[0]!=shapes[1]:
        raise ValueError('atan2 requires explicit packing to a common shape')
    if operation in ('sinh','cosh') and specs[0]['dtype']=='float32':
        raise ValueError('FP32 hyperbolic overflow differs from Torch vector semantics')
    if (operation in ('sin','cos','div','rsub','abs','sign') or attrs.get('proved_positive')) and any(s['dtype']!='float32' for s in specs):
        raise ValueError('operation currently requires explicit FP32 input/output')
    for s, shape in zip(specs, shapes):
        expected = 1
        for size, stride in zip(reversed(shape), reversed(s["stride"])):
            if size != 1 and stride != expected:
                raise ValueError("pointwise needs dense inputs; pack views explicitly")
            expected *= size
        if len(s["stride"]) != len(shape):
            raise ValueError("pointwise stride rank mismatch")
    rank = max(map(len, shapes)); padded = [(1,)*(rank-len(s))+s for s in shapes]
    output = tuple(max(ns) for ns in zip(*padded))
    if any(n not in (1, o) for s in padded for n, o in zip(s, output)):
        raise ValueError("incompatible PyTorch broadcasting dimensions")
    # Strip only axes that cannot affect addressing or broadcasting.
    drop = {i for i, n in enumerate(output) if n == 1} if rank > 5 else set()
    if not 1 <= rank - len(drop) <= 5:
        raise ValueError("pointwise requires one to five axes after removing shared singleton axes")
    dtype = "float32" if any(s["dtype"] == "float32" for s in specs) else "bfloat16"
    if operation=="cast":dtype=attrs["dtype"]
    working = sum(prod(shape) * 4 for shape in shapes) + prod(output) * 4
    if integer_promotion:working += prod(shapes[integers[0]]) * 4
    if working > 128 << 20:
        raise ValueError("pointwise working-set budget exceeds 128 MiB")
    sizes = {f"A{i}": n for i, n in enumerate(output)}
    output_axes = list(sizes)
    target = [axis for i, axis in enumerate(output_axes) if i not in drop]
    parameters = []; lines = []; values = []; in_axes = set(); operand_axes = []
    def typed(axes, dt): return "[" + ", ".join(axes) + "]/" + (DTYPES | INTEGER_DTYPES)[dt]
    for i, (spec, shape) in enumerate(zip(specs, shapes)):
        offset = rank-len(shape); axes = []; kept = []
        for j, n in enumerate(shape):
            a = output_axes[offset+j]
            if n == output[offset+j]:
                if offset+j not in drop:
                    kept.append(a)
            else:
                a = f"S{i}_{j}"; sizes[a] = 1
            axes.append(a)
        in_axes.update(axes)
        parameters.append(f"    p{i}: {typed(axes, spec['dtype'])}")
        value = f"p{i}"
        if axes != kept:
            value = f"b{i}"; lines.append(f"    {value}: {typed(kept, spec['dtype'])} = reshape(p{i})")
        if integer_promotion and i in integers:
            # Torch rounds a nonscalar integer tensor to the common dtype
            # before arithmetic; final-output rounding alone differs.
            promoted = f"c{i}"
            lines.append(f"    {promoted}: {typed(kept, dtype)} = tk.Elementwise(\n"
                         f"        %0 = read({value})\n"
                         f"        %1 = ve.exec(%0 to_f31)\n"
                         f"        write.to({typed(kept, dtype)})\n    )")
            value = promoted
        values.append(value)
        operand_axes.append(kept)
    parameters += [f"    {a}: Axis" for a in sizes if a not in in_axes]
    # Elementwise needs the full output geometry on its first read when the
    # other input broadcasts. Keep ABI parameters and arithmetic order intact.
    right_full = len(values) == 2 and operand_axes[0] != target and operand_axes[1] == target
    read_order = values[::-1] if right_full else values
    lhs, rhs = ("%1", "%0") if right_full else ("%0", "%1")
    body = [f"        %{i} = read({v})" for i,v in enumerate(read_order)]
    expr = {"add":f"{lhs} + {rhs}", "sub":f"{lhs} - {rhs}", "rsub":"%1 - %0",
            "mul":f"{lhs} * {rhs}", "div":f"{lhs} / {rhs}",
            "square":"%0 * %0", "rsqrt":"%0",
            "gelu":"%0", "silu":"%0", "sigmoid":"%0", "cast":"%0", "exp":"exp %0", "sin":"sin %0", "cos":"cos %0", "neg":"neg_f %0", "relu":"if %0 < f0.0 { f0.0 } else { %0 }",
            "sqrt":"sqrt %0", "erf":"erf %0", "reciprocal":"f1.0 / %0", "tanh":"tanh %0",
            }.get(operation)
    if operation == 'clamp' and 'min' in attrs and 'max' in attrs:
        bound = _floating_literal(attrs['min'])
        clamp_type = typed(target, dtype)
        lines.append(f'    lower: {clamp_type} = tk.Elementwise(\n'
                     f'        %0 = read({values[0]})\n'
                     f'        %1 = ve.exec(if %0 < {bound} {{ {bound} }} else {{ %0 }})\n'
                     f'        write.to({clamp_type})\n    )')
        body = ['        %0 = read(lower)']
        attrs = {'max': attrs['max']}
    if has_scalar and expr is not None:expr=expr.replace('%1',_floating_literal(scalar))
    if operation in ('gelu','silu'):
        body.append(f'        %1 = read({values[0]})')
        # The VE's erf branch uses mainstream1; retain two VE reads
        # from one ABI value. This is not a second user input or a CPU copy.
    if operation=='gelu':
        body += ['        %2 = ve.exec(%1 * f0.7071067811865476)',
                 '        %3 = ve.exec(erf %2)',
                 '        %4 = ve.exec(%3 + f1.0)',
                 '        %5 = ve.exec(%0 * f0.5)',
                 '        %6 = ve.exec(%5 * %4)']
    elif operation=='silu':
        body += ['        %2 = ve.exec(neg_f %1)','        %3 = ve.exec(exp %2)',
                 '        %4 = ve.exec(%3 + f1.0)','        %5 = ve.exec(%0 / %4)']
    elif operation=='sigmoid':
        body += ['        %1 = ve.exec(neg_f %0)','        %2 = ve.exec(exp %1)',
                 '        %3 = ve.exec(%2 + f1.0)','        %4 = ve.exec(f1.0 / %3)']
    elif operation=='rsqrt':
        body += ['        %1 = ve.exec(sqrt %0)','        %2 = ve.exec(f1.0 / %1)']
    elif operation == 'leaky_relu':
        coefficient = _floating_literal(attrs['coefficient'])
        body += [f'        %1 = ve.exec(%0 * {coefficient})',
                 '        %2 = ve.exec(if %0 > f0.0 { %0 } else { %1 })']
    elif operation == 'elu':
        coefficient = _floating_literal(attrs['coefficient'])
        body += ['        %1 = ve.exec(exp %0)',
                 '        %2 = ve.exec(%1 - f1.0)',
                 f'        %3 = ve.exec(%2 * {coefficient})',
                 '        %4 = ve.exec(if %0 <= f0.0 { %3 } else { %0 })']
    elif operation == 'abs':
        body += ['        %1 = ve.exec(neg_f %0)',
                 '        %2 = ve.exec(if %0 < f0.0 { %1 } else { %0 })',
                 '        %3 = ve.exec(if %0 == f0.0 { f0.0 } else { %2 })']
    elif operation == 'sign':
        body += ['        %1 = ve.exec(if %0 > f0.0 { f1.0 } else { f0.0 })',
                 '        %2 = ve.exec(if %0 < f0.0 { f-1.0 } else { %1 })']
    elif operation in ('log', 'log2') and attrs.get('proved_positive'):
        body += ['        %1 = ve.exec(if %0 < finf { %0 } else { f1.0 })',
                 '        %2 = ve.exec(log %1)',
                 '        %3 = ve.exec(if %0 < finf { %2 } else { %0 })']
        if operation == 'log2':
            body.append('        %4 = ve.exec(%3 * f1.4426950408889634)')
    elif operation == 'clamp':
        last = 0
        for name, comparison in (('min', '<'), ('max', '>')):
            if name in attrs:
                bound = _floating_literal(attrs[name])
                body.append(f'        %{last+1} = ve.exec(if %{last} {comparison} {bound} {{ {bound} }} else {{ %{last} }})')
                last += 1
    elif operation=="cast" and integers:body.append("        %1 = ve.exec(%0 to_f31)")
    elif expr is not None and operation!="cast":body.append(f"        %{len(values)} = ve.exec({expr})")
    body.append(f"        write.to({typed(target,dtype)})")
    # Pure floating copies preserve NaN payloads/subnormals without VE arithmetic.
    # Cross-dtype conversions retain their existing route and precision limits.
    if operation=="cast" and not integers and specs[0]["dtype"]==dtype:
        tactic="TensorOperation"
    elif _cross_broadcast(operand_axes,target):
        tactic="EinsumByVe"
    else:
        tactic="Interleaving" if operation in ("gelu","silu") else "Elementwise"
    value = "packed" if drop else "y"
    if operation in _ROUNDING:
        from .floating_bits import rounding_body
        instructions, value = rounding_body(operation, values[0], target, DTYPES[dtype])
        lines.extend(instructions)
    elif operation=='exp2':
        from .floating_bits import exp2_body
        instructions,value=exp2_body(values[0],target,DTYPES[dtype])
        lines.extend(instructions)
    elif attrs.get('guarded_log'):
        from .floating_bits import logarithm_body
        instructions, value = logarithm_body(operation, values[0], target, DTYPES[dtype])
        lines.extend(instructions)
    elif operation in ('expm1', 'log1p'):
        from .floating_bits import near_one_body
        instructions, value = near_one_body(operation, values[0], target, DTYPES[dtype])
        lines.extend(instructions)
    elif operation in HYPERBOLIC:
        from .floating_bits import hyperbolic_body
        instructions,value=hyperbolic_body(operation,values[0],target,DTYPES[dtype])
        lines.extend(instructions)
    elif operation in INVERSE_TRIG:
        from .floating_bits import inverse_trig_body
        instructions,value=inverse_trig_body(operation,values,target,DTYPES[dtype])
        lines.extend(instructions)
    elif operation in ('fmod','remainder'):
        from .floating_bits import power_of_two_modulus
        instructions,value=power_of_two_modulus(operation,values[0],target,DTYPES[dtype],scalar)
        lines.extend(instructions)
    else:
        lines.append(f"    {value}: {typed(target,dtype)} = tk.{tactic}(\n" + "\n".join(body) + "\n    )")
        if operation == 'div' and attrs.get('rounding_mode') == 'trunc':
            from .floating_bits import rounding_body
            instructions, value = rounding_body('trunc', value, target, DTYPES[dtype])
            lines.extend(instructions)
    if drop:
        lines.append(f"    y: {typed(output_axes,dtype)} = reshape({value})")
        value = 'y'
    source = "def pointwise<" + ", ".join(f"{a}={n}" for a,n in sizes.items()) + ">(\n" + ",\n".join(parameters) + f"\n) -> {typed(output_axes,dtype)}:\n"
    source += "".join(f"    assert {a} == {n}\n" for a,n in sizes.items()) + "\n".join(lines) + f"\n    return {value}\n"
    return PointwiseProgram(source, output, dtype)


def compile_pointwise(specs, attrs, *, artifact_root):
    from .tcl_compiler import compile_source
    from .tcl_layout import _strides
    program = build_pointwise(attrs["operation"], specs, attrs.get("attributes"))
    base = {"inputs": [dict(s, name=f"p{i}", kind="user_input", user_index=i) for i,s in enumerate(specs)],
            "outputs": [{"name":"y", "shape":list(program.shape), "dtype":program.dtype,
                         "stride":list(_strides(program.shape))}],
            "source_identity": {"kind":"public-pointwise-family", "operation":attrs["operation"]},
            "tcl_rule":"typed_broadcast_pointwise_v1"}
    return compile_source(program.dsl, base, artifact_root=artifact_root).contract


def legacy_pointwise(target, operands):
    """Keep qualified old BF16 add/ReLU and its closed-region fusion unchanged."""
    if target not in ("aten.add.Tensor", "aten.relu.default"):
        return False
    vals=[getattr(v,"meta",{}).get("val") for v in operands]
    return bool(vals) and all(v is not None and str(v.dtype)=="torch.bfloat16"
        and len(v.shape) in (2,3) and tuple(v.shape)==tuple(vals[0].shape) for v in vals)


def pointwise_attributes(operation, attributes):
    attrs=dict(attributes)
    if operation=='cast' and 'dtype' in attrs:
        attrs['dtype']=str(attrs['dtype']).removeprefix('torch.')
    return attrs


def _same_device_cast_attributes(node, attributes):
    """Drop only a redundant captured CPU device, never an actual transfer."""
    attrs=dict(attributes)
    if 'device' not in attrs:return attrs
    import torch
    if str(node.target)!='aten._to_copy.default' or type(attrs['device']) is not str and not isinstance(attrs['device'],torch.device):
        raise ValueError('cast device requires an explicit same-device CPU metadata contract')
    try:requested=torch.device(attrs['device'])
    except (TypeError,ValueError,RuntimeError):
        raise ValueError('cast device requires an explicit same-device CPU metadata contract') from None
    source=getattr(node.args[0],'meta',{}).get('val')
    output=getattr(node,'meta',{}).get('val')
    if (any(not isinstance(value,torch.Tensor) or value.layout!=torch.strided or value.device.type!='cpu'
            for value in (source,output)) or requested!=source.device or requested!=output.device):
        raise ValueError('cast device differs from captured strided CPU source/output metadata; transfers are not qualified')
    attrs.pop('device')
    return attrs


def _clamp_attributes(node):
    names = {'aten.clamp.default': ('min', 'max'),
             'aten.clamp_min.default': ('min',),
             'aten.clamp_max.default': ('max',),
             'aten.hardtanh.default': ('min_val', 'max_val')}[str(node.target)]
    positional = dict(zip(names, node.args[1:]))
    if (not 1 <= len(node.args) <= 1 + len(names)
            or set(node.kwargs) - set(names) or positional.keys() & node.kwargs.keys()):
        raise ValueError('clamp requires static scalar min/max')
    return {key: value for key, value in (positional | dict(node.kwargs)).items() if value is not None}


def _fp32_node(value, targets):
    return (getattr(value, 'op', None) == 'call_function' and str(value.target) in targets
            and str(getattr(value.meta.get('val'), 'dtype', '')) == 'torch.float32')


def _before_pack(value):
    while _fp32_node(value, ('aten.clone.default',)) and value.meta.get('tclmachine_layout_boundary'):
        value = value.args[0]
    return value


def _box_bounds(value, depth=4):
    """Give conservative finite bounds for the inverse-sigmoid box arithmetic."""
    value = _before_pack(value)
    if not depth or not _fp32_node(value, TARGETS):
        return float('-inf'), float('inf')
    target = str(value.target)
    if TARGETS[target] == 'clamp':
        attrs = _clamp_attributes(value)
        if not all(_finite_fp32_literal(bound) for bound in attrs.values()):
            return float('-inf'), float('inf')
        low, high = _box_bounds(value.args[0], depth - 1)
        if 'min' in attrs:
            bound = attrs['min']
            error = abs(bound) * _FP32_EPSILON
            low, high = max(low, bound - error), max(high, bound + error)
        if 'max' in attrs:
            bound = attrs['max']
            error = abs(bound) * _FP32_EPSILON
            low, high = min(low, bound - error), min(high, bound + error)
        return low, high
    if target == 'aten.rsub.Scalar' and len(value.args) == 2 and not value.kwargs and value.args[1] == 1:
        low, high = _box_bounds(value.args[0], depth - 1)
        a, b = 1 - high, 1 - low
        if not isfinite(a) or not isfinite(b):
            return float('-inf'), float('inf')
        return a - abs(a) * _FP32_EPSILON, b + abs(b) * _FP32_EPSILON
    return float('-inf'), float('inf')


def _proved_positive_log_input(operation, source):
    source = _before_pack(source)
    if operation == 'log2':
        if not _fp32_node(source, ('aten.add.Scalar', 'aten.add.Tensor')):
            return False
        return (len(source.args) == 2 and not source.kwargs
                and _fp32_node(_before_pack(source.args[0]), ('aten.abs.default',))
                and _finite_fp32_literal(source.args[1]) and source.args[1] >= 2 * _FP32_TINY)
    if (not _fp32_node(source, ('aten.div.Tensor', 'aten.div.Tensor_mode'))
            or len(source.args) != 2 or set(source.kwargs) - {'rounding_mode'}
            or source.kwargs.get('rounding_mode') is not None):
        return False
    a, b = _box_bounds(source.args[0]), _box_bounds(source.args[1])
    return (all(isfinite(bound) and bound >= _FP32_TINY for bound in (*a, *b))
            and a[0] / b[1] >= 2 * _FP32_TINY and a[1] / b[0] <= _FP32_MAX / 2)


def pointwise_request(node):
    """Canonicalize equivalent Torch overloads before generating one TCL family."""
    operation=(TARGETS|RESEARCH_TARGETS)[str(node.target)]
    if operation=='exp2':
        if len(node.args)!=2 or type(node.args[0]) not in (int,float) or node.args[0]!=2 or node.kwargs:
            raise ValueError('scalar power requires the exact base two')
        return [node.args[1]],{}
    if operation=='square':
        if len(node.args)!=2 or type(node.args[1]) not in (int,float) or node.args[1]!=2 or node.kwargs:
            raise ValueError('pow family currently qualifies exponent two only')
        return [node.args[0]],{}
    if operation=='gelu':
        attrs=dict(node.kwargs)
        if len(node.args)>1:attrs['approximate']=node.args[1]
        if len(node.args)>2 or set(attrs)-{'approximate'} or attrs.get('approximate','none')!='none':
            raise ValueError('GELU requires exact-mode contract')
        return [node.args[0]],{}
    if operation == 'clamp':
        attrs = _clamp_attributes(node)
        if str(node.target) == 'aten.hardtanh.default':
            attrs = {'min': attrs.get('min_val', -1.), 'max': attrs.get('max_val', 1.)}
            if (any(not _finite_fp32_literal(value) for value in attrs.values())
                    or attrs['min'] > attrs['max']):
                raise ValueError('hardtanh needs ordered finite bounds')
        return [node.args[0]], attrs
    if operation in ('leaky_relu', 'elu'):
        keys = ('negative_slope',) if operation == 'leaky_relu' else ('alpha', 'scale', 'input_scale')
        if not 1 <= len(node.args) <= len(keys)+1 or set(node.kwargs)-set(keys):
            raise ValueError('unqualified activation arguments')
        positionals = dict(zip(keys, node.args[1:]))
        if positionals.keys() & node.kwargs.keys():
            raise ValueError('duplicate activation arguments')
        values = positionals | dict(node.kwargs)
        if any(type(values.get(key, 1)) not in (int, float) or values.get(key, 1) != 1
               for key in ('scale', 'input_scale')):
            raise ValueError('ELU requires default input and output scales')
        return [node.args[0]], {'coefficient': values.get(keys[0], .01 if operation == 'leaky_relu' else 1.)}
    if operation in ('log', 'log2', 'log10'):
        if len(node.args) != 1 or node.kwargs:
            raise ValueError('log expects one dense tensor')
        bounded = operation != 'log10' and _proved_positive_log_input(operation, node.args[0])
        return [node.args[0]], {'proved_positive' if bounded else 'guarded_log': True}
    if operation!='cast':
        attrs=dict(node.kwargs)
        operands = list(node.args)
        if operation == 'div' and str(node.target).endswith('_mode'):
            if len(operands) == 3 and 'rounding_mode' not in attrs:
                attrs['rounding_mode'] = operands.pop()
            mode = attrs.pop('rounding_mode', None)
            if mode not in (None, 'trunc'):
                raise ValueError('floor division needs its separate remainder semantics')
            if mode == 'trunc':
                attrs['rounding_mode'] = mode
        if operation in ('add','sub','rsub','mul','div','fmod','remainder') and len(operands)==2 and type(operands[1]) in (int,float):
            attrs['scalar']=operands.pop()
        return operands,attrs
    attrs=dict(node.kwargs)
    if str(node.target)=='aten.type_as.default':
        import torch
        if len(node.args)!=2 or attrs:raise ValueError('type_as requires two tensor operands without attributes')
        values=[getattr(v,'meta',{}).get('val') for v in node.args]
        if any(not isinstance(v,torch.Tensor) or v.layout!=torch.strided or v.device.type!='cpu' for v in values):
            raise ValueError('type_as requires strided CPU tensor metadata')
        # Only the reference type affects the result; its values/shape are not kernel inputs.
        return [node.args[0]],pointwise_attributes(operation,{'dtype':values[1].dtype})
    if str(node.target)=='aten.to.dtype':
        keys=('dtype','non_blocking','copy','memory_format')
        if len(node.args)>5:raise ValueError('unknown to.dtype attributes')
        positional=dict(zip(keys,node.args[1:]))
        if set(attrs)&set(positional):raise ValueError('duplicate cast attributes')
        attrs=positional|attrs
    elif len(node.args)!=1:raise ValueError('cast requires one tensor')
    if attrs.pop('non_blocking',False) is not False:raise ValueError('asynchronous cast is not qualified')
    copy=attrs.pop('copy',False)
    if type(copy) is not bool:raise ValueError('copy must be static bool')
    memory_format=attrs.pop('memory_format',None)
    if memory_format is not None and str(memory_format) not in ('torch.preserve_format','torch.contiguous_format'):
        raise ValueError('cast memory format not qualified')
    attrs=_same_device_cast_attributes(node,attrs)
    return [node.args[0]],pointwise_attributes(operation,attrs)
