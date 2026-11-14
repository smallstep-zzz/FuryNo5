"""Shape-polymorphic rule family, specialized to exact static SDK ABIs.

No tensor values, implicit BF16 downcasts, model names or host arithmetic.
"""
from dataclasses import dataclass
from math import prod,isfinite

TARGETS = {"aten.add.Tensor": "add", "aten.sub.Tensor": "sub",
           "aten.mul.Tensor": "mul", "aten.div.Tensor": "div",
           "aten.div.Scalar": "div", "aten.neg.default": "neg",
           "aten.relu.default": "relu", "aten.silu.default":"silu", "aten.sigmoid.default":"sigmoid", "aten.rsqrt.default":"rsqrt",
           "aten.gelu.default":"gelu", "aten.pow.Tensor_Scalar":"square",
           "aten.add.Scalar":"add", "aten.sub.Scalar":"sub", "aten.mul.Scalar":"mul", "aten._to_copy.default": "cast", "aten.to.dtype": "cast", "aten.type_as.default":"cast"}
DTYPES = {"bfloat16": "bf16", "float32": "f32"}
# Public to_f31 consumes i32; i64 needs a separate verified conversion.
INTEGER_DTYPES = {"int32": "i32"}
# SDK2026.4 exp flushes subnormal outputs in the strict NPU probe. Keep its
# candidate callable for research, but never select it in normal graph lowering.
# Standalone sin/cos also failed finite-input NPU accuracy; range/port behavior
# needs a validated common rule before either primitive becomes a default.
RESEARCH_TARGETS = {"aten.exp.default":"exp", "aten.sin.default":"sin", "aten.cos.default":"cos"}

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
    arity = 1 if operation in ("neg", "relu", "cast", "rsqrt", "gelu", "square", "silu", "sigmoid", "exp", "sin", "cos") or has_scalar else 2
    if operation not in set(TARGETS.values())|set(RESEARCH_TARGETS.values()) or len(specs) != arity:
        raise ValueError("unsupported pointwise operation/arity")
    if operation=="cast":
        if set(attrs)!={"dtype"} or attrs["dtype"] not in DTYPES:
            raise ValueError("cast requires explicit BF16/FP32 dtype only")
    else:
        allowed={"alpha"} if operation in ("add","sub") else set()
        if operation in ("add","sub","mul","div"):allowed.add("scalar")
        if set(attrs)-allowed or attrs.get("alpha",1)!=1:
            raise ValueError("unqualified pointwise attributes")
        if has_scalar and (type(scalar) not in (int,float) or abs(scalar)>3.4028234663852886e38 or not isfinite(scalar)):
            raise ValueError("scalar requires a finite FP32-representable Python number")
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
    if operation in ('sin','cos') and any(s['dtype']!='float32' for s in specs):
        raise ValueError('trigonometric candidates currently require explicit FP32 input/output')
    if operation == "div" and any(s["dtype"] != "float32" for s in specs):
        raise ValueError("true division requires FP32 operands")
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
    expr = {"add":f"{lhs} + {rhs}", "sub":f"{lhs} - {rhs}", "mul":f"{lhs} * {rhs}", "div":f"{lhs} / {rhs}",
            "square":"%0 * %0", "rsqrt":"%0",
            "gelu":"%0", "silu":"%0", "sigmoid":"%0", "cast":"%0", "exp":"exp %0", "sin":"sin %0", "cos":"cos %0", "neg":"neg_f %0", "relu":"if %0 < f0.0 { f0.0 } else { %0 }"}[operation]
    if has_scalar:expr=expr.replace('%1','f'+repr(float(scalar)))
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
    elif operation=="cast" and integers:body.append("        %1 = ve.exec(%0 to_f31)")
    elif operation!="cast":body.append(f"        %{len(values)} = ve.exec({expr})")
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
    lines.append(f"    {value}: {typed(target,dtype)} = tk.{tactic}(\n" + "\n".join(body) + "\n    )")
    if drop:
        lines.append(f"    y: {typed(output_axes,dtype)} = reshape(packed)")
    source = "def pointwise<" + ", ".join(f"{a}={n}" for a,n in sizes.items()) + ">(\n" + ",\n".join(parameters) + f"\n) -> {typed(output_axes,dtype)}:\n"
    source += "".join(f"    assert {a} == {n}\n" for a,n in sizes.items()) + "\n".join(lines) + "\n    return y\n"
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


def pointwise_request(node):
    """Canonicalize equivalent Torch overloads before generating one TCL family."""
    operation=(TARGETS|RESEARCH_TARGETS)[str(node.target)]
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
    if operation!='cast':
        attrs=dict(node.kwargs)
        if operation in ('add','sub','mul','div') and len(node.args)==2 and type(node.args[1]) in (int,float):
            attrs['scalar']=node.args[1];return [node.args[0]],attrs
        return list(node.args),attrs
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
