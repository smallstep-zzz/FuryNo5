"""Shape-polymorphic rule family, specialized to exact static SDK ABIs.

No tensor values, implicit BF16 downcasts, model names or host arithmetic.
"""
from dataclasses import dataclass
from math import prod

TARGETS = {"aten.add.Tensor": "add", "aten.sub.Tensor": "sub",
           "aten.mul.Tensor": "mul", "aten.neg.default": "neg",
           "aten.relu.default": "relu"}
DTYPES = {"bfloat16": "bf16", "float32": "f32"}

@dataclass(frozen=True)
class PointwiseProgram:
    dsl: str
    shape: tuple
    dtype: str


def build_pointwise(operation, specs, attrs=None):
    attrs = attrs or {}
    arity = 1 if operation in ("neg", "relu") else 2
    if operation not in TARGETS.values() or len(specs) != arity:
        raise ValueError("unsupported pointwise operation/arity")
    if set(attrs) - ({"alpha"} if operation in ("add", "sub") else set()) or attrs.get("alpha", 1) != 1:
        raise ValueError("pointwise alpha must be one; no silent change of arithmetic")
    shapes = [tuple(s["shape"]) for s in specs]
    if any(not 1 <= len(s) <= 5 or any(type(n) is not int or n <= 0 for n in s) for s in shapes):
        raise ValueError("pointwise requires positive static rank 1..5")
    if any(s["dtype"] not in DTYPES for s in specs):
        raise ValueError("pointwise requires BF16/FP32; integer arithmetic needs a separate precision contract")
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
    dtype = "float32" if any(s["dtype"] == "float32" for s in specs) else "bfloat16"
    if (sum(prod(s)*4 for s in shapes) + prod(output)*4) > 128 << 20:
        raise ValueError("pointwise working-set budget exceeds 128 MiB")
    sizes = {f"A{i}": n for i, n in enumerate(output)}
    target = list(sizes); parameters = []; lines = []; values = []; in_axes = set()
    def typed(axes, dt): return "[" + ", ".join(axes) + "]/" + DTYPES[dt]
    for i, (spec, shape) in enumerate(zip(specs, shapes)):
        offset = rank-len(shape); axes = []; kept = []
        for j, n in enumerate(shape):
            a = target[offset+j]
            if n == output[offset+j]: kept.append(a)
            else:
                a = f"S{i}_{j}"; sizes[a] = 1
            axes.append(a)
        in_axes.update(axes)
        parameters.append(f"    p{i}: {typed(axes, spec['dtype'])}")
        value = f"p{i}"
        if axes != kept:
            value = f"b{i}"; lines.append(f"    {value}: {typed(kept, spec['dtype'])} = reshape(p{i})")
        values.append(value)
    parameters += [f"    {a}: Axis" for a in sizes if a not in in_axes]
    body = [f"        %{i} = read({v})" for i,v in enumerate(values)]
    expr = {"add":"%0 + %1", "sub":"%0 - %1", "mul":"%0 * %1",
            "neg":"neg_f %0", "relu":"if %0 < f0.0 { f0.0 } else { %0 }"}[operation]
    body += [f"        %{len(values)} = ve.exec({expr})", f"        write.to({typed(target,dtype)})"]
    lines.append(f"    y: {typed(target,dtype)} = tk.Elementwise(\n" + "\n".join(body) + "\n    )")
    source = "def pointwise<" + ", ".join(f"{a}={n}" for a,n in sizes.items()) + ">(\n" + ",\n".join(parameters) + f"\n) -> {typed(target,dtype)}:\n"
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
