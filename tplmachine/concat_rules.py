"""Static dense concatenation through the public TCL concat operation.

Pack prefix/suffix dimensions into rank three before concatenation, materialize
the value, then restore the exact output ABI. No dtype promotion or tensor values.
"""
from dataclasses import dataclass
from math import prod

from .tcl_layout import _strides


TARGETS = {"aten.cat.default": "concat"}
DTYPES = {"bfloat16": "bf16", "float32": "f32"}


@dataclass(frozen=True)
class ConcatProgram:
    dsl: str
    shape: tuple
    dtype: str
    dim: int


def concat_request(node):
    """Flatten the static Tensor[] argument while retaining cat's dimension."""
    if str(node.target) not in TARGETS or not 1 <= len(node.args) <= 2:
        raise ValueError("unsupported concat overload/arity")
    if set(node.kwargs) - {"dim"} or len(node.args) == 2 and "dim" in node.kwargs:
        raise ValueError("unknown or duplicate concat attributes")
    tensors = node.args[0]
    if not isinstance(tensors, (list, tuple)) or not tensors:
        raise ValueError("concat requires a nonempty static tensor list")
    dim = node.args[1] if len(node.args) == 2 else node.kwargs.get("dim", 0)
    if type(dim) is not int:
        raise ValueError("concat requires a static integer dim")
    return list(tensors), {"dim": dim}


def build_concat(specs, attrs):
    if (not specs or not isinstance(attrs, dict) or set(attrs) - {"dim", "pack_suffix"}
            or type(attrs.get("pack_suffix", False)) is not bool):
        raise ValueError("unqualified concat attributes/arity")
    shapes = [tuple(spec["shape"]) for spec in specs]
    rank = len(shapes[0])
    dtype = specs[0]["dtype"]
    if (not 1 <= rank <= 5 or any(len(shape) != rank or
            any(type(n) is not int or n < 1 for n in shape) for shape in shapes)
            or type(dtype) is not str or dtype not in DTYPES
            or any(spec["dtype"] != dtype for spec in specs)):
        raise ValueError("concat needs positive static rank 1..5 tensors of one BF16/FP32 dtype; no implicit casts")
    for spec, shape in zip(specs, shapes):
        strides = tuple(spec["stride"])
        if (len(strides) != rank or any(type(n) is not int for n in strides)
                or any(size != 1 and stride != expected
                       for size, stride, expected in zip(shape, strides, _strides(shape)))):
            raise ValueError("concat requires dense inputs; pack views explicitly")
    dim = attrs.get("dim", 0)
    if type(dim) is not int or not -rank <= dim < rank:
        raise ValueError("concat requires one static in-range dim")
    dim %= rank
    if any(any(shape[i] != shapes[0][i] for i in range(rank) if i != dim) for shape in shapes):
        raise ValueError("concat non-concatenated dimensions must match")
    output = tuple(sum(shape[i] for shape in shapes) if i == dim else shapes[0][i] for i in range(rank))
    # Bound inputs, virtual concatenation and the materialized output conservatively.
    working_bytes = (sum(prod(shape) for shape in shapes) + 2 * prod(output)) * {"bfloat16": 2, "float32": 4}[dtype]
    if working_bytes > 128 << 20:
        raise ValueError("concat working-set budget exceeds 128 MiB")

    prefix, suffix = prod(shapes[0][:dim]), prod(shapes[0][dim+1:])
    sizes = {f"A{i}": n for i, n in enumerate(shapes[0]) if i != dim}
    sizes.update({f"C{i}": shape[dim] for i, shape in enumerate(shapes)})
    if attrs.get("pack_suffix") and suffix > 1:
        # Dense suffix dimensions are consecutive within every concatenated block.
        # Treat them as one axis to avoid the rank-three concat tactic search.
        extra = {"P": prefix, "C": output[dim]}
        extra.update({f"T{i}": shape[dim] * suffix for i, shape in enumerate(shapes)})
        extra["F"] = output[dim] * suffix
        packed_inputs = [["P", f"T{i}"] for i in range(len(specs))]
        packed_output = ["P", "F"]
    else:
        extra = {"P": prefix, "S": suffix, "C": output[dim]}
        packed_inputs = [["P", f"C{i}", "S"] for i in range(len(specs))]
        packed_output = ["P", "C", "S"]
    sizes.update(extra)
    typed = lambda axes: "[" + ", ".join(axes) + "]/" + DTYPES[dtype]
    axes = lambda cat: [cat if i == dim else f"A{i}" for i in range(rank)]
    parameters = [f"    p{i}: {typed(axes(f'C{i}'))}" for i in range(len(specs))]
    parameters += [f"    {name}: Axis" for name in extra]
    source = "def concat<" + ", ".join(f"{name}={size}" for name, size in sizes.items())
    source += ">(\n" + ",\n".join(parameters) + "\n) -> " + typed(axes("C")) + ":\n"
    source += "".join(f"    assert {name} == {size}\n" for name, size in sizes.items())
    for i, packed_axes in enumerate(packed_inputs):
        source += f"    v{i}: {typed(packed_axes)} = reshape(p{i})\n"
    packed = typed(packed_output)
    joined = "concat([" + ", ".join(f"v{i}" for i in range(len(specs))) + "])" if len(specs) > 1 else "reshape(v0)"
    source += f"""    joined: {packed} = {joined}
    copied: {packed} = tk.TensorOperation(
        %0 = read(joined)
        write.to({packed})
    )
    y: {typed(axes('C'))} = reshape(copied)
    return y
"""
    return ConcatProgram(source, output, dtype, dim)


def compile_concat(specs, attrs, *, artifact_root=None):
    from .tcl_compiler import compile_source

    program = build_concat(specs, attrs)
    base = {
        "inputs": [dict(spec, name=f"p{i}", kind="user_input", user_index=i) for i, spec in enumerate(specs)],
        "outputs": [{"name": "y", "shape": list(program.shape), "dtype": program.dtype,
                     "stride": list(_strides(program.shape))}],
        "source_identity": {"kind": "public-concat-family", "dim": program.dim},
        "tcl_rule": "dense_concat_packed_v1",
    }
    return compile_source(program.dsl, base, artifact_root=artifact_root).contract
