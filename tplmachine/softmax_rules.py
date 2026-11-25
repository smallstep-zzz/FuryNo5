"""Stable FP32 softmax through the public TCL reduce-and-reuse pipeline.

The instruction spelling follows the installed public ``furiosa.tcl.examples
.softmax`` example, emitted with ``tcl.Kernel.from_edsl``. No tensor values or
model-specific branches participate in this static ABI specialization.
NaN/Inf behavior follows the public max/subtract/exp/divide operations; an
all-negative-infinity row retains the NaNs from subtracting its own maximum.
"""
from dataclasses import dataclass
from math import prod

from .tcl_layout import _strides


TARGETS = {"aten.softmax.int": "softmax", "aten._softmax.default": "softmax",
           "aten._safe_softmax.default": "softmax"}
DTYPES = {"bfloat16": "bf16", "float32": "f32"}


@dataclass(frozen=True)
class SoftmaxProgram:
    dsl: str
    shape: tuple
    dtype: str


def attributes(node):
    """Read either exact ATen overload without discarding precision options."""
    target = str(node.target)
    if target not in TARGETS or not 1 <= len(node.args) <= 3:
        raise ValueError("unsupported softmax overload/arity")
    safe = target == "aten._safe_softmax.default"
    precision = "half_to_float" if target == "aten._softmax.default" else "dtype"
    positional = dict(zip(("dim", precision), node.args[1:]))
    if set(node.kwargs) - {"dim", precision} or set(positional) & set(node.kwargs):
        raise ValueError("unknown or duplicate softmax attributes")
    attrs = positional | dict(node.kwargs)
    if "dim" not in attrs or (precision == "half_to_float" and precision not in attrs):
        raise ValueError("softmax requires explicit dim and _softmax half_to_float")
    if attrs.get("dtype") is not None:
        attrs["dtype"] = str(attrs["dtype"]).removeprefix("torch.")
    if safe:
        attrs["safe"] = True
    return attrs


def softmax_request(node):
    attrs = attributes(node)
    return [node.args[0]], attrs


def build_softmax(specs, attrs):
    """Build one public TCL function with stable, FP32 intermediate arithmetic.

    ``dtype`` has softmax.int semantics: convert the input before softmax.
    Thus an explicit FP32-to-BF16 request needs a materialized BF16 rounding
    before the FP32 compute fetch. ``half_to_float=True`` needs float16 input,
    which has no qualified ABI in this family.
    """
    if (len(specs) != 1 or not isinstance(attrs, dict)
            or set(attrs) - {"dim", "dtype", "half_to_float", "safe"}
            or "dim" not in attrs or {"dtype", "half_to_float"} <= set(attrs)):
        raise ValueError("unqualified softmax attributes/arity")
    spec = specs[0]
    shape = tuple(spec["shape"])
    strides = tuple(spec["stride"])
    input_dtype = spec["dtype"]
    dtype = input_dtype if attrs.get("dtype") is None else attrs["dtype"]
    if (not 1 <= len(shape) <= 5 or any(type(n) is not int or n < 1 for n in shape)
            or type(input_dtype) is not str or input_dtype not in DTYPES
            or type(dtype) is not str or dtype not in DTYPES
            or len(strides) != len(shape)
            or any(type(n) is not int for n in strides)
            or any(n != 1 and actual != expected
                   for n, actual, expected in zip(shape, strides, _strides(shape)))):
        raise ValueError("softmax needs positive static dense rank 1..5 BF16/FP32 tensors")
    dim = attrs["dim"]
    if type(dim) is not int or not -len(shape) <= dim < len(shape):
        raise ValueError("softmax requires one static in-range dim")
    if "half_to_float" in attrs:
        if type(attrs["half_to_float"]) is not bool or attrs["half_to_float"]:
            raise ValueError("softmax half_to_float requires a separately qualified float16 input ABI")
    safe = attrs.get("safe", False)
    if type(safe) is not bool or safe and (input_dtype != "float32" or dtype != "float32" or len(shape) < 2):
        raise ValueError("safe softmax needs FP32 input and output of rank two or greater")
    dim %= len(shape)
    rounding = input_dtype == "float32" and dtype == "bfloat16"
    elements = prod(shape)
    itemsize = {"bfloat16": 2, "float32": 4}
    # Bound logical input/output, FP32 work, reduced stats, and explicit rounding.
    working_bytes = elements * (itemsize[input_dtype] + itemsize[dtype] + 4 + 2 * rounding)
    working_bytes += (elements // shape[dim]) * (8 + 4 * safe) + 4 * elements * safe
    if working_bytes > 128 << 20:
        raise ValueError("softmax working-set budget exceeds 128 MiB")

    axes = [f"A{i}" for i in range(len(shape))]
    typed = lambda dt: "[" + ", ".join(axes) + "]/" + DTYPES[dt]
    # Preserve the reduction width/order while removing expensive outer-axis geometry.
    coalesced = (input_dtype == dtype == 'float32' and not safe and len(shape) > 2
                 and dim == len(shape)-1 and elements >= 1 << 20)
    source = "def softmax<" + ", ".join(f"{a}={n}" for a, n in zip(axes, shape))
    if coalesced:
        source += f", Rows={prod(shape[:-1])}"
    parameter = f"    x: {typed(input_dtype)}" + (",\n    Rows: Axis" if coalesced else "")
    source += f">(\n{parameter}\n) -> {typed(dtype)}:\n"
    source += "".join(f"    assert {a} == {n}\n" for a, n in zip(axes, shape))
    if coalesced:
        source += f"    assert Rows == {prod(shape[:-1])}\n"
    value = "x"
    if rounding:
        source += f"""    rounded: {typed(dtype)} = tk.Elementwise(
        %0 = read(x)
        write.to({typed(dtype)})
    )
"""
        value = "rounded"
    work_type = f"[Rows, {axes[-1]}]/f32" if coalesced else typed(dtype)
    if coalesced:
        source += f"    packed: {work_type} = reshape({value})\n"
        value = "packed"
    softmax = "normalized" if safe or coalesced else "y"
    source += f"""    {softmax}: {work_type} = tk.ReduceByVe(
        %0 = read({value}, typecast_to=f32)
        %1 = ve.exec(max_f t[{axes[dim]}] %0)
        %2 = ve.exec(%0 - %1)
        %3 = ve.exec(exp %2)
        %4 = ve.exec(+ t[{axes[dim]}] %3)
        %5 = ve.exec(%3 / %4)
        write.to({work_type})
    )
"""
    if coalesced:
        source += f"    y: {typed(dtype)} = reshape(normalized)\n"
    if safe:
        row = "[" + ", ".join(a for i, a in enumerate(axes) if i != dim) + "]/f32"
        source += f"""    row_max: {row} = tk.ReduceByVe(
        %0 = read(x)
        %1 = ve.exec(max_f t[{axes[dim]}] %0)
        write.to({row})
    )
    y: {typed(dtype)} = tk.Elementwise(
        %0 = read(normalized)
        %1 = read(row_max)
        %2 = ve.exec(if %1 == f-inf {{ f0.0 }} else {{ %0 }})
        write.to({typed(dtype)})
    )
"""
    source += "    return y\n"
    return SoftmaxProgram(source, shape, dtype)


def compile_softmax(specs, attrs, *, artifact_root=None):
    """Compile a metadata-specialized public TCL function to genuine EDF."""
    from .tcl_compiler import compile_source

    program = build_softmax(specs, attrs)
    base = {
        "inputs": [dict(specs[0], name="p0", kind="user_input", user_index=0)],
        "outputs": [{"name": "y", "shape": list(program.shape), "dtype": program.dtype,
                     "stride": list(_strides(program.shape))}],
        "source_identity": {"kind": "public-stable-softmax", "attributes": dict(attrs)},
        "tcl_rule": "fp32_stable_softmax_v1",
    }
    return compile_source(program.dsl, base, artifact_root=artifact_root).contract
