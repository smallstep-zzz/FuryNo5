"""Independent numerical comparison, NOT a low-precision NPU emulator.

Only exact shape matching and caller-provided reference values are compared.
No model prediction can change tolerances or turn a failure into a pass.
"""
from __future__ import annotations
import math
from .io import InputError
from .ir import fields, integer, number, DTYPES


def compare(expected, actual, *, atol=1e-6, rtol=1e-5):
    atol = number(atol, "atol")
    rtol = number(rtol, "rtol")
    if not isinstance(expected, dict) or not expected or not isinstance(actual, dict):
        raise InputError("oracle inputs must be nonempty mappings of output names to tensors")
    if expected.keys() != actual.keys():
        return {"passed": False, "scope": "provided_outputs_only", "reason": "output names differ"}
    errors, total, max_abs, max_rel = [], 0, 0.0, 0.0
    for key, reference in expected.items():
        value = actual[key]
        for tensor in (reference, value):
            fields(tensor, ("shape", "dtype", "values"), where="oracle tensor")
            if not isinstance(tensor["shape"], list) or len(tensor["shape"]) > 8:
                raise InputError("oracle shape invalid")
            if not isinstance(tensor["dtype"], str) or tensor["dtype"] not in DTYPES:
                raise InputError("oracle dtype is unsupported")
            shape = [integer(x, "dimension", 1) for x in tensor["shape"]]
            if not isinstance(tensor["values"], list) or len(tensor["values"]) != math.prod(shape) or len(tensor["values"]) > 1000000:
                raise InputError("oracle tensor payload/shape mismatch or size limit exceeded")
        if reference["shape"] != value["shape"] or reference["dtype"] != value["dtype"]:
            errors.append({"output": key, "reason": "shape or dtype differs"})
            continue
        for i, (a, b) in enumerate(zip(reference["values"], value["values"])):
            total += 1
            if type(a) not in (int, float) or type(b) not in (int, float) or not math.isfinite(a) or not math.isfinite(b):
                errors.append({"output": key, "index": i, "reason": "non-finite or non-numeric"})
                continue
            absolute = abs(a - b)
            relative = absolute / max(abs(a), 1e-30)
            max_abs, max_rel = max(max_abs, absolute), max(max_rel, relative)
            if absolute > atol + rtol * abs(a):
                errors.append({"output": key, "index": i, "reason": "tolerance exceeded"})
    return {"schema": "tplmachine.oracle.v1", "passed": not errors,
            "scope": "provided_outputs_only", "hardware_execution_proven": False,
            "compared_elements": total, "mismatch_count": len(errors), "first_mismatches": errors[:20],
            "max_absolute_error": max_abs, "max_relative_error": max_rel,
            "atol": atol, "rtol": rtol, "learned_override_allowed": False}
