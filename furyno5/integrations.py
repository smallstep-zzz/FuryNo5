"""Advisory-only boundaries: never edit SDK caches or FXBEX executables."""
from __future__ import annotations
from .io import InputError, digest
from .ir import fields, integer


def chunked_linear_trials(in_features, out_features, tokens, chunk_sizes, *, dtype="bfloat16"):
    """Configurations for an FHA-owned compile/validate/measure harness.

Not a direct model mutation or claim that these chunks compile on RNGD.
"""
    for key, value in (("in_features", in_features), ("out_features", out_features), ("tokens", tokens)):
        integer(value, key, 1)
    if dtype not in ("bfloat16", "float16", "float32"):
        raise InputError("unsupported trial dtype")
    if not isinstance(chunk_sizes, list) or not chunk_sizes or len(chunk_sizes) > 256:
        raise InputError("expected 1..256 chunk sizes")
    sizes = sorted(set(integer(x, "chunk_size", 1) for x in chunk_sizes))
    return {"schema": "tplmachine.fha-trials.v1", "target_hook": "compiler_engine/chunked_linear.py:install_chunked_linears",
        "trials": [{"chunk_size": size, "chunks": (out_features + size - 1) // size,
                    "padded_output_features": ((out_features + size - 1) // size) * size,
                    "estimated_arithmetic_work": 2 * tokens * in_features * (((out_features + size - 1) // size) * size),
                    "dtype": dtype, "compiler_validation_required": True} for size in sizes],
        "in_features": in_features, "out_features": out_features, "tokens": tokens,
        "measure_include": ["padding", "all_chunk_launches", "concatenation", "slicing", "host/device transfers"],
        "compile_or_run_invoked": False}


def export_sidecar(report, artifact_sha256):
    if not isinstance(artifact_sha256, str) or len(artifact_sha256) != 64 or any(c not in "0123456789abcdef" for c in artifact_sha256):
        raise InputError("artifact SHA-256 must be lowercase hexadecimal")
    if report.get("schema") != "tplmachine.prediction.v1" or not report.get("structurally_valid"):
        raise InputError("sidecar requires a structurally valid prediction")
    return {"schema": "tplmachine.fxbex-advisory.v1", "artifact_sha256": artifact_sha256,
            "prediction_hash": digest(report), "prediction": report,
            "runtime_action": "none", "deployable": False,
            "package_modified": False, "hardware_evidence": None,
            "notice": "Not an official FXBEX manifest extension. External tools may consume this sidecar. No automatic selection, patching, recompilation or approval."}


def padded_linear_trials(in_features, out_features, *, rows=16, dtype="bfloat16"):
    """FHA's padded path ignores chunk_size: model its actual dispatch contract.

    Byte counts describe logical materialization, not physical HBM traffic.
    Stride-zero input requires its own compiler request and hardware validation.
    """
    integer(in_features, 'in_features', 1)
    integer(out_features, 'out_features', 1)
    integer(rows, 'rows', 1)
    sizes = {'bfloat16': 2, 'float16': 2, 'float32': 4}
    if dtype not in sizes:
        raise InputError('unsupported trial dtype')
    return {'schema': 'tplmachine.fha-padded-trials.v1',
            'target_hook': 'compiler_engine/chunked_linear.py:PaddedTokenLinear',
            'trials': [{'input_mode': mode, 'shape': [1, rows, in_features],
                        'input_stride': [rows*in_features, in_features, 1] if mode == 'materialized' else [in_features, 0, 1],
                        'logical_input_materialization_bytes': rows*in_features*sizes[dtype] if mode == 'materialized' else 0,
                        'arithmetic_work': 2*rows*in_features*out_features,
                        'compiler_validation_required': True,
                        'hardware_validation_required': True,
                        'deployable': False} for mode in ('materialized', 'expanded_view')],
            'chunk_size_applies': False, 'hardware_measured': False,
            'note': 'No predicted speed: broadcast strides may cause implicit compiler copies.'}
