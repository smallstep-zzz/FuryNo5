"""Preflight for tensor constants in an exported program, run before capture is serialized and compiled.

Two rules are rejected by the downstream path, and each finding names the remedy so the failure is classified
instead of surfacing as a late, generic error:
- ``complex_constant``: the compiler's DFG import has no complex dtype (``Unimplemented ... Complex64``).
- ``constant_over_replay_cap``: the capture record refuses constants above 1 MiB (fxbex ``replay``).
Only constants (tensors that are not parameters or buffers) are checked; weights are inputs of the export.
"""

REPLAY_CAP_BYTES = 1024 * 1024


def constant_findings(exported):
    from torch.export.graph_signature import InputKind

    findings = []
    for spec in exported.graph_signature.input_specs:
        if spec.kind != InputKind.CONSTANT_TENSOR:
            continue
        value = exported.constants.get(spec.target)
        if value is None:
            continue
        shape = list(value.shape)
        if value.is_complex():
            findings.append(dict(code='complex_constant', name=spec.target, dtype=str(value.dtype), shape=shape,
                                 remedy='store real and imaginary parts (or cos/sin) as real tensors'))
        nbytes = value.numel() * value.element_size()
        if nbytes > REPLAY_CAP_BYTES:
            findings.append(dict(code='constant_over_replay_cap', name=spec.target, dtype=str(value.dtype),
                                 shape=shape, bytes=nbytes,
                                 remedy='lift it to a graph input, or shrink it to the rows the fixed shape uses'))
    return findings


class ConstantPreflightError(ValueError):
    def __init__(self, findings):
        self.findings = findings
        text = '; '.join(f"{f['code']} {f['name']} {f['dtype']}{f['shape']}: {f['remedy']}" for f in findings)
        super().__init__('Constant preflight failed: ' + text)


def check_constants(exported):
    """Raise ConstantPreflightError with every finding; return the program unchanged when clean."""
    findings = constant_findings(exported)
    if findings:
        raise ConstantPreflightError(findings)
    return exported
