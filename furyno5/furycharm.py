"""FuryCharm: recover original operations from ATen graphs and pick RNGD-friendly lowerings.

One entry point over the parts that live in separate modules:
    recognize / plan / selections    Semantic IR and lowering candidates   (semantic_ir, semantic_patterns)
    route_official_kernels           qualified ops -> Furiosa official TCL  (official_kernels)
    run_rewrites                     exact graph rewrites                   (semantic_rewrites)
    CANDIDATES                       ATen ops worth preserving whole        (semantic_ops)

    ir = recognize(model, example_inputs)
    prepare_model(model, example_inputs, artifact_root=root, **selections(ir))
"""
from . import semantic_patterns  # noqa: F401  registers the built-in patterns
from .semantic_ir import recognize, plan, selections, REGISTRY, register, Pattern, Lowering, Match  # noqa: F401
from .semantic_ops import CANDIDATES, recover_rms_norm, apply  # noqa: F401
from .official_kernels import route_official_kernels, KERNELS  # noqa: F401
from .semantic_rewrites import run as run_rewrites, REWRITES  # noqa: F401
