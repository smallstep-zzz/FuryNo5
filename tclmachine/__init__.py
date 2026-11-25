"""New public name; legacy tplmachine imports remain supported."""
from tplmachine import __version__
from tplmachine.cost_provider import CostEstimator
from tplmachine.public_decompositions import inference_decompositions


def audit_tcl(**options):
    """Static candidate screening; use runtime traces to determine real bottlenecks."""
    from tplmachine.tcl_audit import audit
    return audit(**options)


def export_program(entries,output,**options):
    """Compile named calls sharing immutable weights and explicit state slots."""
    from tplmachine.execution_program import export_program as export
    return export(entries,output,**options)


def export_model(model,example_inputs,output,**options):
    """Own capture, reusable EDF generation and plan construction; delegate transport."""
    from tplmachine.execution_plan import export_model as export
    return export(model,tuple(example_inputs),output,**options)


def optimize(model, *, example_inputs, target='furiosa:0', fallback='error'):
    """Explicitly prepare supported static inference graphs before execution."""
    if fallback != 'error':
        raise ValueError('Only fallback="error" is supported; CPU model fallback is forbidden')
    from tplmachine.aten_runtime import prepare_model
    return prepare_model(model, tuple(example_inputs), device=target)


def prepare_measured_plan(*args,**kwargs):
    """Opt-in measured-plan binding; inputs use the recorded prepared runtime ABI."""
    from tplmachine.research.selected_runtime import prepare_measured_plan as prepare
    return prepare(*args,**kwargs)


def load_plan(decision, prepared, environment, **runtime_options):
    """Runtime mode: consume a frozen admitted choice; no tuning, fitting or repair.

    Accept JSON paths or dictionaries. The SDK is imported lazily by the loader.
    Inputs follow the recorded prepared ABI, including static weight packing.
    """
    from tplmachine.io import read_json, InputError
    from tplmachine.research.selected_runtime import prepare_selected
    def value(item):
        return item if isinstance(item, dict) else read_json(item)
    decision=value(decision)
    if decision.get('schema')!='tplmachine.measured-plan-selection.v1':
        raise InputError('runtime requires a sealed measured-plan decision, not an estimated cost proposal')
    return prepare_selected(decision, value(prepared), value(environment), **runtime_options)


def plan_regions(graph,cost_book,**options):
    """Offline device-scoped proposal; never a runtime execution/admission seal."""
    from tplmachine.region_planner import plan
    return plan(graph,cost_book,**options)


def packed_mlp_region(hidden,intermediate,*,blocks=2):
    """Build a closed pure Torch region before official compilation; no weights loaded."""
    from tplmachine.region_templates import packed_mlp_region as build
    return build(hidden,intermediate,blocks=blocks)


def load_portfolio_plan(measurement_root, *, device='furiosa:0'):
    """Load a sealed measured closed-MLP winner; no search or compile in forward."""
    from tplmachine.research.portfolio_binding import load
    return load(measurement_root,device=device)


def prepare_region(family, example_inputs, *, variant='auto', eps=1e-5, device='furiosa:0'):
    """Explicit static closed-region preparation; no hidden tuning or CPU fallback."""
    from tplmachine.region_families import prepare_region as prepare
    return prepare(family,tuple(example_inputs),variant=variant,eps=eps,device=device)


def prepare_model_direct(model, example_inputs, *, artifact_root, device='furiosa:0', defer_device=False, spatial_convolutions=False, partition_size=0, cast_all_activations=False):
    """Compile a static model through the public SDK; retain Runnable in TCLMachine."""
    if partition_size:
        if cast_all_activations:raise ValueError('partition and activation-casting require separate qualification')
        from tplmachine.partition_runtime import prepare
        return prepare(model,tuple(example_inputs),artifact_root=artifact_root,device=device,defer_device=defer_device,spatial_convolutions=spatial_convolutions,partition_size=partition_size)
    from tplmachine.direct_runtime import prepare_model
    return prepare_model(model, tuple(example_inputs), artifact_root=artifact_root, device=device,
                         defer_device=defer_device,spatial_convolutions=spatial_convolutions,cast_all_activations=cast_all_activations)


def build_verified_model(*args, **kwargs):
    """Compile, package and qualify in a compiler-free fresh runtime process."""
    from tplmachine.verified_build import build_verified_model as build
    return build(*args, **kwargs)
