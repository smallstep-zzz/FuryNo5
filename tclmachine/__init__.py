"""New public name; legacy tplmachine imports remain supported."""
from tplmachine import __version__


def optimize(model, *, example_inputs, target='furiosa:0', fallback='error'):
    """Explicitly prepare supported static inference graphs before execution."""
    if fallback != 'error':
        raise ValueError('Only fallback="error" is supported; CPU model fallback is forbidden')
    from tplmachine.aten_runtime import prepare_model
    return prepare_model(model, tuple(example_inputs), device=target)
