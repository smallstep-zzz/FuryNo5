"""Screen one kernel at a time before linking it into the full model."""
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
from time import perf_counter
from zipfile import ZipFile

from .io import read_json
from .kernel_alternatives import alternatives, compile_alternative, reference
from .kernel_replacement import _assert_compatible, kernel_specs


def load_recipes(plan, sidecar, artifact_root):
    """Use hash-linked recipes, with an exact cache match for older packages."""
    recipes = read_json(sidecar) if Path(sidecar).is_file() else {}
    if not recipes:
        by_hash = {}
        for path in (Path(artifact_root) / 'kernel-index').glob('*.json'):
            if path.name.endswith('.rejected.json'):
                continue
            try:
                record = read_json(path)
                scope = record['compile_cache_scope']
                if (record['compatibility'] != plan['compatibility']
                        or record['compiler_identity'] != plan['compiler_identity']
                        or scope['kind'] not in ('pointwise', 'fp32_contraction')):
                    continue
                fingerprint = record['edf_sha256']
                recipe = {'kind': scope['kind'], 'specs': scope['specs'],
                          'attrs': scope['attributes'], 'edf_sha256': fingerprint}
                if by_hash.setdefault(fingerprint, recipe) != recipe:
                    by_hash[fingerprint] = None  # Identical binary with ambiguous recipe.
            except (OSError, KeyError, ValueError, TypeError):
                continue
        recipes = {key: by_hash.get(kernel['edf_sha256']) for key, kernel in plan['kernels'].items()}
    return {key: recipe for key, recipe in recipes.items()
            if key in plan['kernels'] and recipe
            and recipe['edf_sha256'] == plan['kernels'][key]['edf_sha256']}


def screen(package, plan, kernel_id, recipe, proposal, *, artifact_root, trace_path, min_gain=.02):
    """Check CPU values and timed NPU replay using just the selected EDF pair."""
    import furiosa.torch as sdk
    import torch
    from fxbex.settings import npu_lock
    from furiosa.torch.config import get_cpu_fallback, set_cpu_fallback
    from furiosa.torch.profiler import Profiler, RecordFunction

    if proposal not in alternatives(recipe):
        raise ValueError('Unsupported kernel proposal')
    old = plan['kernels'][kernel_id]
    if recipe['edf_sha256'] != old['edf_sha256']:
        raise ValueError('Kernel recipe no longer matches the incumbent')
    specs, outputs = kernel_specs(plan, kernel_id)
    if specs != recipe['specs']:
        raise ValueError('Recipe input order or layout differs from the plan')
    replacement = compile_alternative(recipe, proposal, artifact_root=artifact_root)
    _assert_compatible(plan, kernel_id, replacement)

    with ZipFile(package) as archive:
        baseline_bytes = archive.read(old['member'])
    candidate_bytes = Path(replacement['edf_path']).read_bytes()
    if (sha256(baseline_bytes).hexdigest() != old['edf_sha256']
            or sha256(candidate_bytes).hexdigest() != replacement['edf_sha256']):
        raise ValueError('EDF bytes changed before isolated replay')

    device = torch.device('furiosa:0')
    generator = torch.Generator().manual_seed(2026)
    fixtures = [
        ([torch.randn(spec['shape'], generator=generator).to(getattr(torch, spec['dtype'])) * scale
          if spec['dtype'] in ('float32', 'bfloat16')
          else torch.randint(-100, 100, spec['shape'], generator=generator, dtype=getattr(torch, spec['dtype']))
          for spec in specs])
        for scale in (.125, 1.)
    ]
    expected = [reference(recipe, inputs) for inputs in fixtures]
    output, = outputs

    def run(program, inputs, stream):
        result = program(*inputs)
        stream.synchronize()
        return result[0] if isinstance(result, (list, tuple)) and len(result) == 1 else result

    timings = [[], []]
    with npu_lock(), torch.no_grad():
        previous = get_cpu_fallback()
        set_cpu_fallback(False)
        try:
            if get_cpu_fallback():
                raise RuntimeError('SDK CPU fallback is active')
            sdk.set_fusion(8)
            sdk.set_mesh_kind(sdk.MeshKind.Single())
            programs = [sdk.Runnable(sdk.ir.Runnable.from_serialized_edf(raw)).to(device)
                        for raw in (baseline_bytes, candidate_bytes)]
            stream = sdk.current_stream(device)
            cases = [tuple(x.to(device) for x in inputs) for inputs in fixtures]
            stream.synchronize()
            markers = ('kernel_tuning::baseline', 'kernel_tuning::candidate')
            with Profiler(str(trace_path)):
                for label, program in zip(markers, programs):
                    for inputs, truth in zip(cases, expected):
                        with RecordFunction(label, propagate=True):
                            actual = run(program, inputs, stream)
                        if (actual.device.type != 'furiosa' or list(actual.shape) != output['shape']
                                or list(actual.stride()) != output['stride']
                                or str(actual.dtype).removeprefix('torch.') != output['dtype']):
                            raise ValueError('Isolated kernel changed the output ABI')
                        tolerance = 3e-5 if recipe['kind'] == 'fp32_contraction' else 0.
                        torch.testing.assert_close(actual.cpu(), truth, atol=tolerance, rtol=tolerance)
            for order in ((0, 1), (1, 0)) * 3:
                for index in order:
                    start = perf_counter()
                    run(programs[index], cases[-1], stream)
                    timings[index].append(perf_counter() - start)
        finally:
            set_cpu_fallback(previous)
    events = json.loads(Path(trace_path).read_text())['traceEvents']
    names = [event.get('name', '') for event in events]
    tasks = {name.split('::Task::', 1)[1] for name in names if '::Task::' in name}
    if not set(markers) <= tasks or any('run_by_cpu' in name for name in names):
        raise ValueError('Isolated kernel NPU trace is incomplete')
    before, after = map(median, timings)
    return replacement, {'baseline_seconds': before, 'candidate_seconds': after,
                         'baseline_samples_s': timings[0], 'candidate_samples_s': timings[1],
                         'improved': after < before * (1 - min_gain)}
