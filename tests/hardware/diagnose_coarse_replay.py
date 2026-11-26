"""Record replay-request differences without compiling or touching an NPU.

Use the bundle/runtime SDK environment. This deliberately stops each
CompileModule.from_exported call at the public compiler entry point; it does
not change replay fingerprints, compatibility checks, or recorded payloads.
"""
import argparse
from contextlib import ExitStack
import gc
import importlib
import json
from pathlib import Path
import traceback
from unittest.mock import patch

from build_coarse_bundle import checked_path, digest, refresh_prepared_metadata, sdk_identity, write_json


class RequestCaptured(BaseException):
    """Escape SDK exception adapters immediately after recording a request."""


def deep_diff(saved, actual, limit=128):
    """Return bounded differences; JSON paths identify the exact changed field."""
    differences = []
    truncated = False

    def append(path, kind, left=None, right=None):
        nonlocal truncated
        if len(differences) >= limit:
            truncated = True
            return

        def bounded(value):
            encoded = json.dumps(value, sort_keys=True, ensure_ascii=True)
            return value if len(encoded) <= 700 else {'preview': encoded[:700], 'json_chars': len(encoded)}

        differences.append(dict(path=path, kind=kind, saved=bounded(left), actual=bounded(right)))

    def visit(left, right, path):
        if len(differences) >= limit:
            nonlocal truncated
            truncated = True
            return
        if type(left) is not type(right):
            append(path, 'type', left, right)
        elif isinstance(left, dict):
            for key in sorted(left.keys() | right.keys()):
                child = path + '[' + json.dumps(key) + ']'
                if key not in left:
                    append(child, 'actual_only', right=right[key])
                elif key not in right:
                    append(child, 'saved_only', left=left[key])
                else:
                    visit(left[key], right[key], child)
        elif isinstance(left, list):
            if len(left) != len(right):
                append(path + '.length', 'length', len(left), len(right))
            for index, (a, b) in enumerate(zip(left, right)):
                visit(a, b, path + '[' + str(index) + ']')
        elif left != right:
            append(path, 'value', left, right)

    visit(saved, actual, '$')
    return dict(differences=differences, truncated=truncated, limit=limit)


def logical_abi(exported, torch):
    nodes = {node.name: node for node in exported.graph_module.graph.nodes}

    def meta(argument):
        name = getattr(argument, 'name', None)
        node = nodes.get(name)
        value = None if node is None else node.meta.get('val')
        result = dict(name=name, argument_type=type(argument).__name__)
        if isinstance(value, torch.Tensor):
            result.update(shape=[str(v) for v in value.shape], stride=[str(v) for v in value.stride()],
                          dtype=str(value.dtype), storage_offset=str(value.storage_offset()),
                          requires_grad=value.requires_grad)
        elif value is not None:
            result['metadata_type'] = type(value).__name__
        return result

    return dict(inputs=[dict(kind=str(spec.kind), target=spec.target, persistent=getattr(spec, 'persistent', None),
                             **meta(spec.arg)) for spec in exported.graph_signature.input_specs],
                outputs=[dict(kind=str(spec.kind), target=spec.target, **meta(spec.arg))
                         for spec in exported.graph_signature.output_specs],
                input_tree=str(exported.call_spec.in_spec), output_tree=str(exported.call_spec.out_spec))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundles', type=Path, nargs='+', required=True, metavar='BUNDLE',
                        help='One or more bundles in the same order as the failing runtime')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--diff-limit', type=int, default=128)
    parser.add_argument('--refresh-metadata', action='store_true',
                        help='Prototype structural FakeTensor refresh before SDK preprocessing; exact replay key unchanged')
    args = parser.parse_args()
    if not 1 <= args.diff_limit <= 1000:
        parser.error('--diff-limit must be1..1000')
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(status='preflight', scope='CPU-only compiler-request diagnostic; compilation and NPU forbidden', units=[])
    write_json(args.output / 'result.json', report)
    phase = 'preflight'
    try:
        manifests = []
        for root in args.bundles:
            manifest = json.loads((root / 'stage.json').read_text())
            if manifest.get('schema') != 'coarse-stage-bundle.v1':
                raise ValueError('Unknown bundle schema')
            for relative, checksum in manifest['files'].items():
                if digest(checked_path(root, relative)) != checksum:
                    raise ValueError('Bundle payload checksum differs: ' + str(root / relative))
            for descriptor in manifest['units'].values():
                required = (descriptor['prepared'], descriptor['capture'] + '/execution_plan.json')
                if any(name not in manifest['files'] for name in required):
                    raise ValueError('Bundle omitted a referenced payload hash')
            manifests.append(manifest)

        import torch
        import furiosa.torch as sdk
        from fxbex.replay import _compatibility, _hash, _json, _request

        torch.set_num_threads(2)
        sdk.config.set_cpu_fallback(False)
        sdk.set_fusion(8)
        sdk.set_mesh_kind(sdk.MeshKind.Single())
        identity = sdk_identity(sdk, torch)
        if any(manifest['sdk'] != identity for manifest in manifests):
            raise ValueError('SDK identity differs from bundle; no compatibility relaxation allowed')
        report['sdk'] = identity
        config = sdk.config.CompilerConfig(implicit_type_casting=False, implicit_type_casting_all_activation=False)
        native = importlib.import_module('furiosa.torch._C')

        def forbid_native(*unused, **unused_keywords):
            raise RuntimeError('Native compilation forbidden in CPU request diagnostic')

        with torch.no_grad(), ExitStack() as guards:
            for name in ('compile', 'compile_raw_dfg'):
                if hasattr(native.compiler, name):
                    guards.enter_context(patch.object(native.compiler, name, forbid_native))
            for stage_index, (root, manifest) in enumerate(zip(args.bundles, manifests, strict=True)):
                for name, descriptor in manifest['units'].items():
                    phase = f'request:{stage_index}/{name}'
                    unit = args.output / f'{stage_index}-{name}'
                    unit.mkdir(exist_ok=False)
                    capture_root = checked_path(root, descriptor['capture'])
                    plan = json.loads((capture_root / 'execution_plan.json').read_text())
                    if plan['compatibility'] != _compatibility(torch, sdk):
                        raise ValueError('Recorded replay compatibility differs; no relaxation allowed')
                    exported = torch.export.load(checked_path(root, descriptor['prepared']))
                    abi = logical_abi(exported, torch)
                    write_json(unit / 'logical_abi.json', abi)
                    if args.refresh_metadata:
                        refreshed = refresh_prepared_metadata(exported, descriptor['input_metadata'])
                        write_json(unit / 'metadata_refresh.json', refreshed)
                        write_json(unit / 'refreshed_abi.json', logical_abi(exported, torch))
                    captured = []

                    def capture_request(ep, compiler_config=None, *, task_name=None):
                        effective = compiler_config if compiler_config is not None else sdk.config.get_compiler_config()
                        request = _request(ep, effective, task_name, torch)
                        write_json(unit / 'compiler_abi.json', logical_abi(ep, torch))
                        captured.append(dict(key=_hash(_json(request).encode()), args=request))
                        raise RequestCaptured()

                    try:
                        with patch.object(sdk.compiler, 'compile', capture_request):
                            sdk.CompileModule.from_exported(exported, compiler_config=config)
                    except RequestCaptured:
                        pass
                    if len(captured) != 1:
                        raise ValueError('Expected exactly one intercepted public compiler request')
                    actual = captured[0]
                    write_json(unit / 'actual_request.json', actual)
                    comparisons = []
                    for index, saved in enumerate(plan['steps']):
                        saved_key = _hash(_json(saved['args']).encode())
                        if saved_key != saved['key']:
                            raise ValueError('Recorded request args do not match their stored key')
                        write_json(unit / f'saved_request_{index}.json', dict(key=saved['key'], args=saved['args']))
                        comparisons.append(dict(saved_key=saved['key'], key_match=saved['key'] == actual['key'],
                                                **deep_diff(saved['args'], actual['args'], args.diff_limit)))
                    if not comparisons:
                        raise ValueError('Recorded plan has no requests')
                    record = dict(stage=manifest['source_contract']['stage'], stage_index=stage_index, unit=name,
                                  actual_key=actual['key'], matched=any(item['key_match'] for item in comparisons),
                                  comparisons=comparisons, logical_abi=abi)
                    write_json(unit / 'diff.json', record)
                    report['units'].append(record)
                    report.update(status='diagnosing', phase=phase)
                    write_json(args.output / 'result.json', report)
                    exported = captured = actual = abi = None
                    gc.collect()
        report.update(status='diagnosed', matched=sum(unit['matched'] for unit in report['units']),
                      mismatched=sum(not unit['matched'] for unit in report['units']),
                      actual_compiler_calls=0, npu_execution='not_run')
        write_json(args.output / 'result.json', report)
        return 0
    except Exception as error:
        report.update(status=phase + '_failed', error_type=type(error).__name__, error=str(error)[-7000:])
        (args.output / 'traceback.log').write_text(traceback.format_exc())
        write_json(args.output / 'result.json', report)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
