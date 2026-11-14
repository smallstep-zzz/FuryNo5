"""Record SDK Runnable bytes using the runtime's request fingerprint."""
from contextlib import contextmanager
import importlib
from pathlib import Path

from fxbex.replay import ReplayError, ReplayStats, _compatibility, _hash, _json, _request


@contextmanager
def capture(root):
    torch = importlib.import_module('torch')
    compiler = importlib.import_module('furiosa.torch.compiler')
    sdk = importlib.import_module('furiosa.torch')
    root = Path(root)
    plan_path = root / 'execution_plan.json'
    compatibility = _compatibility(torch, sdk)
    if plan_path.exists():
        raise ReplayError('Refusing to overwrite an existing execution plan')
    (root / 'edfs').mkdir(parents=True, exist_ok=True)
    plan = {'format': 'sdk-runnable', 'version': 1, 'compatibility': compatibility, 'steps': []}

    records = {}
    original = compiler.compile
    stats = ReplayStats()

    def compile(ep, compiler_config=None, *, task_name=None):
        effective_config = compiler_config if compiler_config is not None else sdk.config.get_compiler_config()
        args = _request(ep, effective_config, task_name, torch)
        key = _hash(_json(args).encode())
        stats.compile_calls += 1
        runnable = original(ep, compiler_config, task_name=task_name)
        data = bytes(runnable.serialize())
        record = {'key': key, 'path': f'edfs/{key}.runnable', 'sha256': _hash(data), 'args': args}
        if key in records and records[key] != record:
            raise ReplayError('Identical request produced different runnable bytes')
        if key not in records:
            path = root / record['path']
            if path.exists() and path.read_bytes() != data:
                raise ReplayError('Conflicting existing runnable file')
            path.write_bytes(data)
            records[key] = record
            plan['steps'].append(record)
        return runnable

    try:
        compiler.compile = compile
        yield stats
        plan_path.write_text(_json(plan) + '\n')
    finally:
        compiler.compile = original
