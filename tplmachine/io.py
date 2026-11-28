"""Bounded strict JSON and deterministic fingerprints. Never load pickle or eval."""
from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path
import tempfile
from typing import Any

MAX_BYTES = 16 * 1024 * 1024

class InputError(ValueError):
    pass


def _pairs(items):
    result = {}
    for key, value in items:
        if key in result:
            raise InputError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def read_json(path: str | Path, *, max_bytes: int = MAX_BYTES) -> Any:
    with Path(path).open("rb") as stream:
        data = stream.read(max_bytes + 1)
    if len(data) > max_bytes:
        limit = "16 MiB" if max_bytes == MAX_BYTES else f"{max_bytes} bytes"
        raise InputError(f"JSON input exceeds {limit}")
    def bad_constant(value):
        raise InputError(f"non-finite JSON value: {value}")
    try:
        return json.loads(data, object_pairs_hook=_pairs, parse_constant=bad_constant)
    except (ValueError, UnicodeError, RecursionError) as exc:
        raise InputError(f"invalid JSON: {exc}") from exc


def canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value: Any) -> str:
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def file_digest(path: str | Path) -> str:
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def write_json(path: str | Path, value: Any) -> None:
    """Atomic replacement of one output, on the same filesystem."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(prefix=".tplmachine-", dir=path.parent)
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def write_sample_index(path, rows, *, shard_bytes=4*1024*1024):
    """Keep strict input bounds; large generated indexes use bounded shards."""
    path=Path(path);chunks=[];chunk=[];size=2
    for row in rows:
        cost=len(canonical(row).encode('utf-8'))*2+128
        if cost>shard_bytes:raise InputError('one sample context exceeds shard budget')
        if chunk and size+cost>shard_bytes:
            chunks.append(chunk);chunk=[];size=2
        chunk.append(row);size+=cost
    if chunk:chunks.append(chunk)
    if len(chunks)<=1:
        write_json(path,chunks[0] if chunks else []);return
    names=[]
    for i,part in enumerate(chunks):
        name=f'{path.stem}.part-{i:05d}.json';write_json(path.parent/name,part);names.append(name)
    write_json(path,{'schema':'tclmachine.sample-index-shards.v1','shards':names})


def iter_sample_index(path):
    path=Path(path);data=read_json(path)
    if isinstance(data,list):yield from data;return
    if not isinstance(data,dict) or data.get('schema')!='tclmachine.sample-index-shards.v1':
        raise InputError('invalid sample index')
    for name in data['shards']:
        if not isinstance(name,str) or Path(name).name!=name:raise InputError('invalid shard filename')
        part=read_json(path.parent/name)
        if not isinstance(part,list):raise InputError('invalid sample shard')
        yield from part
