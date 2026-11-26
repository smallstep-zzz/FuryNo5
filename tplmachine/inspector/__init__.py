"""Read-only FXBX inspection and explicitly requested hardware measurements."""


def source_stamp():
    """Fingerprint shipped inspector code/static assets, excluding generated data."""
    from hashlib import sha256
    from pathlib import Path
    root=Path(__file__).resolve().parent;digest=sha256()
    for path in sorted(root.rglob('*')):
        if path.is_file() and not path.name.startswith('._') and path.suffix in ('.py','.js','.css','.html'):
            digest.update(path.relative_to(root).as_posix().encode()+b'\0'+path.read_bytes()+b'\0')
    return digest.hexdigest()
