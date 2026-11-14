"""Replay a retained compile request without recapturing or building a model."""
import argparse
import json
from pathlib import Path

from .io import write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('requests', type=Path, help='compile-requests.json from export_model')
    parser.add_argument('--key', help='Exact kernel key to compile; omit to list compact metadata')
    parser.add_argument('--artifact-root', type=Path)
    parser.add_argument('--output', type=Path, help='Result receipt (required with --key)')
    args = parser.parse_args()
    requests = json.loads(args.requests.read_text())
    if args.key is None:
        print(json.dumps([{'key': key, 'kind': row['kind'], 'specs': row['specs']}
                          for key, row in requests.items()], indent=2))
        return
    if args.output is None:
        parser.error('--key requires --output')
    from .execution_plan import _compile_group
    row = requests[args.key]
    request = (row['kind'], row['specs'], str(args.artifact_root or row['artifact_root']))
    if row['attrs'] is not None:
        request += (row['attrs'],)
    try:
        record = _compile_group(request)
    except Exception as error:
        write_json(args.output, {'key': args.key, 'status': 'failed',
                                'code': getattr(error, 'code', type(error).__name__), 'error': str(error)})
        raise
    write_json(args.output, {'key': args.key, 'status': 'compiled_not_numerically_validated',
                            'record': record})


if __name__ == '__main__':
    main()
