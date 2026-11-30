"""Build a merge work directory from an existing .fxbx and retained TCL sources.

Usage: python -m tplmachine.merging.extract MODEL.fxbx WORKDIR ROOT [ROOT ...]
Each ROOT is searched for compiled EDFs (model.edf) next to their source.tc or
contract.json (graph_metadata). Kernels are matched by EDF SHA-256, not by name.
"""
import hashlib
import json
import os
import sys
import zipfile
from pathlib import Path


def source_index(roots):
    index = {}
    for root in roots:
        for directory, _, files in os.walk(root):
            if 'model.edf' not in files:
                continue
            here = Path(directory)
            try:
                if (here / 'source.tc').is_file():
                    source = (here / 'source.tc').read_text()
                elif (here / 'contract.json').is_file():
                    source = json.loads((here / 'contract.json').read_text()).get('graph_metadata')
                else:
                    continue
                if isinstance(source, str) and source.lstrip().startswith('def '):
                    index[hashlib.sha256((here / 'model.edf').read_bytes()).hexdigest()] = source
            except (OSError, ValueError, UnicodeError):
                continue
    return index


def main(argv):
    package, work, roots = Path(argv[0]), Path(argv[1]), argv[2:]
    with zipfile.ZipFile(package) as archive:
        plan = json.loads(archive.read('fxbex.provenance.json'))['execution_plan']
    index = source_index(roots)
    sources = {k: index[v['edf_sha256']] for k, v in plan['kernels'].items() if v['edf_sha256'] in index}
    missing = sorted(set(plan['kernels']) - set(sources))
    work.mkdir(parents=True, exist_ok=True)
    (work / 'plan.json').write_text(json.dumps(plan))
    (work / 'sources.json').write_text(json.dumps(sources))
    print(json.dumps({'kernels': len(plan['kernels']), 'with_source': len(sources), 'missing': missing[:20]}))
    return 0 if not missing else 2


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
