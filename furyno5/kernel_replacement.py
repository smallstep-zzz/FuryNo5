"""Link a same-contract EDF into a native FuryNo5 execution archive."""
from contextlib import nullcontext
from hashlib import sha256
from pathlib import Path
from stat import S_IFMT, S_IFREG
from tempfile import TemporaryDirectory
from zipfile import ZipFile


def kernel_specs(plan, kernel_id):
    """Return the ordered logical input and output specs for one kernel."""
    if kernel_id not in plan['kernels']:
        raise KeyError(kernel_id)
    for entry in plan['entries'].values():
        for step in entry['steps']:
            if step['kernel'] == kernel_id:
                return tuple([_logical_spec(plan['tensors'][name]) for name in step[direction]]
                             for direction in ('inputs', 'outputs'))
    raise ValueError(f'No step uses kernel {kernel_id}')


def _logical_spec(spec):
    return {'shape': list(spec['shape']), 'dtype': spec['dtype'], 'stride': list(spec['stride'])}


def _assert_compatible(plan, kernel_id, replacement):
    old = plan['kernels'][kernel_id]
    if old.get('execution_kind', 'npu_compute') != 'npu_compute' or not old['abi']['inputs']:
        raise ValueError('Replacement requires a compute kernel with inputs')
    if (replacement['compatibility'] != plan['compatibility']
            or replacement['compiler_identity'] != plan['compiler_identity']
            or replacement['expected_num_fusion'] != old['expected_num_fusion']
            or replacement['target_npu'] != 'renegade-8pe'
            or replacement.get('compilation') != 'completed'):
        raise ValueError('Replacement SDK, compiler or device configuration differs')
    if replacement.get('input_constraints'):
        raise ValueError('Replacement must not add input constraints')
    if replacement['edf_sha256'] == old['edf_sha256']:
        raise ValueError('Replacement EDF is identical to the current EDF')
    specs = kernel_specs(plan, kernel_id)
    for direction, expected in zip(('inputs', 'outputs'), specs):
        actual = [_logical_spec(spec) for spec in replacement[direction]]
        if actual != expected:
            raise ValueError(f'Replacement logical {direction} differ in order, shape, dtype or stride')
        if replacement['abi'][direction] != old['abi'][direction]:
            raise ValueError(f'Replacement physical EDF {direction} differ')


def replace_kernel(baseline, output, kernel_id, replacement, *, verify_official=True):
    """Write a candidate FXBX that substitutes one previously screened EDF.

    `replacement` is the contract returned by the FuryNo5 compiler. Every
    invocation of the chosen kernel receives the same substitution. Tensor
    bindings, weights, state and source metadata retain their original contract.
    The caller must still qualify the complete candidate by replaying the model.
    This operation never captures a graph or invokes the compiler.
    """
    from fxbex.execution_fxb import _archive_plan
    from .fxb_export.execution_fxb import export_execution_plan
    from .io import file_digest

    output = Path(output).absolute()
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    candidate = Path(replacement['edf_path']).absolute()
    if (candidate.suffix != '.edf' or candidate.is_symlink() or not candidate.is_file()
            or file_digest(candidate) != replacement['edf_sha256']):
        raise ValueError('Expected unchanged replacement EDF')
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='.kernel-replacement-', dir=output.parent) as directory:
        with ZipFile(baseline) as archive:
            plan = _archive_plan(archive)
            _assert_compatible(plan, kernel_id, replacement)
            for index, (name, kernel) in enumerate(plan['kernels'].items()):
                member = kernel.pop('member')
                info = archive.getinfo(member)
                if (not info.file_size or info.flag_bits & 1
                        or S_IFMT(info.external_attr >> 16) not in (0, S_IFREG)):
                    raise ValueError(f'Expected a nonempty regular EDF in the baseline for {name}')
                # Never use archive names to determine filesystem paths.
                target = Path(directory) / f'kernel-{index:04d}.edf'
                reused = name != kernel_id
                digest = sha256()
                with archive.open(info) as stream, (target.open('xb') if reused else nullcontext()) as staged:
                    for block in iter(lambda: stream.read(1024**2), b''):
                        digest.update(block)
                        if staged is not None:
                            staged.write(block)
                if digest.hexdigest() != kernel['edf_sha256']:
                    raise ValueError(f'Baseline EDF hash changed for {name}')
                kernel['edf_path'] = str(target if reused else candidate)
            changed = plan['kernels'][kernel_id]
            original_hash = changed['edf_sha256']
            changed['edf_sha256'] = replacement['edf_sha256']
            changed['abi'] = replacement['abi']
        result = export_execution_plan(plan, output, verify_official=verify_official)
    return result | {
        'replaced_kernel': kernel_id,
        'replaced_calls': sum(step['kernel'] == kernel_id
                              for entry in plan['entries'].values() for step in entry['steps']),
        'original_edf_sha256': original_hash,
        'replacement_edf_sha256': changed['edf_sha256'],
        'unchanged_kernels': len(plan['kernels']) - 1,
    }
