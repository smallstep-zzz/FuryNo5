"""Generate the trusted, typed Furiosa Opt project for a frozen BF16 graph."""

from pathlib import Path
import re

from .io import InputError, file_digest, write_json
from .visa_graph import NUMERIC_CONTRACT, SCHEMA as PLAN_SCHEMA
from .visa_v2 import Gemm, SCHEMA, TOOLCHAIN, _CARGO, _HOST_CARGO, emit


GRAPH_CRATE = 'fury_visa_graph'
RUNNER = 'fury-visa-graph'
_IDENTIFIER = re.compile(r'[A-Za-z_][A-Za-z0-9_]{0,127}')
_DEVICE_ATTRIBUTES = '#![feature(proc_macro_hygiene, stmt_expr_attributes, register_tool)]\n#![register_tool(furiosa_opt)]'
_CAST = '        .cast::<bf16, m![J % 8 # 16]>()\n        .commit_trim::<m![J % 8]>()'
_RELU = '        .commit_trim::<m![J % 8]>()\n        .commit_cast_relu::<bf16>()'


def generate_graph_project(plan, output, *, whole=False, aligned=False, dm=False):
    """Lower admitted topological steps to one native runner and typed device entries."""
    if not isinstance(plan, dict) or plan.get('schema') != PLAN_SCHEMA:
        raise InputError('Expected a FuryNo5vISA graph plan')
    if dm and (not whole or not aligned):
        raise InputError('A DM-resident group requires a whole, output-aligned graph candidate')
    values = plan.get('values')
    if not isinstance(values, dict) or not values:
        raise InputError('Graph plan needs a value table')
    shapes = {}
    resident = set()
    for name, value in values.items():
        if not isinstance(name, str) or _IDENTIFIER.fullmatch(name) is None:
            raise InputError(f'Invalid graph value name: {name!r}')
        if not isinstance(value, dict) or value.get('dtype') != 'bf16':
            raise InputError(f'Graph value {name} needs BF16 metadata')
        shape = value.get('shape')
        if (not isinstance(shape, list) or len(shape) != 2
                or any(type(size) is not int or not 16 <= size <= 1024 for size in shape)):
            raise InputError(f'Graph value {name} needs a bounded static matrix shape')
        source = value.get('source')
        if source not in ('input', 'constant', 'kernel'):
            raise InputError(f'Unknown graph value source for {name}')
        if source != 'kernel':
            resident.add(name)
        shapes[name] = tuple(shape)

    inputs = plan.get('inputs')
    outputs = plan.get('outputs')
    if (not isinstance(inputs, list) or not all(isinstance(name, str) for name in inputs)
            or len(inputs) != len(set(inputs))
            or set(inputs) != {name for name, value in values.items() if value['source'] == 'input'}
            or not isinstance(outputs, list) or not outputs
            or not all(isinstance(name, str) and name in shapes for name in outputs)):
        raise InputError('Invalid graph input or output references')

    steps = plan.get('steps')
    if not isinstance(steps, list) or not steps:
        raise InputError('Graph compilation requires at least one kernel')
    output_ids = set(outputs)
    remaining = {name: 0 for name in shapes}
    for step in steps:
        if not isinstance(step, dict) or not isinstance(step.get('inputs'), list):
            raise InputError('Invalid graph step')
        for name in step['inputs']:
            if not isinstance(name, str) or name not in values:
                raise InputError('Graph step refers to an unknown value')
            remaining[name] += 1

    kernels = []
    device_sources = {}
    bounds_code = []
    launch_code = []
    defined = set(resident)
    live = set(resident)
    for index, step in enumerate(steps):
        step_id = f'kernel_{index}'
        if step.get('id') != step_id or step.get('op') != 'gemm':
            raise InputError(f'Expected a GEMM step named {step_id}')
        if step.get('epilogue') not in ('none', 'relu') or len(step['inputs']) != 2:
            raise InputError(f'Unsupported GEMM epilogue or operand count in {step_id}')
        a, b = step['inputs']
        out = step.get('output')
        if (not isinstance(out, str) or out not in values or out in defined
                or a not in live or b not in live):
            raise InputError(f'Invalid or unavailable tensor at {step_id}')
        dimensions = step.get('gemm')
        if not isinstance(dimensions, dict) or set(dimensions) != {'m', 'n', 'k'}:
            raise InputError(f'Missing GEMM dimensions in {step_id}')
        gemm = Gemm.parse(dict(dimensions, schema=SCHEMA, operation='gemm', dtype='bf16', rhs_layout='nk'))
        if (shapes[a], shapes[b], shapes[out]) != ((gemm.m, gemm.k), (gemm.n, gemm.k), (gemm.m, gemm.n)):
            raise InputError(f'Incompatible rank-two operand shapes at {step_id}')
        tile = gemm.mappings()[0]
        if aligned:
            aligned_tiles = [candidate for candidate in gemm.mappings(output_dma=True, input_dma=True)
                             if candidate[1] >= 128]
            if not aligned_tiles:
                raise InputError(f'{step_id} has no admitted 256-byte output tile')
            tile = min(aligned_tiles, key=lambda candidate: (candidate[1], abs(candidate[0] - 32)))
        source = emit(gemm, tile).replace(_DEVICE_ATTRIBUTES + '\n', '', 1)
        if step['epilogue'] == 'relu':
            if source.count(_CAST) != 1:
                raise InputError('The GEMM generator no longer exposes the checked cast sequence')
            source = source.replace(_CAST, _RELU)
        device_sources[step_id] = source
        kernels.append({
            'step': step_id, 'entry': f'{GRAPH_CRATE}::{step_id}::gemm_kernel',
            'image': f'{step_id}.bin', 'tile': list(tile), 'epilogue': step['epilogue'],
            'contiguous_output_row_bytes': 2 * tile[1],
        })

        defined.add(out)
        live.add(out)
        remaining[a] -= 1
        remaining[b] -= 1
        release = step.get('release')
        expired = {name for name in (a, b, out) if remaining[name] == 0 and name not in output_ids}
        # Input and constant storage is kept for repeated execution.
        if (not isinstance(release, list) or not all(isinstance(name, str) for name in release)
                or len(release) != len(set(release)) or set(release) - expired
                or expired - resident - set(release)):
            raise InputError(f'Graph liveness is inconsistent at {step_id}')
        bounds_code.append(f'    check_bound(&mut bounds, "{a}", "{b}", "{out}", {gemm.k})?;')
        launch_code.extend([
            '    {',
            f'        use {GRAPH_CRATE}::{step_id}::{{I, J, K, gemm_kernel}};',
            f'        let a: HbmTensor<bf16, m![1], m![I, K]> = value(&live, resident, "{a}")?.alias(..)?.try_into()?;',
            f'        let b: HbmTensor<bf16, m![1], m![J, K]> = value(&live, resident, "{b}")?.alias(..)?.try_into()?;',
            '        let output = device.launch(gemm_kernel, (&a, &b)).await?;',
            f'        live.insert("{out}", output.into_buffer());',
            '    }',
        ])
        for name in release:
            if name not in resident:
                live.remove(name)
                launch_code.append(f'    live.remove("{name}");')

    if defined != set(shapes) or not output_ids <= live:
        raise InputError('Graph has unproduced or unavailable values')
    if whole:
        kernels, device_sources, launch_code = _whole_pair(steps, outputs, kernels, device_sources, dm=dm)

    root = Path(output).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=False)
    source_dir = root/'src'
    source_dir.mkdir()
    values_source = ', '.join(f'("{name}", {shapes[name][0] * shapes[name][1] * 2})' for name in sorted(resident))
    outputs_source = ', '.join(f'"{name}"' for name in dict.fromkeys(outputs))
    registry_source = ',\n'.join(
        f'    ("{row["step"]}", "{row["entry"]}", "{row["image"]}")' for row in kernels
    )
    replacements = {
        '@INPUTS@': values_source, '@OUTPUTS@': outputs_source, '@REGISTRY@': registry_source,
        '@BOUNDS@': '\n'.join(bounds_code), '@LAUNCHES@': '\n'.join(launch_code),
    }
    runtime = Path(__file__).with_name('visa_graph_runtime.rs').read_text(encoding='utf8')
    for pattern, body in replacements.items():
        if runtime.count(pattern) != 1:
            raise InputError(f'Missing or duplicate graph template field {pattern}')
        runtime = runtime.replace(pattern, body)
    (source_dir/'main.rs').write_text(runtime, encoding='utf8')
    for name, source in device_sources.items():
        path = source_dir/f'{name}.rs'
        path.write_text(source, encoding='utf8')
    for row in kernels:
        row['source_sha256'] = file_digest(source_dir/f'{row["step"]}.rs')
    (source_dir/'lib.rs').write_text(
        _DEVICE_ATTRIBUTES + '\n' + ''.join(f'pub mod {name};\n' for name in device_sources), encoding='utf8',
    )
    cargo = _CARGO.replace('fury_visa_gemm', GRAPH_CRATE)
    cargo += _HOST_CARGO.replace('fury-visa-gemm', RUNNER).replace('src/gemm.rs', 'src/main.rs')
    (root/'Cargo.toml').write_text(cargo, encoding='utf8')
    (root/'rust-toolchain.toml').write_text(f'[toolchain]\nchannel = "{TOOLCHAIN}"\n', encoding='utf8')
    write_json(root/'plan.json', plan)
    result = {
        'schema': 'furyno5.visa-graph-project.v1', 'kernels': kernels,
        'runner': f'target/release/{RUNNER}', 'host_source_sha256': file_digest(source_dir/'main.rs'),
        'arithmetic': NUMERIC_CONTRACT,
        'status': 'generated',
    }
    write_json(root/'build.json', result)
    return result


def _whole_pair(steps, outputs, kernels, device_sources, *, dm):
    """Group a direct pair under a single device entry."""
    if len(steps) != 2:
        raise InputError('The whole-device candidate requires two dependent GEMM steps')
    first, second = steps
    edge = first['output']
    if (second['inputs'][0] != edge or second['inputs'][1] == edge
            or outputs != [second['output']] or second['release'] != [edge]):
        raise InputError('The whole-device candidate requires a private direct intermediate')

    first_name = first['id']
    first_shape, second_shape = first['gemm'], second['gemm']
    projected = []
    for index, (step, axes) in enumerate(((first, {'J': 'H'}), (second, {'K': 'H'}))):
        src = device_sources[step['id']]
        _, separator, projection = src.partition('pub type Slice')
        if not separator:
            raise InputError('Expected checked slice and lane definitions')
        projection = (separator + projection).replace('#[device(chip = 1)]\n', '', 1)
        names = {**axes, 'Slice': f'Slice{index}', 'Lane': f'Lane{index}',
                 'gemm_kernel': f'projection_{index}'}
        projection = re.sub(r'\b\w+\b', lambda part: names.get(part[0], part[0]), projection)
        projected.append(projection)
    tiles = [kernel['tile'] for kernel in kernels]
    if dm:
        projected, tiles = _place_hidden_in_dm(projected, tiles, first_shape, second_shape)
    source = f'''// Generated FuryNo5vISA two-projection group.
use furiosa_opt_std::prelude::*;

axes![I = {first_shape["m"]}, K = {first_shape["k"]}, H = {first_shape["n"]}, J = {second_shape["n"]}];
pub type Chip = m![1];
pub type Cluster = m![1 # 2];

{''.join(projected)}
#[device(chip = 1)]
pub fn graph_kernel(
    device: &mut Device,
    a: &HbmTensor<bf16, Chip, m![I, K]>,
    b: &HbmTensor<bf16, Chip, m![H, K]>,
    c: &HbmTensor<bf16, Chip, m![J, H]>,
) -> HbmTensor<bf16, Chip, m![I, J]> {{
    let hidden = projection_0(device, a, b);
    projection_1(device, &hidden, c)
}}
'''
    a, b = first['inputs']
    c = second['inputs'][1]
    output = second['output']
    launches = [
        '    {',
        f'        use {GRAPH_CRATE}::{first_name}::{{I, J, K, H, graph_kernel}};',
        f'        let a: HbmTensor<bf16, m![1], m![I, K]> = value(&live, resident, "{a}")?.alias(..)?.try_into()?;',
        f'        let b: HbmTensor<bf16, m![1], m![H, K]> = value(&live, resident, "{b}")?.alias(..)?.try_into()?;',
        f'        let c: HbmTensor<bf16, m![1], m![J, H]> = value(&live, resident, "{c}")?.alias(..)?.try_into()?;',
        '        let output = device.launch(graph_kernel, (&a, &b, &c)).await?;',
        f'        live.insert("{output}", output.into_buffer());',
        '    }',
    ]
    group = {
        'step': first_name, 'entry': f'{GRAPH_CRATE}::{first_name}::graph_kernel',
        'image': f'{first_name}.bin', 'logical_steps': [first_name, second['id']],
        'grouped_value_storage': 'DM' if dm else 'HBM', 'tiles': tiles,
        'contiguous_output_row_bytes': kernels[-1]['contiguous_output_row_bytes'],
    }
    return [group], {first_name: source}, launches


def _place_hidden_in_dm(projections, tiles, first, second):
    row, partial_hidden = tiles[0]
    next_row, output_tile = tiles[1]
    hidden = first['n']
    if (row != next_row or hidden % 8
            or 2 * max(hidden * first['k'], output_tile * second['k']) > 64 * 1024):
        raise InputError('The DM group exceeds aligned row or 64 KiB TRF admission')
    up, down = projections
    local = f'DmTensor<bf16, Chip, Cluster, Slice1, m![I % {row}, H]>'
    src_return = ') -> HbmTensor<bf16, Chip, m![I, H]> {'
    src_write = '    output.to_hbm(&mut device.tdma)'
    load = f'    let a: {local} = a.to_dm(&mut device.tdma);\n'
    if any(text.count(pattern) != 1 for text, pattern in (
            (up, src_return), (up, src_write), (down, load),
            (down, 'a: &HbmTensor<bf16, Chip, m![I, H]>,'))):
        raise InputError('The generated pair no longer exposes its expected hidden boundary')
    # Each downstream output slice gets a full hidden row; the extra J slice
    # dimension broadcasts upstream operands. This trades duplicate compute for
    # eliminating the write/load of the hidden row at the HBM boundary.
    up = re.sub(r'pub type Slice0 = [^;]+;', 'pub type Slice0 = Slice1;', up)
    up = up.replace(f'H % {partial_hidden}', 'H')
    up = up.replace(f'H / 8 % {partial_hidden // 8}', 'H / 8')
    up = up.replace(src_return, f') -> {local} {{').replace(src_write, '    output')
    down = down.replace('a: &HbmTensor<bf16, Chip, m![I, H]>,', f'a: &{local},').replace(load, '')
    return [up, down], [[row, hidden], tiles[1]]
