"""Bounded triangular values and identity constants through one static row template."""
from dataclasses import dataclass
from math import isfinite, isnan, prod
import struct

from .edf_export import _tensor
from .tcl_layout import _strides

TARGETS = {'aten.tril.default': 'tril', 'aten.triu.default': 'triu',
           'aten.masked_fill.Scalar': 'masked_fill',
           'aten.eye.default': 'eye', 'aten.eye.m': 'eye'}
DTYPES = {'bfloat16': 'bf16', 'float32': 'f32'}


@dataclass(frozen=True)
class StructuredProgram:
    dsl: str
    shape: tuple
    dtype: str


def matrix_condition(operation, row, column, diagonal=0):
    """One coordinate predicate shared by numeric triangles, masks and eye."""
    if operation == 'tril':return column-row <= diagonal
    if operation == 'triu':return column-row >= diagonal
    if operation == 'eye':return column-row == diagonal
    raise ValueError('unknown structured matrix condition')


def condition_template(operation, rows, columns, diagonal=0):
    """Emit bounded 0/1 integer rows using full/concat, never tensor data."""
    if (type(rows) is not int or type(columns) is not int or not 1 <= rows <= 128
            or not 1 <= columns <= 128 or type(diagonal) is not int
            or not -(1 << 63) <= diagonal < 1 << 63):
        raise ValueError('structured matrix needs static integer dimensions 1..128 and int64 diagonal')
    sizes = {'R': rows, 'C': columns, 'Row': 1}
    lines, values = [], []
    for row in range(rows):
        runs = []
        for column in range(columns):
            bit = int(matrix_condition(operation, row, column, diagonal))
            if runs and runs[-1][0] == bit:runs[-1][1] += 1
            else:runs.append([bit, 1])
        pieces = []
        for i, (bit, width) in enumerate(runs):
            axis = 'C' if width == columns else f'W{row}_{i}'
            sizes[axis] = width
            name = f'r{row}_{i}'
            lines.append(f'    {name}: [Row, {axis}]/i32 = full({bit})')
            pieces.append(name)
        name = f'row{row}'
        expression = 'reshape(' + pieces[0] + ')' if len(pieces) == 1 else 'concat([' + ', '.join(pieces) + '])'
        lines.append(f'    {name}: [Row, C]/i32 = {expression}')
        values.append(name)
    expression = 'reshape(' + values[0] + ')' if rows == 1 else 'concat([' + ', '.join(values) + '])'
    lines.append('    condition: [R, C]/i32 = ' + expression)
    return sizes, lines


def _attributes(node, names, defaults=None, *, tensor=True):
    start = int(tensor)
    if len(node.args) < start or len(node.args)-start > len(names):
        raise ValueError('unqualified structured matrix arity')
    positional = dict(zip(names, node.args[start:]))
    if set(node.kwargs)-set(names)-set(defaults or {}) or set(node.kwargs) & set(positional):
        raise ValueError('unknown or duplicate structured matrix attributes')
    return dict(defaults or {}) | positional | dict(node.kwargs)


def _static_triangle(mask):
    import torch
    if not isinstance(mask, torch.fx.Node) or str(mask.target) not in ('aten.tril.default', 'aten.triu.default'):
        raise ValueError('masked_fill requires a proven static ones triangle; dynamic boolean masks are not qualified')
    attrs = _attributes(mask, ('diagonal',), {'diagonal': 0})
    ones = mask.args[0]
    if not isinstance(ones, torch.fx.Node) or str(ones.target) != 'aten.ones.default':
        raise ValueError('masked_fill requires literal boolean ones, not external mask values')
    fill = _attributes(ones, ('size',), {'dtype': None, 'device': None, 'layout': None, 'pin_memory': None}, tensor=False)
    shape = fill.get('size')
    if (not isinstance(shape, (tuple, list)) or len(shape) != 2 or fill['dtype'] is not torch.bool
            or fill['layout'] not in (None, torch.strided) or fill['pin_memory'] not in (None, False)
            or fill['device'] is not None and torch.device(fill['device']).type != 'cpu'):
        raise ValueError('static triangle requires explicit CPU boolean ones of rank two')
    for node in (ones, mask):
        spec = _tensor(node.meta.get('val'), node.name)
        if spec['dtype'] != 'bool' or tuple(spec['shape']) != tuple(shape):
            raise ValueError('static triangle metadata differs from literal construction')
    condition_template(TARGETS[str(mask.target)], *shape, attrs['diagonal'])
    return TARGETS[str(mask.target)], attrs['diagonal'], ones


def structured_request(node):
    """Return numeric operands, static attributes, and safely consumed mask nodes."""
    import torch
    operation = TARGETS.get(str(node.target))
    if node.op != 'call_function' or operation is None:
        raise ValueError('unknown structured matrix operator')
    consumed = set()
    if operation == 'eye':
        names = ('n', 'm') if str(node.target) == 'aten.eye.m' else ('n',)
        attrs = _attributes(node, names, {'dtype': None, 'layout': None, 'device': None, 'pin_memory': None}, tensor=False)
        result = _tensor(node.meta.get('val'), node.name)
        n = attrs.get('n');m = attrs.get('m', n)
        if (attrs['dtype'] is not None and str(attrs['dtype']).removeprefix('torch.') != result['dtype']
                or attrs['layout'] not in (None, torch.strided) or attrs['pin_memory'] not in (None, False)
                or attrs['device'] is not None and torch.device(attrs['device']).type != 'cpu'):
            raise ValueError('eye needs a qualified CPU floating output')
        operands, attrs = [], {'operation': 'eye', 'shape': [n, m], 'dtype': result['dtype']}
    else:
        if not node.args or not isinstance(node.args[0], torch.fx.Node):
            raise ValueError('structured matrix requires one tensor input node')
        operands = [node.args[0]]
        if operation == 'masked_fill':
            attrs = _attributes(node, ('mask', 'value'))
            if set(attrs) != {'mask', 'value'}:raise ValueError('masked_fill needs explicit mask and scalar fill')
            mask = attrs['mask'];triangle, diagonal, ones = _static_triangle(mask)
            attrs = {'operation': 'masked_fill', 'triangle': triangle, 'diagonal': diagonal,
                     'value': _encoded_fill(attrs['value'])}
            source = _tensor(operands[0].meta.get('val'), operands[0].name)
            if tuple(mask.meta['val'].shape) != tuple(source['shape'][-2:]):
                raise ValueError('static mask must exactly match the final matrix dimensions')
            if set(mask.users) <= {node}:
                consumed.add(mask)
                if set(ones.users) <= consumed:consumed.add(ones)
        else:
            attrs = {'operation': operation} | _attributes(node, ('diagonal',), {'diagonal': 0})
    specs = [_tensor(operand.meta.get('val'), operand.name) for operand in operands]
    program = build_structured(specs, attrs)
    result = _tensor(node.meta.get('val'), node.name)
    if tuple(result['shape']) != program.shape or result['dtype'] != program.dtype:
        raise ValueError('structured matrix output metadata differs from its value contract')
    return operands, attrs, consumed


def _encoded_fill(value):
    if type(value) is str and value in ('-inf', 'inf'):return value
    if type(value) not in (int, float):raise ValueError('matrix fill must be a static floating scalar')
    try:finite = isfinite(value)
    except OverflowError:raise ValueError('matrix fill must fit its declared dtype exactly') from None
    if isnan(value):raise ValueError('NaN fill has no qualified scalar payload contract')
    return value if finite else '-inf' if value < 0 else 'inf'


def _float_literal(value, dtype):
    value = _encoded_fill(value)
    if type(value) is str:return 'f' + value
    if type(value) not in (int, float):raise ValueError('matrix fill must be a static floating scalar')
    try:value = float(value);packed = struct.pack('!f', value)
    except (OverflowError, struct.error):raise ValueError('matrix fill must fit its declared dtype exactly') from None
    if isnan(value) or (isfinite(value) and (struct.unpack('!f', packed)[0] != value
                                            or dtype == 'bfloat16' and int.from_bytes(packed, 'big') & 0xffff)):
        raise ValueError('matrix fill must be exact BF16/FP32 or infinity; no implicit narrowing')
    if not isfinite(value):return 'f-inf' if value < 0 else 'finf'
    return 'f' + repr(value)


def numeric_masked_fill_request(node):
    """Select a scalar by a dense int32 predicate without creating a bool EDF edge."""
    import torch

    if len(node.args) != 3 or node.kwargs:
        raise ValueError('masked fill requires explicit positional operands')
    source, mask, fill = node.args
    if not isinstance(source, torch.fx.Node) or not isinstance(mask, torch.fx.Node):
        raise ValueError('masked fill requires tensor operands')
    if (str(mask.target) not in ('aten.bitwise_not.default', 'aten.logical_not.default')
            or len(mask.args) != 1 or mask.kwargs):
        raise ValueError('masked fill needs a closed numeric predicate')
    truth = mask.args[0]
    if (not isinstance(truth, torch.fx.Node) or not (
            str(truth.target) == 'aten.to.dtype' and len(truth.args) == 2
            and truth.args[1] == torch.bool and not truth.kwargs
            or str(truth.target) == 'aten._to_copy.default' and len(truth.args) == 1
            and truth.kwargs == {'dtype': torch.bool})):
        raise ValueError('predicate needs an explicit numeric to bool conversion')
    condition = truth.args[0]
    if not isinstance(condition, torch.fx.Node) or set(mask.users) != {node}:
        raise ValueError('numeric mask intermediate escapes')
    operands = [source, condition]
    specs = [_tensor(v.meta.get('val'), v.name) for v in operands]
    attrs = {'operation': 'numeric_masked_fill', 'value': _encoded_fill(fill)}
    program = build_structured(specs, attrs)
    output = _tensor(node.meta.get('val'), node.name)
    if tuple(output['shape']) != program.shape or output['dtype'] != program.dtype:
        raise ValueError('numeric masked fill output contract differs')
    consumed = {mask}
    if set(truth.users) == {mask}:
        consumed.add(truth)
    return operands, attrs, consumed


def build_structured(specs, attrs):
    if not isinstance(specs, (list, tuple)) or not isinstance(attrs, dict):
        raise ValueError('structured matrix needs tensor specifications and static attributes')
    operation = attrs.get('operation')
    if operation == 'numeric_masked_fill':
        if len(specs) != 2 or set(attrs) != {'operation', 'value'}:
            raise ValueError('numeric masked fill needs values, predicate and a scalar')
        values, condition = specs
        shape, dtype = tuple(values['shape']), values['dtype']
        if (dtype not in DTYPES or condition['dtype'] != 'int32' or tuple(condition['shape']) != shape
                or not 1 <= len(shape) <= 5 or any(type(n) is not int or n < 1 for n in shape)
                or any(tuple(s['stride']) != _strides(shape) for s in specs)
                or 12 * prod(shape) > 128 << 20):
            raise ValueError('numeric masked fill needs equal dense float and int32 shapes')
        axes = [f'A{i}' for i in range(len(shape))]
        bindings = ', '.join(f'{axis}={size}' for axis, size in zip(axes, shape))
        checks = ''.join(f'    assert {axis} == {size}\n' for axis, size in zip(axes, shape))
        geometry = '[' + ', '.join(axes) + ']'
        typed = f'{geometry}/{DTYPES[dtype]}'
        literal = _float_literal(attrs['value'], dtype)
        # Flatten equivalent dense tensors before the mixed integer/float select.
        # This also fixes the compiler's untagged singleton batch shape.
        bindings += f', N={prod(shape)}'
        checks += f'    assert N == {prod(shape)}\n'
        flat = f'[N]/{DTYPES[dtype]}'
        source = (f'def numeric_masked_fill<{bindings}>(p0: {typed}, p1: {geometry}/i32, N: Axis) -> {typed}:\n'
                  + checks
                  + f'    values: {flat} = reshape(p0)\n'
                  '    predicate: [N]/i32 = reshape(p1)\n'
                  f'    selected: {flat} = tk.Elementwise(\n'
                  '        %0 = read(values)\n        %1 = read(predicate)\n'
                  f'        %2 = ve.exec(if %1 != i0 {{ %0 }} else {{ {literal} }})\n'
                  f'        write.to({flat})\n    )\n'
                  f'    y: {typed} = reshape(selected)\n    return y\n')
        return StructuredProgram(source, shape, dtype)
    if operation == 'eye':
        if specs or set(attrs) != {'operation', 'shape', 'dtype'}:
            raise ValueError('eye preparation has no runtime inputs and needs explicit shape/dtype')
        shape, dtype = attrs['shape'], attrs['dtype']
        if not isinstance(shape, (tuple, list)) or len(shape) != 2:
            raise ValueError('eye requires a positive rank-two shape')
    else:
        allowed = {'operation', 'diagonal'} if operation in ('tril', 'triu') else {'operation', 'triangle', 'diagonal', 'value'}
        if (operation not in ('tril', 'triu', 'masked_fill') or len(specs) != 1
                or set(attrs)-allowed or operation == 'masked_fill' and set(attrs) != allowed):
            raise ValueError('numeric structured matrix needs one input and qualified attributes')
        if not isinstance(specs[0], dict):raise ValueError('structured matrix needs a tensor specification')
        shape, dtype, stride = specs[0].get('shape'), specs[0].get('dtype'), specs[0].get('stride')
        if (not isinstance(shape, (tuple, list)) or not 2 <= len(shape) <= 5
                or any(type(n) is not int or n < 1 for n in shape)):
            raise ValueError('structured matrix needs positive static rank 2..5 dimensions')
        if (not isinstance(stride, (tuple, list)) or len(stride) != len(shape)
                or any(type(n) is not int or n < 0 for n in stride)
                or any(n != 1 and actual != expected for n, actual, expected in zip(shape, stride, _strides(shape)))):
            raise ValueError('structured matrix needs dense inputs; pack views explicitly')
    if type(dtype) is not str or dtype not in DTYPES:
        raise ValueError('structured matrix requires explicit BF16/FP32 without casts')
    shape = tuple(shape)
    condition = attrs.get('triangle', operation)
    if operation == 'masked_fill' and condition not in ('tril', 'triu'):
        raise ValueError('masked_fill needs a proven lower or upper triangle')
    sizes, lines = condition_template(condition, *shape[-2:], attrs.get('diagonal', 0))
    if (prod(shape) * {'bfloat16': 2, 'float32': 4}[dtype] * (1 if operation == 'eye' else 2)
            + 3 * prod(shape[-2:]) * 4 > 128 << 20):
        raise ValueError('structured matrix working set exceeds 128 MiB')
    leading = [f'A{i}' for i in range(len(shape)-2)]
    sizes.update(zip(leading, shape[:-2]))
    axes = leading + ['R', 'C']
    typed = '[' + ', '.join(axes) + ']/' + DTYPES[dtype]
    if operation == 'eye':
        body = ['        %0 = read(condition)', '        %1 = ve.exec(%0 to_f31)']
        parameters = []
    else:
        literal = _float_literal(attrs['value'] if operation == 'masked_fill' else 0., dtype)
        expression = f'if %1 != i0 {{ {literal} }} else {{ %0 }}' if operation == 'masked_fill' else f'if %1 != i0 {{ %0 }} else {{ {literal} }}'
        body = ['        %0 = read(p0)', '        %1 = read(condition)', f'        %2 = ve.exec({expression})']
        parameters = [f'    p0: {typed}']
    lines += [f'    y: {typed} = tk.Elementwise(', *body, f'        write.to({typed})', '    )']
    parameters += [f'    {name}: Axis' for name in sizes if operation == 'eye' or name not in axes]
    source = 'def structured_matrix<' + ', '.join(f'{name}={size}' for name, size in sizes.items()) + '>(\n'
    source += ',\n'.join(parameters) + f'\n) -> {typed}:\n'
    source += ''.join(f'    assert {name} == {size}\n' for name, size in sizes.items())
    source += '\n'.join(lines) + '\n    return y\n'
    return StructuredProgram(source, shape, dtype)


def compile_structured(specs, attrs, *, artifact_root=None):
    from .tcl_compiler import compile_source
    program = build_structured(specs, attrs)
    preparation = attrs['operation'] == 'eye'
    attributes = dict(attrs)
    if attrs['operation'] in ('masked_fill', 'numeric_masked_fill'):
        attributes['value'] = _encoded_fill(attrs['value'])
    contract = {'inputs': [dict(spec, name=f'p{i}', kind='user_input', user_index=i) for i, spec in enumerate(specs)],
                'outputs': [{'name': 'y', 'shape': list(program.shape), 'dtype': program.dtype,
                             'stride': list(_strides(program.shape))}],
                'source_identity': {'kind': 'public-structured-matrix',
                                    'operation': 'prepared_constant' if preparation else attrs['operation'],
                                    'attributes': attributes}, 'tcl_rule': 'structured_matrix_select_v1'}
    if preparation:contract['execution_kind'] = 'static_value_preparation'
    return compile_source(program.dsl, contract, artifact_root=artifact_root).contract
