"""Plan EDF boundaries for the split compile modes, and predict which units may outgrow compiler memory.

Measured on the Qwen-Image-Edit DiT at a 40 GiB process-tree limit: compiler memory follows how many dense
contractions share one unit (worse with a reduction or attention over them), not tensor size alone.
The prediction only labels units; the plan itself balances weights under the mode's EDF limit.
6 linears pass, their qk-RMSNorm passes, both together do not. A wrong prediction is safe: a missed region is
still bisected after the compiler rejects it, so limits above 40 GiB are scaled up (cut less, not more).
"""
from .coarse_adaptive import CONTRACTION, ELEMENTWISE, SHAPE_ONLY, never_cut, one_breath

CALIBRATED_BYTES = 40 * 2**30
MAX_DENSE = 6              # dense contractions per unit
MAX_DENSE_REDUCED = 4      # ... when the unit also has a reduction or attention
MAX_DENSE_OUTPUT = 200 * 2**20  # summed contraction output when there are two or more (FFN 240 MiB failed)
MIN_UNIT_WEIGHT = 300 * 2**20   # an EDF holding fewer weights is not worth its boundary (chosen, not measured)

DENSE = ('linear', 'matmul', 'mm', 'bmm', 'einsum', 'conv1d', 'conv2d', 'conv3d', 'convolution')
ATTENTION = 'scaled_dot_product'
REDUCTION = ('mean', 'sum', 'softmax', 'log_softmax', 'norm', 'linalg_vector_norm', 'var', 'layer_norm')


def op_name(target):
    return str(target).removeprefix('aten.').split('.')[0]


def is_dense(op):
    return op in DENSE or op.startswith(ATTENTION)


def source_call(row):
    """The chunks a split plan made of one layer are one contraction to the compiler's memory, not many."""
    path = (row.get('modules') or [''])[-1]
    return path.rsplit('.split_chunk_', 1)[0] if '.split_chunk_' in path else row.get('name', id(row))


def hazards(rows):
    dense = [r for r in rows if is_dense(r.get('op', ''))]
    reduced = any(r.get('op', '') in REDUCTION or r.get('op', '').startswith(ATTENTION) for r in rows)
    return dict(dense=len({source_call(r) for r in dense}), reduced=reduced, dense_output=sum(r.get('out_bytes', 0) for r in dense))


def risky(rows, budget_bytes):
    """Reason string when this region is predicted to exceed ``budget_bytes``, else None."""
    h, scale = hazards(rows), budget_bytes / CALIBRATED_BYTES
    if h['dense'] < 2:
        return None  # one contraction cannot be bisected apart: that is a FuryFast layer split
    if h['dense'] > max(2, round(MAX_DENSE * scale)):
        return f"{h['dense']} dense ops"
    if h['reduced'] and h['dense'] > max(2, round(MAX_DENSE_REDUCED * scale)):
        return f"{h['dense']} dense ops with reduction/attention"
    if h['dense_output'] > MAX_DENSE_OUTPUT * scale:
        return f"{h['dense_output'] >> 20} MiB dense output"
    return None


def boundary_bytes(nodes, regions):
    """Bytes each region hands to later ones, summed: what the execution graph has to write and read back."""
    where = {name: i for i, region in enumerate(regions) for name in region}
    crossing = {name for n in nodes for name in n.get('inputs', ()) if name in where and where[name] < where[n['name']]}
    return sum(n.get('out_bytes', 0) for n in nodes if n['name'] in crossing)


def cut_points(rows, levels=None):
    """Positions that are a complete module boundary at some level above ``levels`` and may be cut."""
    points = set()
    for skip in (frozenset(), SHAPE_ONLY):
        for level in range(max((len(r['modules']) for r in rows), default=0) if levels is None else levels):
            intervals = {}
            for index, row in enumerate(rows):
                if row.get('op') in skip or len(row['modules']) <= level or not row['modules'][level]:
                    continue
                first, _ = intervals.get(row['modules'][level], (index, index))
                intervals[row['modules'][level]] = (first, index)
            inside = set()
            for first, last in intervals.values():
                inside.update(range(first+1, last+1))
            points |= {p for first, last in intervals.values() for p in (first, last+1)} - inside
    return sorted(p for p in points - never_cut(rows) - one_breath(rows) if 2 <= p <= len(rows)-2)


def cut_table(rows):
    """For every position p: (a cut there parts a contraction from its activation, bytes that cross it)."""
    index = {r['name']: i for i, r in enumerate(rows)}
    chained, last, stuck, read = set(), {}, {}, set()
    for i, row in enumerate(rows):
        op, inputs = row.get('op'), row.get('inputs', ())
        if op in CONTRACTION or op in ELEMENTWISE and chained.intersection(inputs):
            chained.add(row['name'])
        for name in inputs:
            if name in index:
                last[name] = i
                if name not in read:   # first reader, as in cut_cost
                    read.add(name)
                    if name in chained and op in ELEMENTWISE:
                        stuck[name] = i
    size, sticky = [0]*(len(rows)+2), [0]*(len(rows)+2)
    for table, ends, weight in ((size, last, lambda n: rows[index[n]].get('out_bytes', 0)), (sticky, stuck, lambda n: 1)):
        for name, end in ends.items():   # the value crosses every cut after its producer up to its last reader
            table[index[name]+1] += weight(name)
            table[end+1] -= weight(name)
    running = [0, 0]
    out = []
    for p in range(len(rows)+1):
        running = [running[0]+sticky[p], running[1]+size[p]]
        out.append((running[0] > 0, running[1]))
    return out


def _smallest_cap(points, held, count):
    """Smallest weight every unit can stay under when cutting only at ``points`` into at most ``count`` units."""
    def fits(cap):
        units, start = 1, 0
        for previous, point in zip(points, points[1:]):
            if held[point]-held[start] > cap:
                if held[point]-held[previous] > cap:
                    return False
                units, start = units+1, previous
        return units <= count

    low, high = held[-1]//count, held[-1]
    while low < high:
        middle = (low+high)//2
        low, high = (low, middle) if fits(middle) else (middle+1, high)
    return low


def plan_units(nodes, max_units):
    """Source-ordered regions: at most ``max_units``, weights balanced, fewest bytes handed between them.

    Uses the coarsest module level that balances within a quarter of even (blocks before their parts),
    and no more units than leave each at least ``MIN_UNIT_WEIGHT``. Predicts nothing: a unit the compiler
    rejects is bisected afterwards.
    """
    names = [n['name'] for n in nodes]
    held = [0]
    for node in nodes:
        held.append(held[-1]+node.get('weight_bytes', 0))
    count = max(1, min(max_units, held[-1]//MIN_UNIT_WEIGHT))
    if count == 1:
        return [names]
    best = None
    for levels in range(1, max(len(n['modules']) for n in nodes)+1):
        points = [0, *cut_points(nodes, levels), len(nodes)]
        cap = _smallest_cap(points, held, count)
        if best is None or cap < best[0]:
            best = (cap, points)
        if cap <= 1.25*held[-1]/count:
            break
    if best is None:
        return [names]
    cap, points = best
    table = cut_table(nodes)
    layer, found = {0: ((0, 0), [])}, None   # position -> ((split activations, bytes), cuts) with exactly k units
    for _ in range(count):
        following = {}
        for j in range(1, len(points)):
            for i in range(j-1, -1, -1):
                start, end = points[i], points[j]
                if held[end]-held[start] > cap:
                    break
                if start in layer:
                    (sticky, size), cuts = layer[start]
                    if start:
                        sticky, size, cuts = sticky+table[start][0], size+table[start][1], [*cuts, start]
                    if end not in following or (sticky, size) < following[end][0]:
                        following[end] = ((sticky, size), cuts)
        layer = following
        if len(nodes) in layer and (found is None or layer[len(nodes)][0] < found[0]):
            found = layer[len(nodes)]
    edges = [0, *found[1], len(nodes)]
    return [names[a:b] for a, b in zip(edges, edges[1:])]


def describe(nodes, regions, budget_bytes):
    """What FuryFast draws: every layer in order with its EDF, what each EDF holds and what crosses each cut."""
    by_name = {n['name']: n for n in nodes}
    table, layers, units, cuts, position = cut_table(nodes), [], [], [], 0
    for unit, region in enumerate(regions):
        rows = [by_name[name] for name in region]
        for row in rows:
            op = row.get('op', '')
            if not is_dense(op):
                continue
            path = (row['modules'] or ['?'])[-1]
            layer = dict(name=path.split('.split_call_')[0], op=op, unit=unit, count=1,
                         chunked='.split_chunk_' in path)
            if layers and all(layers[-1][k] == layer[k] for k in ('name', 'op', 'unit', 'chunked')):
                layers[-1]['count'] += 1
            else:
                layers.append(layer)
        units.append(dict(weight_bytes=sum(r.get('weight_bytes', 0) for r in rows), dense=hazards(rows)['dense'],
                          risk=risky(rows, budget_bytes) or ''))
        if unit:
            cuts.append(dict(after_unit=unit-1, bytes=table[position][1], splits_activation=table[position][0]))
        position += len(region)
    return dict(layers=layers, units=units, cuts=cuts)
