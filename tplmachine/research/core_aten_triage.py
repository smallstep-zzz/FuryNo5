"""Rank blocked overloads using retained model observations and shared rule families."""
from collections import defaultdict

# Classify implementation work rather than treating "no public EDF region rule"
# as one fix. Exact per-input failure reasons are retained independently.
FAMILIES = {
    'layout_and_view': 'as_strided diagonal expand flip permute repeat select slice squeeze sym_is_contiguous',
    'lookup_and_index': '_embedding_bag embedding gather index index_select nonzero',
    'indexed_update': 'index_put masked_scatter scatter scatter_add scatter_reduce resize_',
    'predicate_and_select': 'eq ge gt le lt ne isinf isnan logical_and logical_or logical_not logical_xor where',
    'integer_bitwise': 'bitwise_and bitwise_or bitwise_xor bitwise_not',
    'normalization_and_dropout': '_native_batch_norm_legit _native_batch_norm_legit_no_training _log_softmax native_dropout native_group_norm native_layer_norm',
    'scan': 'cumsum',
    'pooling_and_patch_geometry': '_adaptive_avg_pool2d _adaptive_avg_pool3d adaptive_avg_pool1d avg_pool1d avg_pool2d avg_pool3d col2im max_pool2d_with_indices max_pool3d_with_indices reflection_pad1d reflection_pad2d reflection_pad3d replication_pad2d replication_pad3d',
    'structured_reduction': 'amax amin any argmax argmin max mean min prod sort topk var',
    'contraction_distance_and_fft': '_cdist_forward _fft_r2c _pdist_forward addmm',
    'constructors_and_scalar_outputs': '_local_scalar_dense empty empty_strided fill rand randn randperm',
    'numeric_pointwise': 'acos acosh asin asinh atan atan2 atanh ceil clamp cosh div elu erf expm1 floor fmod hardtanh leaky_relu log log10 log1p log2 maximum minimum pow reciprocal remainder round sinh sqrt tan tanh trunc',
}
PACKET_FAMILIES = {name: family for family, names in FAMILIES.items() for name in names.split()}


def triage(probe, corpus):
    if probe.get('schema') != 'furyno5.core-aten-probe.v1' or probe.get('inventory') != 'core_aten':
        raise ValueError('triage requires a Core ATen probe result')
    if corpus.get('schema') != 'tclmachine.core-aten-coverage.v1':
        raise ValueError('triage needs a model coverage ledger')
    frequency = {row['operator']: row for row in corpus['operators']}
    groups = defaultdict(list)
    for row in probe['operators']:
        if row['status'] != 'blocked_for_tested_inputs':
            continue
        op = row['operator']
        observed = frequency.get(op, {})
        reasons = sorted({(case.get('code', case['status']), failure.get('reason', case.get('reason', '')))
                          for case in row['cases'] for failure in case.get('blockers') or [{}]})
        groups[PACKET_FAMILIES.get(op.split('.')[1], 'unclassified')].append({
            'operator': op, 'observed_models': observed.get('observed_models', 0),
            'occurrences': observed.get('occurrences', 0),
            'reasons': [{'code': code, 'reason': reason} for code, reason in reasons],
        })

    def order(row):
        return -row['observed_models'], -row['occurrences'], row['operator']

    ordered = [
        {'family': family, 'operators': sorted(operators, key=order)}
        for family, operators in groups.items()
    ]
    ordered.sort(key=lambda entry: (*order(entry['operators'][0])[:2], entry['family']))
    return {'schema': 'furyno5.core-aten-triage.v1', 'torch_version': probe['torch_version'],
            'probe_baseline_sha256': probe['baseline_sha256'], 'corpus_models': corpus['summary']['observed_models'],
            'blocked_overloads': sum(len(group['operators']) for group in ordered), 'groups': ordered}


def markdown(result):
    lines = ['# Core ATen blocked overloads', '',
             f"{result['blocked_overloads']} overloads, Torch {result['torch_version']}. "
             f"Frequency comes from {result['corpus_models']} retained model graphs.", '',
             'Coverage is for the sampled inputs. A zero frequency means the overload was absent from this corpus.',
             'Groups are ordered by their most frequently observed member, using model count then node count.', '',
             '| Shared family | Overloads | Highest observed overload | Models | Nodes |',
             '|---|---:|---|---:|---:|']
    for group in result['groups']:
        first = group['operators'][0]
        lines.append(f"| {group['family']} | {len(group['operators'])} | `{first['operator']}` "
                     f"| {first['observed_models']} | {first['occurrences']} |")
    for group in result['groups']:
        lines += ['', f"## {group['family']}", '',
                  '| Overload | Models | Nodes | Failure codes |', '|---|---:|---:|---|']
        for row in group['operators']:
            codes = ', '.join(sorted({reason['code'] for reason in row['reasons']}))
            lines.append(f"| `{row['operator']}` | {row['observed_models']} | {row['occurrences']} | {codes} |")
    return '\n'.join(lines) + '\n'
