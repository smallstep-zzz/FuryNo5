"""Lazy compiler registration and source dependencies; no Torch/SDK imports.

A family implements compile_*(specs, attrs, *, artifact_root) -> EDF contract.
Admission/graph semantics stay in the owning rule, process/cache policy stays in
execution_plan/tcl_compiler. Do not register a model name here.
"""
SEMANTIC_COMPILERS={
    'pointwise':('pointwise_rules','compile_pointwise'),
    'reduction':('reduction_rules','compile_reduction'),
    'extrema_reduction':('extrema_reduction','compile_extrema'),
    'condensed_distance':('pairwise_distance','compile_condensed_distance'),
    'column_fold':('fold_rules','compile_fold'),
    'compact_indices':('compact_indices','compile_compact_indices'),
    'real_fft':('fft_rules','compile_real_fft'),
    'softmax':('softmax_rules','compile_softmax'),
    'batched_matmul':('batched_matmul','compile_batched_matmul'),
    'attention_mask':('attention_mask','compile_attention_mask'),
    'mask_predicate':('mask_predicate','compile_mask_predicate'),
    'prepared_constant':('prepared_constants','compile_prepared_constant'),
    'functional_update':('functional_updates','compile_functional_update'),
    'indexed_update':('indexed_updates','compile_indexed_update'),
    'concat':('concat_rules','compile_concat'),
    'spatial_sampling':('spatial_sampling','compile_spatial_sampling'),
    'constant_padding':('constant_padding','compile_padding'),
    'structured_matrix':('structured_matrix','compile_structured'),
    'fp32_contraction':('fp32_contraction','compile_fp32_contraction'),
    'bounded_trig':('bounded_trig','compile_bounded_trig'),
    'fp32_trig':('fp32_trig','compile_fp32_trig'),
    'exp_family':('exp_family','compile_exp_family'),
    'max_pool2d':('pooling_rules','compile_max_pool2d'),
    'indexed_pool':('indexed_pool','compile_indexed_pool'),
    'average_pool':('pooling_rules','compile_average_pool'),
    'row_gather':('row_gather','compile_row_gather'),
    'int32_prefix_scan':('prefix_scan','compile_int32_prefix_scan'),
    'confidence_features':('confidence_features','compile_confidence_features'),
}
VALUE_KINDS=frozenset(SEMANTIC_COMPILERS)|{'partial_rope','iota','conv1d','conv2d'}

def compiler_sources(kind):
    """Only source files that can change this family's compiled artifact."""
    files={'edf_export.py','tcl_compiler.py','compile_job.py','compiler_identity.py'}
    entrypoint=SEMANTIC_COMPILERS.get(kind)
    if entrypoint:
        files.update((entrypoint[0]+'.py','tcl_layout.py'))
    elif kind=='layout':files.add('tcl_layout.py')
    elif kind=='region':files.add('tcl_region.py')
    elif kind=='ordered_norm':
        files.update(('research/ordered_layer_norm_plan.py','accurate_layer_norm.py',
                      'fp32_compensation.py','tcl_layout.py','prepared_constants.py'))
    elif kind in VALUE_KINDS:
        files.update(('value_kernels.py','tcl_primitives.py'))
        if kind=='conv1d':files.add('tcl_conv1d.py')
        if kind=='conv2d':files.add('tcl_conv2d.py')
    else:
        files.update(('graph_capture.py','tcl_edf.py','aten.py','aten_kernels.py','research/tcl_linear.py'))
        if kind=='embedding':files.add('tcl_embedding.py')
        if kind in ('add','relu') or kind.endswith('_relu'):files.update(('pointwise_rules.py','tcl_pointwise.py'))
    if kind in ('layout','functional_update'):files.add('static_slices.py')
    if kind=='exp_family':files.add('fp32_compensation.py')
    if kind in ('pointwise','indexed_pool'):files.add('floating_bits.py')
    if kind in ('column_fold','indexed_pool'):files.add('window_table.py')
    if kind=='prepared_constant':files.add('attention_mask.py')
    if kind=='mask_predicate':files.add('structured_matrix.py')
    return files
