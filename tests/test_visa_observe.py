from pathlib import Path
from unittest.mock import patch

import pytest

from tplmachine.io import InputError, file_digest, read_json, write_json
from tplmachine.visa_observe import _rea_inventory, observe_tcl, summarize_tcl_plot


def test_official_tcc_observation_keeps_zero_and_compiled_edf_separate(tmp_path):
    source = tmp_path/'input.tc'
    source.write_text('trusted caller TCL')
    plot = {'title': 'Schedule', 'instructions': [
        {'lifetime': {'begin': 0, 'end': 0}, 'history': {'lir': 'O0'}, 'contexts': ['Noop'],
         'description': 'name: Noop ""'},
    ]}
    tool = {'available': True, 'evaluate_tcl': True, 'tcl_plot': True, 'executable': '/mock/furiosa-tcc'}

    def tcc(argv, *, log, **_):
        if '--evaluate-tcl' in argv:
            assert '--no-compiler-cache' not in argv
            log.write(b'0\n')
            write_json(Path(argv[argv.index('--tcl-plot') + 1]), plot)
        else:
            assert '--no-compiler-cache' in argv
            log.write(b'[1/13] Compiling from tcl to dfg\nDone in 0.01s\n')
            Path(argv[argv.index('--output') + 1]).write_bytes(b'test-edf')
        return 0

    with patch('tplmachine.visa_observe.capabilities', return_value=tool), patch(
            'tplmachine.visa_observe.run_compiler', side_effect=tcc):
        output = tmp_path/'observation'
        result = observe_tcl(source, output)
    assert result == read_json(output/'observation.json')
    assert result['source']['sha256'] == file_digest(source)
    assert result['estimate']['status'] == 'unmodeled' and result['estimate']['cycles'] is None
    assert result['estimate']['static_schedule']['instruction_counts_by_name'] == {'Noop': 1}
    assert result['compilation']['status'] == 'compiled_not_executed'
    assert result['compilation']['edf']['sha256'] == file_digest(output/'compiled.edf')
    assert result['compilation']['public_progress'][0] == {
        'step': 1, 'declared_steps': 13, 'label': 'Compiling from tcl to dfg', 'reported_duration': '0.01s'}
    assert result['npu_execution'] == 'not_requested' and result['internal_transformations'] == 'unknown'
    with pytest.raises(InputError, match='plot'):
        summarize_tcl_plot({'title': 'Schedule', 'instructions': []})


def test_rea_hash_and_integrity_are_required_for_member_claims():
    manifest = {'root_sha256': 'a'*64, 'root_format': 'zip', 'node_count': 2, 'graph_sha256': 'c'*64}
    inventory = {'manifest': manifest, 'integrity_contradictions': [],
                 'nodes': [{'artifact_id': 'step-id', 'sha256': 'b'*64, 'kind': 'resource', 'size': 4}],
                 'occurrences': [{'artifact_id': 'step-id', 'logical_path': 'edfs/forward.edf',
                                  'hash_status': 'verified', 'parent_occurrence_id': 'root-id'}]}
    document = {'evidence_id': 'ev_example', 'operation': 'inspect_artifact',
                'subject': {'digest': {'sha256': 'a'*64}}, 'normalized_result': {'substeps': [
                    {'operation': 'inventory_artifact', 'evidence': {'normalized_result': inventory}},
                ]}}
    assert _rea_inventory(document, 'a'*64)['members'] == [
        {'path': 'edfs/forward.edf', 'sha256': 'b'*64, 'kind': 'resource', 'bytes': 4}]
    with pytest.raises(InputError, match='verify'):
        _rea_inventory(document, 'd'*64)
    inventory['integrity_contradictions'] = ['changed source']
    with pytest.raises(InputError, match='verify'):
        _rea_inventory(document, 'a'*64)


def test_plot_reports_dma_overlap_and_reused_static_locations():
    def instruction(resource, begin, end):
        return {'lifetime': {'begin': begin, 'end': end}, 'contexts': [resource], 'history': {}}

    def allocation(name, begin, end):
        return {'name': name, 'address': 128, 'size': 16, 'buffer_type': 'Sram', 'physical_pages': [1],
                'lifetime': {'block_begin': begin, 'block_end': end}}

    result = summarize_tcl_plot({'title': 'Schedule',
        'instructions': [instruction('DmaEngine', 0, 5), instruction('DmaEngine', 3, 8),
                         instruction('MainContext', 2, 9)],
        'tensors': [allocation('first', 0, 5), allocation('next', 5, 7)]})
    assert result['dma_main_context_overlap_cycles'] == 6
    assert result['tensor_allocations']['same_location_nonoverlap'][0]['next'] == 'next'
