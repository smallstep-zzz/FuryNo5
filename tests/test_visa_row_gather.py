import pytest

from tplmachine.io import InputError
from tplmachine.visa_row_gather import RowGather, generate


def test_generates_a_bounded_row_gather_for_embedding(tmp_path):
    spec = RowGather(256_000, 384, 40, 'bf16')
    info = generate(spec, tmp_path/'row-gather')
    assert info['row_bytes'] == 768
    assert info['active_slices'] == 8
    source = (tmp_path/'row-gather/src/lib.rs').read_text()
    host = (tmp_path/'row-gather/src/gather.rs').read_text()
    assert 'V = 256000, E = 384, D = 40' in source
    assert '.by_byte_offsets::<m![D]>(offsets)' in source
    assert 'index >= 0 && index < V::SIZE as i64' in host


def test_full_context_fp32_uses_all_slices(tmp_path):
    spec = RowGather(256_000, 384, 8192, 'fp32')
    info = generate(spec, tmp_path/'long-gather')
    assert (info['active_slices'], info['row_bytes']) == (256, 1536)
    assert 'type Slice = m![D % 256];' in (tmp_path/'long-gather/src/lib.rs').read_text()


@pytest.mark.parametrize('geometry', [
    (256_000, 385, 40, 'bf16'),
    (3_000_000, 384, 40, 'fp32'),
    (256_000, 384, 39, 'bf16'),
])
def test_refuses_bad_layout_or_shift(geometry):
    with pytest.raises(InputError):
        RowGather(*geometry)
