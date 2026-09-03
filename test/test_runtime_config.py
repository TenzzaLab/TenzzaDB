import pytest

import config


def test_transport_mode_has_only_arena_transport_choices():
    original = config.transport_mode
    try:
        config.set_transport_mode('plain')
        assert config.transport_mode == 'plain'
        assert config.use_kvikio is False
        config.set_transport_mode('auto')
        assert config.transport_mode == 'auto'
        assert config.use_kvikio is True
        config.set_transport_mode('kvikio')
        assert config.transport_mode == 'kvikio'
        assert config.use_kvikio is True
        with pytest.raises(ValueError, match='Unsupported transport_mode'):
            config.set_transport_mode('gds_nvcomp')
    finally:
        config.set_transport_mode(original)


def test_runtime_config_has_no_sidecar_compression_policy():
    snapshot = config.runtime_config().to_dict()
    assert 'use_nvcomp' not in snapshot
    assert 'nvcomp_min_bytes' not in snapshot
    assert 'load_mode' not in snapshot
    assert 'io_mode' not in snapshot
    assert 'use_gds' not in snapshot
    assert snapshot['transport_mode'] in {'auto', 'plain', 'kvikio'}
    assert snapshot['columnar_num_workers'] >= 1
    assert 'compact_query_variant_metadata' in snapshot
    assert 'compact_query_array_metadata' in snapshot
    assert 'enum_sidecar_inline_max_values' in snapshot
    assert 'packed_storage' in snapshot
    assert 'packed_execution' in snapshot


def test_packed_policies_are_typed_and_captured(monkeypatch):
    monkeypatch.setenv('TCR_PACKED_INT64_FRAME_ELEMENTS', 'auto')
    monkeypatch.setenv('TCR_PACKED_UNSIGNED_BITPACK', '1')
    monkeypatch.setenv('TCR_PACKED_UNSIGNED_DIRECT', '1')
    monkeypatch.setenv('TCR_AGGREGATE_OPERATOR', 'direct')
    monkeypatch.setenv('TCR_QUERY_CHUNK_ROWS', '37')

    storage = config.packed_storage_config()
    execution = config.packed_execution_config()
    snapshot = config.runtime_config().to_dict()

    assert storage.int64_frame_elements == 'auto'
    assert storage.unsigned_bitpack is True
    assert execution.packed_unsigned_direct is True
    assert execution.aggregate_operator == 'direct'
    assert execution.query_chunk_rows == 37
    assert snapshot['packed_storage']['int64_frame_elements'] == 'auto'
    assert snapshot['packed_execution']['query_chunk_rows'] == 37


@pytest.mark.parametrize('value', ['zero', '0', '-1'])
def test_packed_frame_elements_reject_invalid_values(monkeypatch, value):
    monkeypatch.setenv('TCR_PACKED_INT64_FRAME_ELEMENTS', value)
    with pytest.raises(ValueError, match='positive integer or auto'):
        config.packed_storage_config()
