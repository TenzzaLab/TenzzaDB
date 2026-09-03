import json

import numpy as np
import pytest
import torch

from src.catalog import MetadataManager
from src.compile import compile_json_query
from src.init import streaming
from src.runtime import execute_json_plan
from src.storage import DataType
from src.storage.columns.array_column import ArrayColumn
from src.storage.columns.column import Column
from src.storage.columns.json_column import JsonColumn
from src.storage.io.columnar_storage import ColumnarStorage


def _integer_meta(values):
    values = np.asarray(values, dtype=np.int64)
    return {
        'type_mask': 4,
        'int_rows': np.arange(values.size, dtype=np.int64),
        'int_values': values,
    }


def _string_meta(values):
    encoded = [value.encode('utf-8') for value in values]
    lengths = np.asarray([len(value) for value in encoded], dtype=np.int32)
    starts = np.zeros(len(values), dtype=np.int64)
    if len(values) > 1:
        starts[1:] = np.cumsum(lengths[:-1], dtype=np.int64)
    payload = b''.join(encoded)
    return {
        'type_mask': 16,
        'string_rows': np.arange(len(values), dtype=np.int64),
        'string_starts': starts,
        'string_lengths': lengths,
        'string_bytes': np.frombuffer(payload, dtype=np.uint8),
    }


def test_scalar_plus_json_uses_one_streaming_manifest(tmp_path, monkeypatch):
    input_path = tmp_path / 'events.jsonl'
    input_path.write_text(
        '\n'.join([
            json.dumps({'id': 10, 'source': 'a', 'payload': {'kind': 'commit', 'score': 3}}),
            json.dumps({'id': 11, 'source': 'b', 'payload': {'kind': 'other', 'score': 4}}),
            json.dumps({'id': 12, 'source': 'a', 'payload': {'kind': 'commit', 'score': 5}}),
        ]) + '\n',
        encoding='utf-8',
    )

    def parsed(*args, **kwargs):
        del args, kwargs
        keys = {'id', 'source', 'ratio', 'payload', 'payload.kind', 'payload.score'}
        return (
            3,
            keys,
            {'payload': [(0, ('OBJECT', {})), (1, ('OBJECT', {})), (2, ('OBJECT', {}))]},
            {
                'id': 4, 'source': 4, 'ratio': 4, 'payload': 1,
                'payload.kind': 4, 'payload.score': 4,
            },
            {
                'id': _integer_meta([10, 11, 12]),
                'source': _string_meta(['a', 'b', 'a']),
                'ratio': _integer_meta([1, 2, 3]),
                'payload.kind': _string_meta(['commit', 'other', 'commit']),
                'payload.score': _integer_meta([3, 4, 5]),
            },
        )

    monkeypatch.setattr(streaming, 'parse_jsonl_native', parsed)
    storage = ColumnarStorage(str(tmp_path / 'storage'))
    rows = streaming.stream_table_to_storage(
        str(input_path), storage, 'EVENTS',
        ['ID', 'SOURCE', 'RATIO', 'PAYLOAD'],
        ['INTEGER', 'STRING', 'FLOAT', 'JSON'],
        device='cpu', materialized_paths={'PAYLOAD.KIND'},
    )
    assert rows == 3

    manifest = json.loads(
        (tmp_path / 'storage' / 'EVENTS' / '_manifest.json').read_text()
    )
    assert manifest['column_names'] == ['ID', 'SOURCE', 'RATIO', 'PAYLOAD']
    assert manifest['format_version'] == 'columnar_manifest_arena_v1'
    assert manifest['manifest_schema_version'] == 3
    assert set(manifest['column_files']) == {'ID', 'SOURCE', 'RATIO'}
    assert set(manifest['json_columns']['PAYLOAD']['path_entries']) == {'kind'}
    table_dir = tmp_path / 'storage' / 'EVENTS'
    assert sorted(path.name for path in table_dir.iterdir()) == [
        '_manifest.json', '_tensors.arena'
    ]
    assert manifest['column_files']['SOURCE']['format'] == 'char_column'
    assert (
        manifest['json_columns']['PAYLOAD']['path_entries']['kind']['format']
        == 'char_column'
    )

    plan = compile_json_query("""
        SELECT id AS id, COUNT(*) AS count
        FROM events
        WHERE payload.kind = 'commit'
        GROUP BY id
        ORDER BY id
    """)
    requirements = plan.requirement_maps()
    assert requirements['selected_columns'] == ['ID', 'PAYLOAD']
    assert requirements['json_paths'] == {'PAYLOAD': ['kind']}

    table = storage.load_table('EVENTS', device='cpu', **requirements)
    result, _, selected = execute_json_plan(table, plan, compact=False)
    assert selected == 2
    assert result.get_column_by_id('id').data.tolist() == [10, 12]
    assert result.get_column_by_id('count').data.tolist() == [1, 1]
    full_table = storage.load_table('EVENTS', device='cpu')
    ratio = full_table.get_column_by_id('RATIO')
    assert ratio.dtype == DataType.float
    assert ratio.data.dtype == torch.float64
    assert ratio.data.tolist() == [1.0, 2.0, 3.0]


def test_object_array_round_trips_inside_single_arena(tmp_path):
    element_objects = JsonColumn(
        {
            'height': Column(
                torch.tensor([10, 20, 30], dtype=torch.int64),
                dtype=DataType.int,
                device='cpu',
            ),
            'width': Column(
                torch.tensor([11, 21, 31], dtype=torch.int64),
                dtype=DataType.int,
                device='cpu',
            ),
        },
        device='cpu',
    )
    images = ArrayColumn(
        torch.tensor([0, 2, 2, 3], dtype=torch.int64),
        element_objects,
        device='cpu',
    )
    storage = ColumnarStorage(str(tmp_path / 'storage'))
    storage.save_streamed_json_table(
        'EVENTS', 'PAYLOAD', 3, [('images', images)], device='cpu'
    )

    table_dir = tmp_path / 'storage' / 'EVENTS'
    assert sorted(path.name for path in table_dir.iterdir()) == [
        '_manifest.json', '_tensors.arena'
    ]
    manifest = json.loads((table_dir / '_manifest.json').read_text())
    image_entry = manifest['json_columns']['PAYLOAD']['path_entries']['images']
    assert image_entry['format'] == 'array_column'
    assert image_entry['elements']['format'] == 'json_column'
    assert set(image_entry['elements']['path_entries']) == {'height', 'width'}

    restored = storage.load_table('EVENTS', device='cpu')
    restored_images = restored.get_column_by_id('PAYLOAD').get_subcolumn_by_path('images')
    assert restored_images.row_offsets.tolist() == [0, 2, 2, 3]
    assert (
        restored_images.elements.get_subcolumn_by_path('height').data.tolist()
        == [10, 20, 30]
    )

    # Metadata-only array plans must not validate or read nested payload ranges.
    height_entry = image_entry['elements']['path_entries']['height']['data']
    height_entry['resource'] = 'missing-payload.bin'
    (table_dir / '_manifest.json').write_text(json.dumps(manifest))
    metadata_only = storage.load_table(
        'EVENTS',
        device='cpu',
        selected_columns=['PAYLOAD'],
        json_paths={'PAYLOAD': ['images']},
        array_metadata_paths={'PAYLOAD': ['images']},
    )
    projected_images = (
        metadata_only.get_column_by_id('PAYLOAD').get_subcolumn_by_path('images')
    )
    assert projected_images.get_array_lengths().tolist() == [2, 0, 1]
    with pytest.raises(FileNotFoundError):
        storage.load_table('EVENTS', device='cpu')


def test_native_parser_routes_mixed_schema_fields(tmp_path, monkeypatch):
    input_path = tmp_path / 'native-events.jsonl'
    input_path.write_text(
        '\n'.join([
            json.dumps({'id': 1, 'payload': {'kind': 'a', 'value': 7}}),
            json.dumps({'id': 2, 'payload': {'kind': 'b', 'value': 8}}),
        ]) + '\n',
        encoding='utf-8',
    )
    storage = ColumnarStorage(str(tmp_path / 'native-storage'))
    try:
        streaming.stream_table_to_storage(
            str(input_path), storage, 'EVENTS',
            ['ID', 'PAYLOAD'], ['INTEGER', 'JSON'], device='cpu')
    except RuntimeError as exc:
        if 'json_init_ext unavailable' in str(exc):
            pytest.skip(str(exc))
        raise

    manifest = json.loads(
        (tmp_path / 'native-storage' / 'EVENTS' / '_manifest.json').read_text()
    )
    assert set(manifest['column_files']) == {'ID'}
    assert set(manifest['json_columns']['PAYLOAD']['path_entries']) == {
        'kind', 'value'
    }
    kind_meta = manifest['json_columns']['PAYLOAD']['path_entries']['kind']['column_meta']
    assert 'string_accessor' not in kind_meta
    assert set(kind_meta['varchar_meta_inline']['raw_resources']) == {
        'char_arr', 'str_length', 'str_start'
    }
    table = storage.load_table('EVENTS', device='cpu')
    assert table.get_column_by_id('ID').data.tolist() == [1, 2]
    payload = table.get_column_by_id('PAYLOAD')
    assert payload.get_subcolumn_by_path('value').data.tolist() == [7, 8]
    assert payload.get_subcolumn_by_path('kind').get_result_cpu_strings().tolist() == ['a', 'b']


def test_catalog_load_routes_full_schema_to_unified_init(tmp_path, monkeypatch):
    storage_root = tmp_path / 'storage'
    input_path = tmp_path / 'events.jsonl'
    input_path.write_text('{}\n', encoding='utf-8')
    manager = MetadataManager.__new__(MetadataManager)
    manager.get_database_storage_path = lambda database: str(storage_root)
    manager.get_table_info = lambda database, table: {
        'column_names': ['ID', 'PAYLOAD'],
        'column_types': ['INTEGER', 'JSON'],
    }
    captured = {}

    def fake_stream(**kwargs):
        captured.update(kwargs)
        return 1

    monkeypatch.setattr('src.init.streaming.stream_table_to_storage', fake_stream)
    monkeypatch.setattr('src.catalog.get_storage', lambda path: object())
    monkeypatch.setattr('src.catalog.COLUMNAR_AVAILABLE', True)
    assert manager.load_table('db', 'events', str(input_path)) is True
    assert captured['input_path'] == str(input_path)
    assert captured['table_name'] == 'EVENTS'
    assert captured['column_names'] == ['ID', 'PAYLOAD']
    assert captured['column_types'] == ['INTEGER', 'JSON']


def test_streaming_init_rejects_scalar_schema_mismatch(tmp_path, monkeypatch):
    input_path = tmp_path / 'invalid.jsonl'
    input_path.write_text(
        json.dumps({'id': 'not-an-integer', 'payload': {'kind': 'a'}}) + '\n',
        encoding='utf-8')

    def parsed(*args, **kwargs):
        del args, kwargs
        return (
            1,
            {'id', 'payload', 'payload.kind'},
            {'payload': [(0, ('OBJECT', {}))]},
            {'id': 4, 'payload': 1, 'payload.kind': 4},
            {
                'id': _string_meta(['not-an-integer']),
                'payload.kind': _string_meta(['a']),
            },
        )

    monkeypatch.setattr(streaming, 'parse_jsonl_native', parsed)
    storage = ColumnarStorage(str(tmp_path / 'invalid-storage'))
    with pytest.raises(TypeError, match='ID.*INTEGER'):
        streaming.stream_table_to_storage(
            str(input_path), storage, 'EVENTS',
            ['ID', 'PAYLOAD'], ['INTEGER', 'JSON'], device='cpu')
    assert not (tmp_path / 'invalid-storage' / 'EVENTS' / '_manifest.json').exists()
    assert not (tmp_path / 'invalid-storage' / 'EVENTS').exists()


@pytest.mark.parametrize('declared_type', ['DECIMAL', 'DECIMAL-18-2'])
def test_streaming_init_rejects_decimal_before_parsing(
        tmp_path, monkeypatch, declared_type):
    input_path = tmp_path / 'decimal.jsonl'
    input_path.write_text('{}\n', encoding='utf-8')
    parser_called = False

    def parsed(*args, **kwargs):
        del args, kwargs
        nonlocal parser_called
        parser_called = True
        raise AssertionError('DECIMAL must be rejected before parsing')

    monkeypatch.setattr(streaming, 'parse_jsonl_native', parsed)
    storage = ColumnarStorage(str(tmp_path / 'decimal-storage'))
    with pytest.raises(ValueError, match='unsupported scalar type.*AMOUNT'):
        streaming.stream_table_to_storage(
            str(input_path), storage, 'EVENTS',
            ['AMOUNT', 'PAYLOAD'], [declared_type, 'JSON'], device='cpu')
    assert parser_called is False
    assert not (tmp_path / 'decimal-storage' / 'EVENTS').exists()


def test_case_distinct_json_keys_and_resources_survive_round_trip(tmp_path, monkeypatch):
    input_path = tmp_path / 'case.jsonl'
    input_path.write_text('{}\n', encoding='utf-8')

    def parsed(*args, **kwargs):
        del args, kwargs
        return (
            1,
            {'Name', 'name', 'a.b', 'a__b'},
            {},
            {
                'Name': 4, 'name': 4, 'a.b': 4, 'a__b': 4,
            },
            {
                'Name': _integer_meta([1]),
                'name': _integer_meta([2]),
                'a.b': _integer_meta([3]),
                'a__b': _integer_meta([4]),
            },
        )

    monkeypatch.setattr(streaming, 'parse_jsonl_native', parsed)
    storage = ColumnarStorage(str(tmp_path / 'case-storage'))
    streaming.stream_table_to_storage(
        str(input_path), storage, 'EVENTS',
        ['PAYLOAD'], ['JSON'], device='cpu')

    manifest = json.loads(
        (tmp_path / 'case-storage' / 'EVENTS' / '_manifest.json').read_text())
    entries = manifest['json_columns']['PAYLOAD']['path_entries']
    assert set(entries) == {'Name', 'name', 'a.b', 'a__b'}
    assert len({entry['resource'] for entry in entries.values()}) == 4

    table = storage.load_table(
        'EVENTS', device='cpu', json_paths={'PAYLOAD': ['Name', 'name']})
    payload = table.get_column_by_id('PAYLOAD')
    assert payload.get_subcolumn_by_path('Name').data.tolist() == [1]
    assert payload.get_subcolumn_by_path('name').data.tolist() == [2]


def test_failed_init_does_not_publish_partial_generation(tmp_path, monkeypatch):
    storage = ColumnarStorage(str(tmp_path / 'atomic-storage'))
    calls = 0

    def failing_save(column, file_path):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError('injected write failure')
        return {
            'format': 'raw_column',
            'resource': file_path.rsplit('/', 1)[-1],
        }

    monkeypatch.setattr(storage, '_save_column', failing_save)
    with pytest.raises(RuntimeError, match='injected write failure'):
        storage.save_streamed_table(
            'EVENTS', ['A', 'B', 'PAYLOAD'],
            {'A': 'INTEGER', 'B': 'INTEGER', 'PAYLOAD': 'JSON'}, 1,
            iter((('A', object()), ('B', object()))),
            {'PAYLOAD': iter(())}, device='cpu')
    assert not (tmp_path / 'atomic-storage' / 'EVENTS').exists()
    assert not list((tmp_path / 'atomic-storage').glob('.EVENTS.staging-*'))


def test_multiple_json_columns_share_the_unified_streaming_init(tmp_path, monkeypatch):
    input_path = tmp_path / 'multi.jsonl'
    input_path.write_text('{}\n', encoding='utf-8')

    def parsed(*args, **kwargs):
        del args, kwargs
        return (
            1,
            {'id', 'left', 'left.x', 'right', 'right.y'},
            {'left': [(0, ('OBJECT', {}))], 'right': [(0, ('OBJECT', {}))]},
            {'id': 4, 'left': 1, 'left.x': 4, 'right': 1, 'right.y': 4},
            {
                'id': _integer_meta([7]),
                'left.x': _integer_meta([11]),
                'right.y': _integer_meta([22]),
            },
        )

    monkeypatch.setattr(streaming, 'parse_jsonl_native', parsed)
    storage = ColumnarStorage(str(tmp_path / 'multi-storage'))
    streaming.stream_table_to_storage(
        str(input_path), storage, 'EVENTS',
        ['ID', 'LEFT', 'RIGHT'], ['INTEGER', 'JSON', 'JSON'],
        device='cpu')
    table = storage.load_table('EVENTS', device='cpu')
    assert table.get_column_by_id('ID').data.tolist() == [7]
    assert table.get_column_by_id('LEFT').get_subcolumn_by_path('x').data.tolist() == [11]
    assert table.get_column_by_id('RIGHT').get_subcolumn_by_path('y').data.tolist() == [22]


def test_manifest_rejects_truncated_tensor_arena(tmp_path, monkeypatch):
    input_path = tmp_path / 'truncated.jsonl'
    input_path.write_text('{}\n', encoding='utf-8')

    def parsed(*args, **kwargs):
        del args, kwargs
        return (
            2, {'payload', 'payload.x'},
            {'payload': [(0, ('OBJECT', {})), (1, ('OBJECT', {}))]},
            {'payload': 1, 'payload.x': 4},
            {'payload.x': _integer_meta([1, 2])},
        )

    monkeypatch.setattr(streaming, 'parse_jsonl_native', parsed)
    storage = ColumnarStorage(str(tmp_path / 'truncated-storage'))
    streaming.stream_table_to_storage(
        str(input_path), storage, 'EVENTS',
        ['PAYLOAD'], ['JSON'], device='cpu')

    arena = tmp_path / 'truncated-storage' / 'EVENTS' / '_tensors.arena'
    original_size = arena.stat().st_size
    assert original_size > 0
    with arena.open('r+b') as handle:
        handle.truncate(original_size - 1)
    with pytest.raises(ValueError, match='arena size does not match|range exceeds'):
        storage.load_table('EVENTS', device='cpu')


def test_manifest_rejects_legacy_pickle_entries(tmp_path):
    table_dir = tmp_path / 'legacy-storage' / 'EVENTS'
    table_dir.mkdir(parents=True)
    (table_dir / '_tensors.arena').write_bytes(b'')
    manifest = {
        'format_version': 'columnar_manifest_arena_v1',
        'manifest_schema_version': 3,
        'generation_id': 'EVENTS',
        'table_name': 'EVENTS',
        'length': 1,
        'column_names': ['VALUE'],
        'column_types': {'VALUE': 'INTEGER'},
        'json_columns': {},
        'column_files': {
            'VALUE': {'format': 'pkl', 'resource': 'VALUE.pkl'},
        },
        'tensor_arena': {
            'format': 'raw_tensor_arena_v2',
            'resource': '_tensors.arena',
            'alignment': 4096,
            'resource_count': 0,
            'nbytes': 0,
        },
    }
    (table_dir / '_manifest.json').write_text(json.dumps(manifest))

    storage = ColumnarStorage(str(tmp_path / 'legacy-storage'))
    with pytest.raises(ValueError, match='unsupported Arena manifest entry format'):
        storage.load_table('EVENTS', device='cpu')
