import json

import pytest
import torch

from src.storage.columns.column import Column
from src.storage.datatype import DataType
from src.storage.io.columnar_storage import ColumnarStorage


def _raw_entry(offset: int, *, resource: str = '_tensors.arena') -> dict:
    return {
        'format': 'raw_column',
        'resource': 'value',
        'data': {
            'format': 'raw_tensor_arena',
            'resource': resource,
            'offset': offset,
            'nbytes': 4,
            'numel': 1,
            'shape': [1],
            'dtype': 'int32',
            'storage_dtype': 'int32',
            'logical_dtype': 'int32',
            'role': 'column_data',
        },
        'isnull': None,
        'dtype': 4,
        'raw_min_max': [0, 0],
    }


def _write_manifest(tmp_path, column_files: dict, *, resource_count: int,
                    nbytes: int, alignment: int = 4):
    table_dir = tmp_path / 'storage' / 'EVENTS'
    table_dir.mkdir(parents=True)
    (table_dir / '_tensors.arena').write_bytes(b'\0' * nbytes)
    manifest = {
        'format_version': 'columnar_manifest_arena_v1',
        'manifest_schema_version': 3,
        'generation_id': 'EVENTS',
        'table_name': 'EVENTS',
        'length': 1,
        'column_names': list(column_files),
        'column_types': {name: 'INTEGER' for name in column_files},
        'json_columns': {},
        'column_files': column_files,
        'tensor_arena': {
            'format': 'raw_tensor_arena_v2',
            'resource': '_tensors.arena',
            'alignment': alignment,
            'resource_count': resource_count,
            'nbytes': nbytes,
        },
    }
    (table_dir / '_manifest.json').write_text(json.dumps(manifest))
    return ColumnarStorage(str(tmp_path / 'storage'))


def test_manifest_rejects_arena_resource_count_mismatch(tmp_path):
    storage = _write_manifest(
        tmp_path, {'VALUE': _raw_entry(0)}, resource_count=2, nbytes=4)
    with pytest.raises(ValueError, match='resource_count mismatch'):
        storage.load_table('EVENTS', device='cpu')


def test_manifest_rejects_unaligned_arena_range(tmp_path):
    storage = _write_manifest(
        tmp_path, {'VALUE': _raw_entry(2)}, resource_count=1, nbytes=6)
    with pytest.raises(ValueError, match='unaligned Arena range'):
        storage.load_table('EVENTS', device='cpu')


def test_manifest_rejects_overlapping_arena_ranges(tmp_path):
    storage = _write_manifest(
        tmp_path,
        {'LEFT': _raw_entry(0), 'RIGHT': _raw_entry(0)},
        resource_count=2,
        nbytes=4,
    )
    with pytest.raises(ValueError, match='overlapping Arena ranges'):
        storage.load_table('EVENTS', device='cpu')


def test_column_persistence_requires_table_arena(tmp_path):
    storage = ColumnarStorage(str(tmp_path / 'storage'))
    column = Column(
        torch.tensor([1, 2, 3], dtype=torch.int64),
        dtype=DataType.int,
        device='cpu',
    )

    with pytest.raises(RuntimeError, match='active table Arena'):
        storage._save_column(column, str(tmp_path / 'value'))
