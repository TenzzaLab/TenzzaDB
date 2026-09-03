import threading

import torch

import config
from src.storage import Column, DataType
from src.storage.columns.variant_column import VariantColumn
from src.storage.io.columnar_storage import ColumnarStorage
from src.storage.io.raw_tensor import raw_tensor_arena


def _variant_meta(nbytes=64 << 20):
    return {
        'row_count': 4,
        'sub_columns': {},
        'has_which': True,
        'has_isnull': True,
        'mapping_encoding': {'offsets': 'identity', 'isnull': 'raw'},
        'mapping_raw': {
            'which': {
                'format': 'raw_tensor_arena',
                'resource': '../../_tensors.arena',
                'role': 'which',
                'nbytes': nbytes,
            },
            'isnull': {
                'format': 'raw_tensor_arena',
                'resource': '../../_tensors.arena',
                'role': 'isnull',
                'nbytes': nbytes,
            },
        },
    }


def test_large_variant_mapping_resources_load_concurrently(tmp_path, monkeypatch):
    storage = ColumnarStorage(str(tmp_path))
    barrier = threading.Barrier(2, timeout=2)
    worker_names = []

    def fake_load_raw_tensor(_base_dir, meta, device='cpu', target_dtype=None):
        worker_names.append(threading.current_thread().name)
        barrier.wait()
        if meta['role'] == 'isnull':
            return torch.tensor([False, False, True, False])
        return torch.tensor([0, 1, -1, 0], dtype=target_dtype or torch.int64)

    monkeypatch.setattr(config, 'columnar_num_workers', 2)
    monkeypatch.setattr(
        'src.storage.io.raw_tensor.load_raw_tensor', fake_load_raw_tensor)

    column = storage._load_variant_column(
        str(tmp_path),
        'cuda:0',
        inline_meta=_variant_meta(),
        type_only=True,
    )

    assert len(set(worker_names)) == 2
    assert column.data.tolist() == [0, 1, -1, 0]
    assert column.isnull.tolist() == [False, False, True, False]


def test_small_variant_mapping_resources_keep_serial_load(tmp_path, monkeypatch):
    storage = ColumnarStorage(str(tmp_path))
    caller_threads = []

    def fake_load_raw_tensor(_base_dir, meta, device='cpu', target_dtype=None):
        caller_threads.append(threading.current_thread())
        if meta['role'] == 'isnull':
            return torch.tensor([False, False, True, False])
        return torch.tensor([0, 1, -1, 0], dtype=target_dtype or torch.int64)

    monkeypatch.setattr(config, 'columnar_num_workers', 2)
    monkeypatch.setattr(
        'src.storage.io.raw_tensor.load_raw_tensor', fake_load_raw_tensor)

    column = storage._load_variant_column(
        str(tmp_path),
        'cuda:0',
        inline_meta=_variant_meta(nbytes=1024),
        type_only=True,
    )

    assert caller_threads == [threading.current_thread()] * 2
    assert column.data.tolist() == [0, 1, -1, 0]
    assert column.isnull.tolist() == [False, False, True, False]


def test_single_worker_keeps_variant_mapping_load_serial(
        tmp_path, monkeypatch):
    storage = ColumnarStorage(str(tmp_path))
    caller_threads = []

    def fake_load_raw_tensor(_base_dir, meta, device='cpu', target_dtype=None):
        caller_threads.append(threading.current_thread())
        if meta['role'] == 'isnull':
            return torch.tensor([False, False, True, False])
        return torch.tensor([0, 1, -1, 0], dtype=target_dtype or torch.int64)

    monkeypatch.setattr(config, 'columnar_num_workers', 1)
    monkeypatch.setattr(
        'src.storage.io.raw_tensor.load_raw_tensor', fake_load_raw_tensor)

    storage._load_variant_column(
        str(tmp_path),
        'cuda:0',
        inline_meta=_variant_meta(),
        type_only=True,
    )

    assert caller_threads == [threading.current_thread()] * 2


def test_packed_variant_mapping_uses_direct_compat_transport(
        tmp_path, monkeypatch):
    storage = ColumnarStorage(str(tmp_path))
    meta = _variant_meta(nbytes=16 << 20)
    meta['mapping_raw']['which'].update({
        'encoding': 'unsigned_bitpack_v1',
        'word_count': 2,
        'numel': 4,
        'bit_width': 2,
        'logical_dtype': 'int8',
        'value_base': -1,
    })
    calls = []

    class FakePacked:
        def decode(self):
            return torch.tensor([-1, 0, 1, 0], dtype=torch.int8)

    def fake_load_packed(
            _base_dir, resource, device, *, allow_compat=False,
            target_dtype=None):
        calls.append((resource['role'], device, allow_compat, target_dtype))
        return FakePacked()

    def fake_load_raw(_base_dir, resource, device='cpu', target_dtype=None):
        assert resource['role'] == 'isnull'
        return torch.tensor([True, False, False, False])

    monkeypatch.setattr(config, 'columnar_num_workers', 1)
    monkeypatch.setattr(
        'src.storage.io.raw_tensor.load_packed_unsigned_tensor',
        fake_load_packed,
    )
    monkeypatch.setattr(
        'src.storage.io.raw_tensor.load_raw_tensor', fake_load_raw
    )

    column = storage._load_variant_column(
        str(tmp_path),
        'cuda:0',
        inline_meta=meta,
        type_only=True,
        allow_compat_packed_transport=True,
    )

    assert column.data.tolist() == [-1, 0, 1, 0]
    assert calls == [('which', 'cuda:0', True, torch.int8)]


def test_variant_mapping_bytes_participate_in_packed_batch_policy(
        tmp_path, monkeypatch):
    storage = ColumnarStorage(str(tmp_path))
    mapping = {
        'which': {
            'encoding': 'unsigned_bitpack_v1',
            'nbytes': 60,
        },
        'offsets': {
            'encoding': 'unsigned_bitpack_v1',
            'nbytes': 60,
        },
    }
    json_meta = {
        'path_entries': {
            'VALUE': {
                'format': 'variant_column',
                'resource': 'value',
                'column_meta': {
                    'has_which': True,
                    'mapping_raw': mapping,
                },
            },
        },
    }
    monkeypatch.setattr(config, 'gds_compat_packed_batch_threshold', 100)

    full = storage._compile_json_path_plans(
        str(tmp_path), 'JSON', json_meta, ['VALUE'], None, None, None, None
    )
    type_only = storage._compile_json_path_plans(
        str(tmp_path), 'JSON', json_meta, ['VALUE'], None, None,
        ['VALUE'], None
    )

    assert full[0].allow_compat_packed_transport is True
    assert type_only[0].allow_compat_packed_transport is False


def test_variant_column_persists_bitpacked_mappings(
        tmp_path, monkeypatch):
    monkeypatch.setenv('TCR_PACKED_UNSIGNED_BITPACK', '1')
    monkeypatch.setenv('TCR_PACKED_UNSIGNED_MIN_ELEMENTS', '1')
    monkeypatch.setenv('TCR_PACKED_STORAGE_ALIGNMENT', '1')
    which = torch.tensor([-1, 0, 1, 0] * 64, dtype=torch.int64)
    isnull = which < 0
    offsets = torch.zeros_like(which)
    sub_columns = {}
    for type_id in (0, 1):
        mask = which == type_id
        offsets[mask] = torch.cumsum(mask.to(torch.int64), 0)[mask] - 1
        sub_columns[type_id] = Column(
            torch.arange(int(mask.sum()), dtype=torch.int64),
            dtype=DataType.int,
            device='cpu',
        )
    offsets[isnull] = -1
    variant = VariantColumn(
        sub_columns,
        which,
        offsets,
        dtype=DataType.variant,
        device='cpu',
        isnull=isnull,
    )
    column_dir = tmp_path / 'value.variant'
    column_dir.mkdir()
    storage = ColumnarStorage(str(tmp_path))

    with raw_tensor_arena(str(tmp_path)):
        meta = storage._save_variant_column(variant, str(column_dir))

    which_meta = meta['mapping_raw']['which']
    offsets_meta = meta['mapping_raw']['offsets']
    assert which_meta['role'] == 'variant_which'
    assert which_meta['encoding'] == 'unsigned_bitpack_v1'
    assert which_meta['value_base'] == -1
    assert offsets_meta['role'] == 'variant_offsets'
    assert offsets_meta['encoding'] == 'unsigned_bitpack_v1'
    restored = storage._load_variant_column(
        str(column_dir), 'cpu', inline_meta=meta
    )
    assert torch.equal(restored.data.to(torch.int64), which)
    assert torch.equal(restored.offsets.to(torch.int64), offsets)
