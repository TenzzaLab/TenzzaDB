import numpy as np
import torch

from src.init import column_builder as chunked_table_reader
from src.init.streaming import _append_scalar_arrays, _load_scalar_state


def test_streaming_spool_compacts_row_indexes(tmp_path, monkeypatch):
    monkeypatch.setenv("TCR_JSON_STREAM_ROW_INDEX_INT32", "1")
    state = {"prefix": "path", "record": "path.pkl"}

    _append_scalar_arrays(
        tmp_path,
        state,
        {
            "type_mask": 16,
            "string_rows": np.array([0, 3], dtype=np.int64),
            "string_starts": np.array([0, 4], dtype=np.int64),
            "string_lengths": np.array([4, 2], dtype=np.int32),
            "string_bytes": np.frombuffer(b"testok", dtype=np.uint8),
        },
        row_offset=100,
    )

    loaded = _load_scalar_state(tmp_path, state, records=[])
    assert loaded["string_rows"].dtype == np.dtype(np.int32)
    assert loaded["string_rows"].tolist() == [100, 103]
    assert loaded["string_starts"].dtype == np.dtype(np.int64)
    assert loaded["string_lengths"].dtype == np.dtype(np.uint8)

    _append_scalar_arrays(
        tmp_path,
        state,
        {
            "type_mask": 16,
            "string_rows": np.array([0], dtype=np.int64),
            "string_starts": np.array([0], dtype=np.int64),
            "string_lengths": np.array([300], dtype=np.int32),
            "string_bytes": np.zeros(300, dtype=np.uint8),
        },
        row_offset=200,
    )

    upgraded = _load_scalar_state(tmp_path, state, records=[])
    assert upgraded["string_lengths"].dtype == np.dtype(np.int16)
    assert upgraded["string_lengths"].tolist() == [4, 2, 300]


def test_streaming_spool_keeps_empty_row_array_dtype_stable(tmp_path, monkeypatch):
    monkeypatch.setenv("TCR_JSON_STREAM_ROW_INDEX_INT32", "1")
    state = {"prefix": "empty-first", "record": "empty-first.pkl"}

    _append_scalar_arrays(
        tmp_path,
        state,
        {"type_mask": 16, "string_rows": np.array([], dtype=np.int64)},
        row_offset=0,
    )
    _append_scalar_arrays(
        tmp_path,
        state,
        {"type_mask": 16, "string_rows": np.array([2], dtype=np.int64)},
        row_offset=10,
    )

    loaded = _load_scalar_state(tmp_path, state, records=[])
    assert loaded["string_rows"].dtype == np.dtype(np.int32)
    assert loaded["string_rows"].tolist() == [12]


def test_object_string_variant_preserves_compact_rows(monkeypatch):
    captured = {}

    def fake_string_column(meta, row_count, path=None, device="cpu"):
        captured["rows"] = meta["string_rows"]
        return object()

    monkeypatch.setattr(
        chunked_table_reader,
        "_create_scalar_column_from_native_buffer",
        fake_string_column,
    )
    monkeypatch.setattr(
        chunked_table_reader.ObjectMarkerColumn,
        "full",
        lambda row_count, device="cpu": object(),
    )

    column = chunked_table_reader.create_object_string_column_from_native(
        [],
        {
            "type_mask": 16,
            "null_rows": np.empty(0, dtype=np.int32),
            "object_rows": np.array([0, 3], dtype=np.int32),
            "string_rows": np.array([1, 4], dtype=np.int32),
        },
        row_count=5,
        device="cpu",
    )

    assert captured["rows"].dtype == np.dtype(np.int32)
    assert captured["rows"].tolist() == [0, 1]
    assert column.data.dtype == torch.int8
    assert column.data.tolist() == [0, 1, -1, 0, 1]
    assert column.offsets.dtype == torch.int32
    assert column.offsets.tolist() == [0, 0, -1, 1, 1]


def test_mixed_object_scalar_path_keeps_addressable_object_children():
    rows = [
        {"subject": {"$type": "strongRef", "cid": "c0"}},
        {"subject": "did:plc:one"},
        {"subject": {"cid": "c1"}},
        {},
    ]

    row_count, keys, path_values, path_tags = chunked_table_reader.parse_json(rows)

    assert row_count == 4
    assert {"subject", "subject.$type", "subject.cid"} <= keys
    assert sorted(row for row, _ in path_values["subject"]) == [0, 1, 2]
    assert [row for row, _ in path_values["subject.$type"]] == [0]
    assert [row for row, _ in path_values["subject.cid"]] == [0, 2]
    assert path_tags["subject"] & 1
    assert path_tags["subject"] & 4


def test_sparse_array_builds_compact_offsets():
    column = chunked_table_reader.create_array_column_sparse(
        [
            (1, ("ARRAY", [10, 20])),
            (3, ("ARRAY", [30])),
            (4, ("ARRAY", [])),
        ],
        row_count=5,
        device="cpu",
    )

    assert column.row_offsets.dtype == torch.int32
    assert column.row_offsets.tolist() == [0, 0, 2, 2, 3, 3]
    assert column.isnull.tolist() == [True, False, True, False, False]
