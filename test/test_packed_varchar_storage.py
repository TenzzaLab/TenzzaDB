import os

import numpy as np
import pytest
import torch

from src.storage.columns.column import LazyVarcharStringAccessor
from src.storage.io.raw_tensor import raw_tensor_arena
from src.storage.columns.tensor_string import VarChar_String, load_varchar_string, save_varchar_string


def test_packed_varchar_round_trip_and_random_access(tmp_path):
    table_dir = str(tmp_path)
    varchar_dir = os.path.join(table_dir, "column.char", "varchar_string")
    values = ["alpha", "", "json"]
    encoded = "".join(values).encode("utf-8")
    varchar = VarChar_String(
        length=torch.tensor([5, 0, 4], dtype=torch.uint8),
        str_start=torch.tensor([0, 5, 5], dtype=torch.int64),
        char_arr=torch.from_numpy(np.frombuffer(encoded, dtype=np.uint8).copy()),
        device="cpu",
        str_num=3,
    )

    with raw_tensor_arena(table_dir, enabled=True):
        metadata = save_varchar_string(varchar, varchar_dir)

    assert not os.path.exists(os.path.join(varchar_dir, "char_arr.bin"))
    assert metadata["raw_resources"]["char_arr"]["format"] == "raw_tensor_arena"

    loaded = load_varchar_string(varchar_dir, device="cpu", metadata=metadata)
    assert loaded.char_arr.cpu().numpy().tobytes() == encoded
    assert loaded.str_start.tolist() == [0, 5, 5]
    assert loaded.str_length.tolist() == [5, 0, 4]

    accessor = LazyVarcharStringAccessor(varchar_dir, {
        "count": 3,
        "values_raw": metadata["raw_resources"]["char_arr"],
        "starts_raw": metadata["raw_resources"]["str_start"],
        "lengths_raw": metadata["raw_resources"]["str_length"],
    })
    assert accessor.take([2, 0, 1]).tolist() == ["json", "alpha", ""]
    assert accessor._values is None


def test_packed_varchar_exact_sorted_lookup(tmp_path):
    table_dir = str(tmp_path)
    varchar_dir = os.path.join(table_dir, "column.char", "varchar_string")
    values = ["", "alpha", "json", "zeta"]
    encoded = "".join(values).encode("utf-8")
    starts = [0, 0, 5, 9]
    varchar = VarChar_String(
        length=torch.tensor([len(value) for value in values], dtype=torch.uint8),
        str_start=torch.tensor(starts, dtype=torch.int64),
        char_arr=torch.from_numpy(np.frombuffer(encoded, dtype=np.uint8).copy()),
        device="cpu",
        str_num=len(values),
    )

    with raw_tensor_arena(table_dir, enabled=True):
        metadata = save_varchar_string(varchar, varchar_dir)

    accessor = LazyVarcharStringAccessor(varchar_dir, {
        "count": len(values),
        "values_raw": metadata["raw_resources"]["char_arr"],
        "starts_raw": metadata["raw_resources"]["str_start"],
        "lengths_raw": metadata["raw_resources"]["str_length"],
    })
    assert [accessor.find_sorted(value) for value in values] == [0, 1, 2, 3]
    assert accessor.find_sorted("aardvark") is None
    assert accessor.find_sorted("omega") is None
    assert accessor.find_sorted("zz") is None


def test_packed_varchar_streams_memmap_source_without_format_change(
        tmp_path, monkeypatch):
    monkeypatch.setenv("TCR_PACKED_SOURCE_WRITE_CHUNK_BYTES", "4")
    source_path = tmp_path / "source.bin"
    expected = np.arange(31, dtype=np.uint8)
    expected.tofile(source_path)
    source = np.memmap(source_path, mode="r", dtype=np.uint8)
    varchar = VarChar_String(
        length=torch.tensor([31], dtype=torch.uint8),
        str_start=torch.tensor([0], dtype=torch.int64),
        char_arr=torch.tensor(source, dtype=torch.uint8),
        device="cpu",
        str_num=1,
    )
    varchar._char_arr_source = source
    table_dir = str(tmp_path / "table")
    varchar_dir = os.path.join(table_dir, "column.char", "varchar_string")

    with raw_tensor_arena(table_dir, enabled=True):
        metadata = save_varchar_string(varchar, varchar_dir)

    loaded = load_varchar_string(varchar_dir, device="cpu", metadata=metadata)
    assert loaded.char_arr.tolist() == expected.tolist()
    assert metadata["raw_resources"]["char_arr"]["format"] == "raw_tensor_arena"


def test_varchar_persistence_rejects_standalone_layout(tmp_path):
    varchar = VarChar_String(
        length=torch.tensor([1], dtype=torch.uint8),
        str_start=torch.tensor([0], dtype=torch.int64),
        char_arr=torch.tensor([97], dtype=torch.uint8),
        device="cpu",
        str_num=1,
    )
    with pytest.raises(RuntimeError, match="active table Arena"):
        save_varchar_string(varchar, str(tmp_path))


def test_varchar_loader_requires_inline_arena_metadata(tmp_path):
    with pytest.raises(ValueError, match="provided inline"):
        load_varchar_string(str(tmp_path), device="cpu")
