import numpy as np

from src.storage.columns.gpu_string_builder import (
    _discard_memmap_pages,
    _native_rows_are_dense,
    _trim_cupy_allocator_cache,
)


def test_discard_memmap_pages_preserves_readable_data(tmp_path):
    path = tmp_path / 'values.bin'
    expected = np.arange(4096, dtype=np.int32)
    expected.tofile(path)
    values = np.memmap(path, mode='r', dtype=np.int32)

    _discard_memmap_pages(values)

    assert np.array_equal(values, expected)


def test_native_rows_are_dense_uses_exact_row_identity():
    assert _native_rows_are_dense(np.arange(2_000_003, dtype=np.int64), 2_000_003)
    assert not _native_rows_are_dense(np.array([0, 1, 3], dtype=np.int64), 3)
    assert not _native_rows_are_dense(np.arange(4, dtype=np.int64), 5)


class _FakePool:
    def __init__(self):
        self.total = 4096
        self.free_calls = 0

    def total_bytes(self):
        return self.total

    def free_all_blocks(self):
        self.free_calls += 1
        self.total = 1024


class _FakeCupy:
    def __init__(self, pool):
        self.pool = pool

    def get_default_memory_pool(self):
        return self.pool


def test_trim_cupy_allocator_cache_is_opt_in(monkeypatch):
    pool = _FakePool()
    monkeypatch.delenv('TCR_JSON_GPU_TRIM_CUPY_POOL', raising=False)

    assert _trim_cupy_allocator_cache(_FakeCupy(pool)) == 0
    assert pool.free_calls == 0


def test_trim_cupy_allocator_cache_releases_free_blocks(monkeypatch):
    pool = _FakePool()
    monkeypatch.setenv('TCR_JSON_GPU_TRIM_CUPY_POOL', '1')

    assert _trim_cupy_allocator_cache(_FakeCupy(pool)) == 3072
    assert pool.free_calls == 1
