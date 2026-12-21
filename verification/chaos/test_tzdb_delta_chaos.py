'''Static, mutation, snapshot isolation and device checks for writable .tzdb files.'''

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import ctypes
from pathlib import Path
import sys
from threading import Barrier

import duckdb
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
for entry in (str(ROOT / 'python'), str(ROOT)):
    if entry not in sys.path:
        sys.path.insert(0, entry)

import tenzza  # noqa: E402
from tests.c_abi.engine_mem import EngineGpuMemory  # noqa: E402
from verification.chaos.chaos_helpers import _require_gpu_device  # noqa: E402
from verification.core.gpu_probe import find_engine_library  # noqa: E402

BASE = 129
ROUNDS = 50
SCAN = 'SELECT id, amount, label FROM tenzza_scan_tzdb(?) ORDER BY id'


def _source(start, stop):
    return f'''SELECT i::BIGINT AS id,
                      CASE WHEN i % 5 <> 0 THEN i::DOUBLE / 8 END AS amount,
                      CASE WHEN i % 7 <> 0 THEN 'row-' || i::VARCHAR END AS label
               FROM range({start}, {stop}) AS src(i)'''


def _info(con, path):
    return con.execute('SELECT * FROM tenzza_tzdb_delta_info(?)', [path]).fetchone()


def _epoch(con, path):
    info = _info(con, path)
    return info[0], info[5]


def _scan(con, path):
    return con.execute(SCAN, [path]).fetchall()


def _append(con, path, sql, count):
    result = con.execute('SELECT * FROM tenzza_append_tzdb(?, ?)', [path, sql]).fetchone()
    assert result[0] == count


def _delete(con, path, predicate):
    return con.execute('SELECT * FROM tenzza_delete_tzdb(?, ?)', [path, predicate]).fetchone()


def _compact(con, path):
    return con.execute('SELECT * FROM tenzza_compact_tzdb(?)', [path]).fetchone()


@pytest.fixture
def snapshot(tmp_path):
    path = str(tmp_path / 'records.tzdb')
    with tenzza.connect(device=_require_gpu_device(), cpu_threads=2) as con, duckdb.connect(
        ':memory:', config={'threads': '2'}
    ) as oracle:
        sql = _source(0, BASE)
        oracle.execute(f'CREATE TABLE expected AS {sql}')
        con.execute('SELECT * FROM tenzza_write_tzdb(?, ?, ?)', [path, 'records', sql]).fetchall()
        yield con, path, oracle


def _expected(oracle):
    return oracle.execute('SELECT * FROM expected ORDER BY id').fetchall()


def test_static_snapshot_is_byte_exact(snapshot):
    con, path, oracle = snapshot
    base = Path(path)
    original = base.read_bytes()
    assert original[:8] == b'TZDB0001'
    assert original[12:16] == bytes(4)
    assert _info(con, path)[1:] == (BASE, 0, 0, 0, BASE, False)
    assert _scan(con, path) == _expected(oracle)
    assert base.read_bytes() == original
    assert not list(base.parent.glob(base.name + '.tzdl*'))


def test_delta_round_trip(snapshot):
    con, path, oracle = snapshot
    original = Path(path).read_bytes()
    _append(con, path, _source(BASE, BASE), 0)
    assert _delete(con, path, 'id < 0')[:2] == (0, 0)
    assert _scan(con, path) == _expected(oracle)
    total = 0
    for start, stop, predicate in ((BASE, 194, 'id % 23 = 0'), (194, 259, 'id IN (63, 193, 256)')):
        sql = _source(start, stop)
        prior, _ = _epoch(con, path)
        _append(con, path, sql, stop - start)
        oracle.execute(f'INSERT INTO expected {sql}')
        epoch, base, groups, added, deleted, live, active = _info(con, path)
        assert epoch > prior and active and groups > 0
        assert (base, added, deleted, live) == (BASE, stop - BASE, total, stop - total)
        count = oracle.execute(f'DELETE FROM expected WHERE {predicate}').fetchone()[0]
        total += count
        changed, cumulative, committed = _delete(con, path, predicate)
        assert (changed, cumulative) == (count, total)
        assert committed > epoch
        assert _epoch(con, path) == (committed, stop - total)
        assert _delete(con, path, predicate)[:2] == (0, total)
        assert Path(path).read_bytes() == original
        assert _scan(con, path) == _expected(oracle)

    prior = _epoch(con, path)
    Path(path + '.tzdl.tmp').write_bytes(b'TZDL')
    assert _scan(con, path) == _expected(oracle)
    assert _epoch(con, path) == prior
    live, reclaimed, epoch = _compact(con, path)
    assert (live, reclaimed) == (prior[1], total) and epoch > prior[0]
    assert _info(con, path)[:6] == (epoch, live, 0, 0, 0, live)
    assert _scan(con, path) == _expected(oracle)
    assert _delete(con, path, 'TRUE')[:2] == (live, live)
    assert _scan(con, path) == []
    assert con.execute('SELECT count(*), sum(id) FROM tenzza_scan_tzdb(?)', [path]).fetchone() == (0, None)


def test_concurrent_delta_snapshots(snapshot):
    '''Each append adds three rows and each delete removes one, giving every
    logical version a unique cardinality. Compaction preserves that version.
    Resolve observations after joining so a reader can see a commit before
    its writer returns, without serializing the scan behind a Python lock.
    '''
    con, path, oracle = snapshot
    references = [_expected(oracle)]
    batches = []
    for step in range(ROUNDS):
        start = BASE + 3 * step
        sql = _source(start, start + 3)
        predicate = f'id = {step}'
        batches.append((sql, predicate))
        oracle.execute(f'INSERT INTO expected {sql}')
        references.append(_expected(oracle))
        oracle.execute(f'DELETE FROM expected WHERE {predicate}')
        references.append(_expected(oracle))

    versions = {len(rows): index for index, rows in enumerate(references)}
    assert len(versions) == len(references)
    initial = _epoch(con, path)
    assert initial[1] == BASE
    gate = Barrier(6, timeout=60)

    def worker(connection, role):
        observations = []
        try:
            for step, (sql, predicate) in enumerate(batches):
                gate.wait()
                if role == 'writer':
                    _append(connection, path, sql, 3)
                    appended = _epoch(connection, path)
                    assert appended[1] == len(references[2 * step + 1])
                    changed, _, epoch = _delete(connection, path, predicate)
                    assert changed == 1 and epoch > appended[0]
                    observations.extend([appended, (epoch, len(references[2 * step + 2]))])
                elif role == 'compactor':
                    live, _, epoch = _compact(connection, path)
                    observations.append((epoch, live))
                else:
                    before = _epoch(connection, path)
                    rows = _scan(connection, path)
                    after = _epoch(connection, path)
                    observations.append((before, rows, after))
        except BaseException:
            gate.abort()
            raise
        return observations

    with ExitStack() as stack:
        connections = [stack.enter_context(con.cursor()) for _ in range(6)]
        with ThreadPoolExecutor(max_workers=6) as pool:
            roles = ['writer', 'compactor'] + ['reader'] * 4
            futures = [pool.submit(worker, conn, role) for conn, role in zip(connections, roles)]
            writes, compactions, *readers = [future.result() for future in futures]

    final = _epoch(con, path)
    assert final[1] == len(references[-1])
    assert _scan(con, path) == references[-1]
    history = [initial, *writes, *compactions, final]
    for observations in readers:
        previous = initial[0]
        for before, rows, after in observations:
            assert previous <= before[0] <= after[0] <= final[0]
            previous = after[0]
            history.extend((before, after))

    by_epoch = {}
    previous_version = 0
    for epoch, live in sorted(history):
        version = versions[live]
        assert by_epoch.setdefault(epoch, version) == version
        assert version >= previous_version
        previous_version = version

    for observations in readers:
        for before, rows, after in observations:
            first, last = by_epoch[before[0]], by_epoch[after[0]]
            if before[0] == after[0]:
                assert rows == references[first]
            else:
                assert any(rows == references[index] for index in range(first, last + 1)), (before, after)


@pytest.mark.parametrize('offset,count,stride', [(0, 64, 1), (1, 129, 3), (67, 65, 5), (128, 7, 0)])
def test_delete_vector_abi(offset, count, stride):
    _require_gpu_device()
    library = find_engine_library()
    assert library is not None
    engine = ctypes.CDLL(str(library))
    memory = EngineGpuMemory(engine, device_id=0)
    build = engine.tenzza_tzdb_delta_build_alive_row_ids
    mask = engine.tenzza_tzdb_delta_mask_filter_bits
    ptr, u64, i32 = ctypes.c_void_p, ctypes.c_uint64, ctypes.c_int32
    build.argtypes = [ptr, u64, u64, ptr, ctypes.POINTER(u64), i32]
    mask.argtypes = [ptr, ptr, u64, u64, i32]
    build.restype = mask.restype = i32

    def packed(bits):
        words = [0] * ((len(bits) + 63) // 64)
        for index, bit in enumerate(bits):
            if bit:
                words[index // 64] |= 1 << (index % 64)
        return np.array(words, dtype=np.uint64)

    deleted = [bool(stride and index % stride == 0) for index in range(offset + count)]
    alive = [index for index in range(offset, offset + count) if not deleted[index]]
    selected = [index % 4 != 1 for index in range(count)]
    filtered = [flag and not deleted[offset + index] for index, flag in enumerate(selected)]
    try:
        bits = memory.upload(packed(deleted))
        filters = memory.upload(packed(selected))
        ids = memory.alloc(count * ctypes.sizeof(ctypes.c_uint32), fill_byte=255)
        size = u64(count + 1)
        assert build(bits, offset, count, ids, ctypes.byref(size), 0) == 0
        assert mask(filters, bits, offset, count, 0) == 0
        memory.sync()
        assert size.value == len(alive)
        assert memory.download(ids, count, np.uint32)[:size.value].tolist() == alive
        expected = packed(filtered)
        np.testing.assert_array_equal(memory.download(filters, expected.size, np.uint64), expected)
    finally:
        memory.free_all()
