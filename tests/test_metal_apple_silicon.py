import ctypes as ct
import platform
import statistics
import sys
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path

import duckdb
import numpy as np
import pytest

pytestmark = pytest.mark.skipif(
    sys.platform != 'darwin' or platform.machine() != 'arm64', reason='Apple Silicon required'
)
ROOT = Path(__file__).resolve().parents[1]
LIB = ROOT / 'engine/build/libtenzza_engine.dylib'
PTR = ct.c_void_p
U64 = ct.c_uint64


class Column(ct.Structure):
    _fields_ = [('data', PTR), ('offs', PTR), ('lens', PTR), ('valid', PTR),
                ('rows', U64), ('size', U64), ('dtype', ct.c_int32), ('storage', ct.c_int32),
                ('tail', ct.c_byte * 104)]


class Info(ct.Structure):
    _fields_ = [('index', ct.c_int32), ('backend', ct.c_int32), ('bytes', U64), ('cache', U64),
                ('cores', ct.c_uint32), ('warp', ct.c_uint32), ('shared', ct.c_uint32),
                ('uma', ct.c_uint8), ('pad', ct.c_byte * 3), ('name', ct.c_char * 128)]


@pytest.fixture(scope='module')
def engine():
    lib = ct.CDLL(str(LIB))
    info = Info()
    assert lib.tenzza_device_info(0, ct.byref(info)) == 0
    assert (info.backend, info.uma, info.warp) == (3, 1, 32)
    assert lib.tenzza_warmup_runtime() == 0
    print(info.name.decode(), 'backend_kind=3 UMA=1 warp=32')
    return lib


@contextmanager
def shared(lib, count, kind):
    ptr = PTR()
    assert lib.tenzza_device_alloc(U64(count * ct.sizeof(kind)), ct.byref(ptr), 0) == 0
    try:
        yield np.ctypeslib.as_array((kind * count).from_address(ptr.value))
    finally:
        assert lib.tenzza_device_free(ptr, 0) == 0


@pytest.mark.parametrize('count', [1, 31, 32, 257, 65539])
def test_scan(engine, count):
    with shared(engine, count, ct.c_int32) as src, shared(engine, count, ct.c_int32) as dst:
        src[:] = np.arange(count) % 7
        views = [Column(data=arr.ctypes.data, rows=count, dtype=2) for arr in (src, dst)]
        assert engine.tenzza_prim_prefix_sum(ct.byref(views[0]), None, 0, ct.byref(views[1]), 0) == 0
        np.testing.assert_array_equal(dst, src.cumsum())


def test_radix_rle(engine):
    count = 65539
    with ExitStack() as stack:
        src, dst, unique = [stack.enter_context(shared(engine, count, ct.c_int32)) for _ in range(3)]
        ids, order, lengths = [stack.enter_context(shared(engine, count, ct.c_uint32)) for _ in range(3)]
        src[:] = np.random.default_rng(17).integers(-500, 501, count)
        ids[:] = np.arange(count)
        views = [Column(data=arr.ctypes.data, rows=count, dtype=2) for arr in (src, dst, unique)]
        assert engine.tenzza_prim_radix_sort(ct.byref(views[0]), PTR(ids.ctypes.data), 0,
                                            ct.byref(views[1]), PTR(order.ctypes.data), 0) == 0
        np.testing.assert_array_equal(order, np.argsort(src, kind='stable'))
        np.testing.assert_array_equal(dst, src[order])
        groups = U64()
        assert engine.tenzza_prim_rle_unique(ct.byref(views[1]), ct.byref(views[2]),
                                            PTR(lengths.ctypes.data), ct.byref(groups), 0) == 0
        values, runs = np.unique(src, return_counts=True)
        assert groups.value == len(values)
        np.testing.assert_array_equal(unique[:groups.value], values)
        np.testing.assert_array_equal(lengths[:groups.value], runs)


def timed(run):
    run()
    samples = []
    for _ in range(3):
        start = time.perf_counter_ns()
        result = run()
        samples.append((time.perf_counter_ns() - start) / 1e6)
    return result, statistics.median(samples)


def test_select_10m(engine):
    count = 10_000_000
    with ExitStack() as stack:
        flags = stack.enter_context(shared(engine, count, ct.c_uint8))
        ids = stack.enter_context(shared(engine, count, ct.c_uint32))
        flags[:] = np.arange(count, dtype=np.uint32) % 10 == 0
        cpu = stack.enter_context(duckdb.connect(config={'threads': '2'}))
        cpu.execute('create table src as select i::uinteger as idx, i%10=0 as flag from range(?) t(i)', [count])

        def select():
            size = U64()
            assert engine.tenzza_prim_select_nonzero(PTR(flags.ctypes.data), None, U64(count),
                                                     PTR(ids.ctypes.data), ct.byref(size), 0) == 0
            return ids[:size.value].copy()

        actual, gpu_ms = timed(select)
        expected, cpu_ms = timed(lambda: cpu.execute('select idx from src where flag').fetchnumpy()['idx'])
        np.testing.assert_array_equal(actual, expected)
        print(f'10M precomputed flags: Metal ABI {gpu_ms:.3f} ms, DuckDB SQL {cpu_ms:.3f} ms')


@pytest.fixture(scope='module')
def sql_path(engine, tmp_path_factory):
    path = str(tmp_path_factory.mktemp('metal') / 'oracle.duckdb')
    with duckdb.connect(path, config={'threads': '2'}) as setup:
        setup.execute("create table facts as select i::int as id, (i%37)::int as grp, "
                      "('value' || (i%37)::varchar) as label from range(10000000) t(i)")
    return path


@contextmanager
def connections(path):
    import tenzza

    with ExitStack() as stack:
        gpu = stack.enter_context(tenzza.connect(path, mode='gpu', required=True, cpu_threads=2,
                                                 engine_library=LIB, read_only=True))
        gpu.execute('set tenzza_required=true')
        cpu = stack.enter_context(duckdb.connect(config={'threads': '2'}))
        cpu.execute(f"attach '{path}' as oracle (read_only)")
        cpu.execute('use oracle')
        yield gpu, cpu


def compare(pair, sql, label):
    import tenzza

    gpu, cpu = pair
    expected, cpu_ms = timed(lambda: cpu.execute(sql).fetchall())
    actual, gpu_ms = timed(lambda: gpu.execute(sql).fetchall())
    status = tenzza.status(gpu)
    assert status.selected_engine == 'tenzza'
    assert status.cpu_fallback_executions == 0
    assert actual == expected
    print(f'{label}: Metal SQL {gpu_ms:.3f} ms, DuckDB SQL {cpu_ms:.3f} ms')


@pytest.mark.parametrize('sql', [
    'select sum(id*2+1) from facts where grp < 10',
    'select grp, count(*), sum(id) from facts group by grp order by grp',
    'select id, grp from facts order by grp desc, id limit 50',
    'select sum(a.id) from facts a join facts b on a.id=b.id join facts c on b.id=c.id where c.id<50000',
    "select lower(label), count(*) from facts where label like 'value1%' group by 1 order by 1",
    'select id, row_number() over(partition by grp order by id) from facts where id<50000 order by id',
    'select grp from facts where grp<10 union select grp from facts where grp>20 order by grp',
])
def test_sql(sql_path, sql):
    with connections(sql_path) as pair:
        compare(pair, sql, '10M')


@pytest.fixture(scope='module')
def tpch(engine, tmp_path_factory):
    path = str(tmp_path_factory.mktemp('sf1') / 'sf1.duckdb')
    module = ROOT / 'extension/build/release/extension/tpch/tpch.duckdb_extension'
    with duckdb.connect(path, config={'threads': '2', 'allow_unsigned_extensions': 'true'}) as setup:
        setup.execute(f"load '{module}'")
        setup.execute('call dbgen(sf=1)')
        queries = dict(setup.execute('select query_nr, query from tpch_queries()').fetchall())
    return path, queries


@pytest.mark.parametrize('number', range(1, 23))
def test_tpch_sf1(tpch, number):
    path, queries = tpch
    with connections(path) as pair:
        compare(pair, queries[number], f'SF1 Q{number}')
