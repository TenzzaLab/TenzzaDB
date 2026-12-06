"""Storage-owned comparisons must not discard residual grouped predicates."""
import ctypes
import os
import re

import duckdb.duckdb
import pytest


@pytest.mark.parametrize('strict', [False, True], ids=['default-auto', 'strict-off'])
def test_streamed_contains_min_count(tmp_path, capfd, monkeypatch, strict):
    if os.environ.get('TQEX_TEST_DUCKDB_NATIVE_DEVICE') != 'cuda:0':
        pytest.skip('requires ROCm text contains')
    ctypes.CDLL(duckdb.duckdb.__file__, mode=ctypes.RTLD_GLOBAL)
    from test_workloads.clickbench.benchmark_native_vs_duckdb import _TqexSqlExecutor
    db = tmp_path / 'streamed_min.duckdb'
    with duckdb.connect(str(db), config={'threads': 8}) as con:
        con.execute("""create table t as select case when i%11=0 then null
            when i%7=0 then '' else (i%17)::varchar || chr(0) end k,
            case when i%13=0 then null when i%10019=0 then 'hit'||chr(0)
            when i%11719=0 then chr(0)||'hit' when i%769=0 then 'dense'||(i%73)::varchar
            when i%3=0 then 'Hit' else 'hi' end v from range(10000000) r(i)""")
    monkeypatch.setenv('TQEX_SMALL_GROUP_TRACE', '1')
    for needle, offset, streamed in [('hit', 2, True), ('absent', 0, True), ('dense', 0, False)]:
        sql = f"select k, min(v), count(*) n from t where k <> '' and v like '%{needle}%' group by k order by n desc"
        with duckdb.connect(str(db), config={'threads': 8}) as con:
            all_rows = con.execute(sql).fetchall()
        target = _TqexSqlExecutor(database_path=db, mode='tqex-gpu', device='cuda:0', require_native=True)
        try:
            if strict:
                target.configure_first_execution()
            _, _, rows, status = target.measure(0, f'{sql} limit 10 offset {offset}')
        finally:
            target.close()
        assert [r[2] for r in rows] == [r[2] for r in all_rows[offset:offset+10]]
        assert set(rows) <= set(all_rows) and len(set(rows)) == len(rows)
        assert status['native_physical_children'] == status['cpu_fallback_executions'] == 0
        assert ('streamed text contains matched=' in capfd.readouterr().err) == streamed


def test_small_text_min_count_exact_window(tmp_path, capfd, monkeypatch):
    if os.environ.get('TQEX_TEST_DUCKDB_NATIVE_DEVICE') != 'cuda:0':
        pytest.skip('requires ROCm small text group execution')
    ctypes.CDLL(duckdb.duckdb.__file__, mode=ctypes.RTLD_GLOBAL)
    from test_workloads.clickbench.benchmark_native_vs_duckdb import _TqexSqlExecutor
    db = tmp_path / 'small_min.duckdb'
    with duckdb.connect(str(db)) as con:
        con.execute("""create table t as select case when i%7=0 then null when i%7=1 then ''
            when i%7=2 then 'ab'||chr(0) else (i%7)::varchar end k,
            case when i%7=0 or i%5=0 then null when i%3=0 then '' when i%3=1 then 'A'||chr(0)
            else 'A' end v, case when i<1500 then 'few' when i<11500 then 'many' else '' end marker
            from range(10000000) r(i)""")
    monkeypatch.setenv('TQEX_SMALL_GROUP_TRACE', '1')
    for marker, offset, fast in [('few', 0, True), ('few', 2, True), ('few', 9, True), ('many', 0, False)]:
        base = f"select min(v), count(*) n, k from t where marker='{marker}' group by k order by n desc"
        with duckdb.connect(str(db)) as con:
            all_rows = con.execute(base).fetchall()
        ex = _TqexSqlExecutor(database_path=db, mode='tqex-gpu', device='cuda:0', require_native=True)
        try:
            ex.configure_first_execution()
            _, _, rows, status = ex.measure(0, f'{base} limit 10 offset {offset}')
            assert [r[1] for r in rows] == [r[1] for r in all_rows[offset:offset+10]]
            assert set(rows) <= set(all_rows) and len(set(rows)) == len(rows)
            assert status['native_physical_children'] == status['cpu_fallback_executions'] == 0
            assert ('small string group rows=' in capfd.readouterr().err) == fast
        finally:
            ex.close()


def test_compact_distinct_null_groups_and_offset(tmp_path, capfd, monkeypatch):
    if os.environ.get('TQEX_TEST_DUCKDB_NATIVE_DEVICE') != 'cuda:0':
        pytest.skip('requires ROCm compact DISTINCT')
    ctypes.CDLL(duckdb.duckdb.__file__, mode=ctypes.RTLD_GLOBAL)
    from test_workloads.clickbench.benchmark_native_vs_duckdb import _TqexSqlExecutor
    db = tmp_path / 'pairs.duckdb'
    with duckdb.connect(str(db)) as con:
        con.execute("""create table t as select case when i%37<>0 then '' when i%3=0 then 'none'
            when i%3=1 then chr(0) else 'x' end k,
            case when i%5=0 then null else (i%5-3)::smallint end g,
            case when i%3=0 then null when i%7=0 then '-9223372036854775808'::bigint
            when i%7=1 then 9223372036854775807 else i%11-5 end v from range(10000000) r(i)""")
        q = "select g,k,count(distinct v) n from t where k<>'' group by g,k order by n desc"
        all_rows = con.execute(q).fetchall()
        assert any(n == 0 for _, _, n in all_rows)
    monkeypatch.setenv('TQEX_COMPACT_COUNT_TRACE', '1')
    for limit, offset in [(32, 0), (6, 2), (32, 31)]:
        ex = _TqexSqlExecutor(database_path=db, mode='tqex-gpu', device='cuda:0', require_native=True)
        try:
            ex.configure_first_execution()
            _, _, rows, status = ex.measure(0, f'{q} limit {limit} offset {offset}')
            assert [r[-1] for r in rows] == [r[-1] for r in all_rows[offset:offset+limit]]
            assert set(rows) <= set(all_rows) and len(rows) == len(set(rows))
            assert status['native_physical_children'] == status['cpu_fallback_executions'] == 0
            assert 'TQEX_COMPACT_COUNT complete' in capfd.readouterr().err
        finally:
            ex.close()


def test_sparse_string_distinct_handoffs(tmp_path):
    if os.environ.get('TQEX_TEST_DUCKDB_NATIVE_DEVICE') != 'cuda:0':
        pytest.skip('requires the ROCm native backend')
    ctypes.CDLL(duckdb.duckdb.__file__, mode=ctypes.RTLD_GLOBAL)
    from test_workloads.clickbench.benchmark_native_vs_duckdb import _TqexSqlExecutor
    db = tmp_path / 'sparse.duckdb'
    with duckdb.connect(str(db)) as con:
        con.execute("""create table t as select case when i%31<>0 then ''
                    when i%5=0 then null when i%5=1 then 'x'||chr(0)
                    when i%5=2 then 'x' else repeat('z', 4096) end k,
                    case when i%4=0 then null else (i%4)::integer end n,
                    case when i%7=0 then null else i%1009-503 end v
                    from range(10000000) s(i)""")
        queries = [f'select {keys}, count(distinct v) c from t where k <> \'\' '
                   f'group by {keys} order by c desc limit 32' for keys in ('k', 'k,n')]
        expected = [con.execute(q).fetchall() for q in queries]
    for sql, want in zip(queries, expected):
        ex = _TqexSqlExecutor(database_path=db, mode='tqex-gpu', device='cuda:0', require_native=True)
        try:
            ex.configure_first_execution()
            _, _, rows, status = ex.measure(0, sql)
            assert sorted(rows, key=repr) == sorted(want, key=repr)
            assert status['native_physical_children'] == status['cpu_fallback_executions'] == 0
        finally:
            ex.close()


@pytest.mark.parametrize('repeat_rows', [1, 32])
def test_compact_distinct_adjacent_runs(tmp_path, capfd, monkeypatch, repeat_rows):
    if os.environ.get('TQEX_TEST_DUCKDB_NATIVE_DEVICE') != 'cuda:0':
        pytest.skip('requires ROCm compact DISTINCT')
    ctypes.CDLL(duckdb.duckdb.__file__, mode=ctypes.RTLD_GLOBAL)
    from test_workloads.clickbench.benchmark_native_vs_duckdb import _TqexSqlExecutor
    db = tmp_path / 'adjacent.duckdb'
    with duckdb.connect(str(db), config={'threads': 8}) as con:
        con.execute(f"""create table t as select case when not active then ''
            when j%19=0 then 'only null' else 'same-prefix-' || chr(0) || (j%19)::varchar end k,
            case when j%5=0 then null else (j%5-3)::smallint end g,
            case when j%19=0 or j%13=0 then null else j%113-56 end v
            from (select i//{repeat_rows} j, i%4096<1024 and i<2097152 active
                  from range(10000000) r(i)) s""")
        sql = "select g,k,count(distinct v) n from t where k<>'' group by g,k order by n desc limit 256"
        expected = con.execute(sql).fetchall()
    assert any(n == 0 for _, _, n in expected)
    monkeypatch.setenv('TQEX_COMPACT_COUNT_TRACE', '1')
    ex = _TqexSqlExecutor(database_path=db, mode='tqex-gpu', device='cuda:0', require_native=True)
    try:
        ex.configure_first_execution()
        _, _, rows, status = ex.measure(0, sql)
    finally:
        ex.close()
    assert sorted(rows, key=repr) == sorted(expected, key=repr)
    assert status['native_physical_children'] == status['cpu_fallback_executions'] == 0
    trace = capfd.readouterr().err
    assert 'TQEX_COMPACT_COUNT complete' in trace
    folded = int(re.search(r'rows_folded=(\d+)', trace)[1])
    assert folded > 400000 if repeat_rows > 1 else folded == 0


def test_compact_count_storage_string_comparison(tmp_path, capfd, monkeypatch):
    if os.environ.get('TQEX_TEST_DUCKDB_NATIVE_DEVICE') != 'cuda:0':
        pytest.skip('requires the ROCm compact-count backend')
    ctypes.CDLL(duckdb.duckdb.__file__, mode=ctypes.RTLD_GLOBAL)
    from test_workloads.clickbench.benchmark_native_vs_duckdb import _TqexSqlExecutor
    db = tmp_path / 'filtered.duckdb'
    with duckdb.connect(str(db)) as con:
        con.execute("""create table t as select case i%5 when 0 then NULL when 1 then ''
                    when 2 then 'x' when 3 then 'x'||chr(0) else 'z' end k,
                    (i%13)::INTEGER AS category
                    from range(10000000) s(i)""")
        queries = [f'select k,count(*) n from t where {pred} group by k order by n desc limit 10'
                   for pred in ("k <> ''", "k = 'x'", "k <> '' AND category = 1")]
        expected = [con.execute(q).fetchall() for q in queries]
    monkeypatch.setenv('TQEX_COMPACT_COUNT_TRACE', '1')
    for sql, want in zip(queries, expected):
        ex = _TqexSqlExecutor(database_path=db, mode='tqex-gpu', device='cuda:0', require_native=True)
        try:
            ex.configure_first_execution()
            _, _, rows, status = ex.measure(0, sql)
            assert sorted(rows) == sorted(want)
            assert status['native_physical_children'] == status['cpu_fallback_executions'] == 0
            assert f'complete rows_read={sum(n for _, n in want)}' in capfd.readouterr().err
        finally:
            ex.close()


@pytest.mark.parametrize("storage_filter", [False, True])
def test_conditional_compact_groups(tmp_path, capfd, monkeypatch, storage_filter):
    device = os.environ.get('TQEX_TEST_DUCKDB_NATIVE_DEVICE', '')
    if device != 'cuda:0':
        pytest.skip('requires the ROCm compact-count backend on cuda:0')
    ctypes.CDLL(duckdb.duckdb.__file__, mode=ctypes.RTLD_GLOBAL)
    from test_workloads.clickbench.benchmark_native_vs_duckdb import _TqexSqlExecutor
    database = tmp_path / 'case.duckdb'
    # The persistent scan only retains storage filters at 10 million rows.
    z_mod, input_rows = (1000, 10_000_000) if storage_filter else (3, 270003)
    with duckdb.connect(str(database), config={"threads": 8}) as con:
        con.execute("""create table events as select (i%?)::smallint z,
            case when i%11=0 then null else (i%2)::smallint end b,
            case when i%7=0 then null else (i%3-1)::smallint end a,
            case i%3 when 0 then null when 1 then '' else 'x'||chr(0) end direct,
            case i%4 when 0 then null when 1 then '' when 2 then 'x' else 'x'||chr(0) end source
            from range(?) r(i)""", [z_mod, input_rows])
        where = " where z < 2" if storage_filter else ""
        query = f"""select direct, b, case when a=0 and b=0 then source else '' end k, z, a, count(*) n
            from events{where} group by 1,2,3,4,5 order by n desc limit 1024"""
        expected = con.execute(query).fetchall()
        filtered_rows = con.execute(f"select count(*) from events{where}").fetchone()[0]
    monkeypatch.setenv('TQEX_COMPACT_COUNT_TRACE', '1')
    executor = _TqexSqlExecutor(database_path=database, mode='tqex-gpu', device=device, require_native=True)
    try:
        if storage_filter:
            executor.connection.execute("SET tqex_string_dictionary_cache='auto'")
        else:
            executor.configure_first_execution()
        trace = f"complete rows_read={filtered_rows} key=conditional"
        _, _, rows, status = executor.measure(0, query)
        assert sorted(rows, key=repr) == sorted(expected, key=repr)
        assert [r[-1] for r in rows] == [r[-1] for r in expected]
        assert status['native_physical_children'] == status['cpu_fallback_executions'] == 0
        assert trace in capfd.readouterr().err
        _, _, empty, status = executor.measure(0, query + ' OFFSET 1024')
        assert not empty and trace in capfd.readouterr().err
        assert status['native_physical_children'] == status['cpu_fallback_executions'] == 0
    finally:
        executor.close()


def test_grouped_storage_and_residual_predicates(tmp_path):
    device = os.environ.get('TQEX_TEST_DUCKDB_NATIVE_DEVICE', '')
    if not device.startswith('cuda:'):
        pytest.skip('set TQEX_TEST_DUCKDB_NATIVE_DEVICE=cuda:N for GPU coverage')
    ctypes.CDLL(duckdb.duckdb.__file__, mode=ctypes.RTLD_GLOBAL)
    from test_workloads.clickbench.benchmark_native_vs_duckdb import _TqexSqlExecutor

    database = tmp_path / 'predicates.duckdb'
    predicates = [
        "d BETWEEN DATE '2013-07-01' AND DATE '2013-07-02' AND flag = 1",
        "d BETWEEN DATE '2013-07-01' AND DATE '2013-07-02' AND (flag = 1 OR x = 2)",
        "d = DATE '2013-06-30' AND flag = 0",
        # July 1 rows have odd i (flag=1 or NULL). The individual predicates
        # are in range, so an empty result still exercises a real scan.
        "d = DATE '2013-07-01' AND flag = 0",
    ]
    queries = [f'SELECT x, group_text, count(*) n FROM t WHERE {p} GROUP BY x, group_text '
               'ORDER BY n DESC LIMIT 64' for p in predicates]
    with duckdb.connect(str(database)) as con:
        # 10M is the storage pushdown threshold. Use all groups instead of relying on ties.
        con.execute("""CREATE TABLE t AS SELECT (i%5)::BIGINT x, (i%3)::VARCHAR AS group_text,
                    CASE WHEN i%11=0 THEN NULL ELSE (i%2)::SMALLINT END flag,
                    CASE WHEN i%7=0 THEN NULL ELSE DATE '2013-06-30' + (i%4)::INT END d
                    FROM range(10000000) t(i)""")
        expected = [con.execute(q).fetchall() for q in queries]
        assert not expected[-1] and all(expected[:-1])
    for query, want in zip(queries, expected):
        executor = _TqexSqlExecutor(database_path=database, mode='tqex-gpu', device=device, require_native=True)
        try:
            executor.configure_first_execution()
            _, _, rows, status = executor.measure(0, query)
            assert sorted(rows) == sorted(want)
            assert [r[-1] for r in rows] == [r[-1] for r in want]
            assert status['selected_engine'] == 'tqex'
            assert status['native_physical_children'] == status['cpu_fallback_executions'] == 0
        finally:
            executor.close()


def test_large_text_count_prefers_streaming_in_auto(tmp_path, capfd, monkeypatch):
    import torch
    import tqex

    device = os.environ.get("TQEX_TEST_DUCKDB_NATIVE_DEVICE")
    if device != "cuda:0" or not torch.version.hip or not torch.cuda.is_available():
        pytest.skip("requires ROCm compact count")
    database = tmp_path / "large_text_count.duckdb"
    row_count = (1 << 24) + 1
    queries = [
        "SELECT k, COUNT(*) AS n FROM t GROUP BY k ORDER BY n DESC LIMIT 3",
        "SELECT 1, k, COUNT(*) AS n FROM t GROUP BY 1, k ORDER BY n DESC LIMIT 3",
    ]
    with duckdb.connect(str(database), config={"threads": 8}) as oracle:
        oracle.execute("""
            CREATE TABLE t AS
            SELECT CASE WHEN v < 8 THEN NULL
                        WHEN v < 14 THEN ''
                        WHEN v < 17 THEN 'x' || chr(0) || chr(233)
                        ELSE v::VARCHAR END AS k
            FROM (SELECT i % 1024 AS v FROM range(?) r(i))
        """, [row_count])
        expected = [oracle.execute(sql).fetchall() for sql in queries]

    monkeypatch.setenv("TQEX_NATIVE_GROUPED_MAX_GROUPS", str(row_count))
    monkeypatch.setenv("TQEX_COMPACT_COUNT_TRACE", "1")
    with tqex.connect(database, mode="tqex-gpu", device=device,
                      read_only=True, require_native=True) as target:
        target.execute("SET tqex_string_dictionary_cache='auto'")
        for sql, rows in zip(queries, expected):
            assert target.execute(sql).fetchall() == rows
            status = target.status()
            assert status["native_physical_children"] == status["cpu_fallback_executions"] == 0
            assert status["lex_dictionary_cache_builds"] == 0
            assert f"TQEX_COMPACT_COUNT complete rows_read={row_count}" in capfd.readouterr().err


def test_compact_count_storage_only_keeps_null_and_empty_keys(tmp_path, capfd, monkeypatch):
    if os.environ.get("TQEX_TEST_DUCKDB_NATIVE_DEVICE") != "cuda:0":
        pytest.skip("requires the ROCm compact-count backend")
    ctypes.CDLL(duckdb.duckdb.__file__, mode=ctypes.RTLD_GLOBAL)
    from test_workloads.clickbench.benchmark_native_vs_duckdb import _TqexSqlExecutor

    db = tmp_path / "storage_only_count.duckdb"
    sql = (
        "SELECT k, COUNT(*) n FROM t WHERE a=2 AND b=3 AND c=1 "
        "GROUP BY k ORDER BY n DESC LIMIT 10"
    )
    with duckdb.connect(str(db), config={"threads": 8}) as connection:
        connection.execute("""
            CREATE TABLE t AS SELECT
                CASE i%7 WHEN 0 THEN NULL WHEN 1 THEN '' ELSE 'x'||chr(0)||(i%7)::VARCHAR END k,
                (i%3)::INTEGER a, (i%5)::INTEGER b, (i%11)::INTEGER c
            FROM range(10000000) t(i)
        """)
        expected = connection.execute(sql).fetchall()
    assert {None, ""} <= {row[0] for row in expected}
    monkeypatch.setenv("TQEX_COMPACT_COUNT_TRACE", "1")
    executor = _TqexSqlExecutor(
        database_path=db, mode="tqex-gpu", device="cuda:0", require_native=True
    )
    try:
        _, _, rows, status = executor.measure(0, sql)
        assert sorted(rows, key=repr) == sorted(expected, key=repr)
        assert status["cpu_fallback_executions"] == status["native_physical_children"] == 0
        assert "TQEX_COMPACT_COUNT complete" in capfd.readouterr().err
    finally:
        executor.close()


@pytest.mark.parametrize("predicate", ["b=3", "b IN (1,3)"])
def test_sparse_fixed_keys_group_date_and_nullable_bigint(tmp_path, capfd, monkeypatch, predicate):
    if os.environ.get("TQEX_TEST_DUCKDB_NATIVE_DEVICE") != "cuda:0":
        pytest.skip("requires the ROCm compact-count backend")
    ctypes.CDLL(duckdb.duckdb.__file__, mode=ctypes.RTLD_GLOBAL)
    from test_workloads.clickbench.benchmark_native_vs_duckdb import _TqexSqlExecutor

    db = tmp_path / "storage_fixed_count.duckdb"
    sql = (
        f"SELECT d, COUNT(*) n, k FROM t WHERE a=2 AND {predicate} AND c=1 "
        "GROUP BY k,d ORDER BY n DESC"
    )
    with duckdb.connect(str(db), config={"threads": 8}) as connection:
        connection.execute("""
            CREATE TABLE t AS SELECT
                CASE WHEN i%13=0 THEN NULL ELSE (i%107-53)::BIGINT END k,
                CASE WHEN i%7=0 THEN NULL ELSE DATE '1969-12-21'+(i%19)::INTEGER END d,
                (i%3)::INTEGER a, (i%5)::INTEGER b, (i%11)::INTEGER c
            FROM range(10000000) t(i)
        """)
        expected = connection.execute(sql).fetchall()
    assert any(d is None for d, _, _ in expected)
    assert any(k is None for _, _, k in expected)
    monkeypatch.setenv("TQEX_COMPACT_COUNT_TRACE", "1")
    executor = _TqexSqlExecutor(
        database_path=db, mode="tqex-gpu", device="cuda:0", require_native=True
    )
    try:
        _, _, rows, status = executor.measure(0, sql + " LIMIT 10 OFFSET 100")
        assert [row[1] for row in rows] == [row[1] for row in expected[100:110]]
        assert len(set(rows)) == len(rows) and set(rows) <= set(expected)
        assert status["cpu_fallback_executions"] == status["native_physical_children"] == 0
        assert "sparse fixed-key count rows=" in capfd.readouterr().err
    finally:
        executor.close()


@pytest.mark.parametrize('bucket, staged', [(1, True), (2, False)])
def test_exact_staged_filtered_text_window(tmp_path, monkeypatch, capfd, bucket, staged):
    if os.environ.get("TQEX_TEST_DUCKDB_NATIVE_DEVICE") != "cuda:0":
        pytest.skip("requires the ROCm compact-count backend")
    from test_workloads.clickbench.benchmark_native_vs_duckdb import _TqexSqlExecutor
    ctypes.CDLL(duckdb.duckdb.__file__, mode=ctypes.RTLD_GLOBAL)
    path = tmp_path / "events.duckdb"
    with duckdb.connect(str(path), config={"threads": 8}) as cpu:
        cpu.execute("""
            CREATE TABLE events AS SELECT
              CASE WHEN i % 31 = 0 THEN NULL WHEN i % 37 = 0 THEN ''
                   ELSE 'title-' || chr(0) || (i % 109)::VARCHAR END k,
              CASE WHEN i < 80000 THEN 1 WHEN i < 1200000 THEN 2 ELSE 0 END AS bucket,
              (i % 2)::INTEGER AS present, (i % 3)::INTEGER AS marker
            FROM range(10000000) r(i)
        """)
        base = (f"SELECT k, count(*) n FROM events WHERE bucket={bucket} AND present=1 AND marker=1 "
                "GROUP BY k ORDER BY n DESC")
        expected = cpu.execute(base).fetchall()
    monkeypatch.setenv("TQEX_COMPACT_COUNT_TRACE", "1")
    engine = _TqexSqlExecutor(database_path=path, mode="tqex-gpu", device="cuda:0", require_native=True)
    try:
        _, _, rows, status = engine.measure(0, base + " LIMIT 20 OFFSET 4")
        assert [n for _, n in rows] == [n for _, n in expected[4:24]]
        assert set(rows) <= set(expected)
        assert len(set(rows)) == 20
        assert status["cpu_fallback_executions"] == status["native_physical_children"] == 0
        trace = capfd.readouterr().err
        assert ("TQEX_COMPACT_COUNT staged " in trace) == staged
        if not staged:
            assert "TQEX_COMPACT_COUNT retry" in trace
    finally:
        engine.close()
