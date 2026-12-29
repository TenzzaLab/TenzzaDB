# SPDX-License-Identifier: Apache-2.0
"""GPU parity and edge-case tests for Layer 1A generic single-column dictionary peeling."""

from __future__ import annotations

import os
from pathlib import Path

import duckdb
import pytest
import tenzza
from tenzza._probe import detect_gpu_device


def _require_gpu_device() -> str:
    device = os.getenv("TENZZA_TEST_DEVICE") or detect_gpu_device()
    if not device or device == "cpu":
        pytest.skip("GPU required")
    return device


def _read_memory_stats(con: duckdb.DuckDBPyConnection) -> dict[str, int]:
    cur = con.execute("SELECT * FROM tenzza_memory_stats()")
    cols = [d[0] for d in cur.description]
    rows = cur.fetchall()
    assert len(rows) == 1
    return {k: int(v) for k, v in zip(cols, rows[0]) if isinstance(v, (int, float))}


def _assert_gpu_clean(
    con: duckdb.DuckDBPyConnection,
    evictions_before: int,
    label: str,
) -> None:
    st = tenzza.status(con)
    assert st["selected_engine"] == "tenzza", (label, st)
    assert int(st["cpu_fallback_executions"]) == 0, (label, st)
    sstats = tenzza.storage_stats(con)
    assert int(sstats.get("eviction_count", 0)) == evictions_before, (label, sstats)
    mstats = _read_memory_stats(con)
    assert int(mstats["query_live_bytes"]) == 0, (label, mstats)


def _build_resident_and_tzdb_tables(tmp_path: Path, device: str) -> tuple[Path, Path]:
    src_db = tmp_path / "dict_peel_src.db"
    tz_shell = tmp_path / "dict_peel_tz.db"
    # Multi-column schema puts VARCHAR columns at slot > 0 (slot 2 and slot 3) to
    # exercise BoundReferenceExpression remapping from slot s -> 0 on 1-col dict tables.
    with duckdb.connect(str(src_db), config={"threads": 2}) as cpu:
        cpu.execute(
            """
            CREATE TABLE items AS
            SELECT
                CAST(i AS BIGINT) AS id,
                CAST(i % 13 AS INTEGER) AS tag,
                CASE
                    WHEN i % 29 = 0 THEN NULL
                    WHEN i % 23 = 0 THEN ''
                    WHEN i % 19 = 0 THEN 'MiXeD_' || CAST(i % 17 AS VARCHAR) || '_end'
                    ELSE 'Alpha-' || CAST(i % 31 AS VARCHAR) || '-Tail'
                END AS s,
                CASE
                    WHEN i % 37 = 0 THEN NULL
                    ELSE CAST((i % 41) + 10 AS VARCHAR)
                END AS num_s
            FROM range(100000) t(i)
            """
        )
        cpu.execute(
            """
            CREATE TABLE cast_edge AS
            SELECT
                CAST(i AS BIGINT) AS id,
                CAST(i % 7 AS INTEGER) AS grp,
                CASE
                    WHEN i % 500 = 0 THEN 'not_a_number'
                    WHEN i % 17 = 0 THEN NULL
                    ELSE CAST((i % 25) + 1 AS VARCHAR)
                END AS code_str
            FROM range(40000) t(i)
            """
        )
        cpu.execute(
            """
            CREATE TABLE high_sel AS
            SELECT
                CAST(i AS BIGINT) AS id,
                CAST(i % 5 AS INTEGER) AS bucket,
                CASE
                    WHEN i % 19 = 0 THEN NULL
                    ELSE 'Val_' || CAST(i % 64 AS VARCHAR)
                END AS label
            FROM range(100000) t(i)
            """
        )
        cpu.execute("CHECKPOINT")

    with duckdb.connect(str(tz_shell), config={"threads": 2}) as db:
        db.execute("CREATE TABLE items(id BIGINT, tag INTEGER, s VARCHAR, num_s VARCHAR)")
        db.execute("CHECKPOINT")

    with tenzza.connect(str(src_db), mode="auto", device=device, cpu_threads=2) as writer:
        writer.execute(
            f"COPY items TO '{tz_shell.with_suffix('.tzdb')}' (FORMAT tenzza, RG_SIZE 16384)"
        )
    return src_db, tz_shell


@pytest.mark.parametrize("disabled", [0, 1])
@pytest.mark.parametrize("backend", ["resident", "tzdb"])
def test_dict_peel_varchar_and_scalar_expressions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, disabled: int, backend: str
) -> None:
    device = _require_gpu_device()
    src_db, tz_shell = _build_resident_and_tzdb_tables(tmp_path, device)

    queries = [
        # VARCHAR returns: substring/lower, regexp_replace, COALESCE, CASE WHEN IS NULL
        (
            "varchar_lower_sub_coalesce_case",
            """
            SELECT
                id,
                LOWER(SUBSTRING(s, 2, 6)) AS sub_low,
                REGEXP_REPLACE(s, '[0-9]+', '#') AS re_str,
                COALESCE(s, 'fallback') AS coal_s,
                CASE WHEN s IS NULL THEN 'null' WHEN s = '' THEN 'empty' ELSE UPPER(s) END AS case_s
            FROM items
            WHERE id < 500 OR (id % 997 = 0)
            ORDER BY id
            LIMIT 250
            """,
        ),
        # Fixed scalar returns with slot > 0: STRLEN, IS NULL, CAST, arithmetic, CASE
        (
            "scalar_strlen_isnull_cast_arith",
            """
            SELECT
                id,
                STRLEN(s) AS slen,
                s IS NULL AS s_null,
                s IS NOT NULL AS s_not_null,
                CAST(num_s AS INTEGER) * 3 + 7 AS num_calc,
                CASE WHEN s IS NULL THEN -1 ELSE STRLEN(s) * 2 + 1 END AS case_len
            FROM items
            WHERE id < 500 OR (id % 991 = 0)
            ORDER BY id
            LIMIT 250
            """,
        ),
        # Chained VARCHAR_DICT_TRANSIENT with dict_valid_bits feeding outer peeled expressions
        (
            "transient_dict_chained_dict_valid_bits",
            """
            WITH step1 AS (
                SELECT
                    id,
                    tag,
                    CASE WHEN s = '' THEN NULL ELSE REGEXP_REPLACE(LOWER(s), '[0-9]+', 'N') END AS td_s
                FROM items
            )
            SELECT
                COALESCE(td_s, 'missing') AS key_s,
                COUNT(*) AS cnt,
                SUM(STRLEN(td_s)) AS sum_len,
                SUM(CASE WHEN td_s IS NULL THEN 1 ELSE 0 END) AS null_cnt,
                MIN(UPPER(SUBSTRING(td_s, 1, 5))) AS min_u,
                MAX(COALESCE(UPPER(td_s), 'ZZZ')) AS max_u
            FROM step1
            GROUP BY 1
            ORDER BY 1
            """,
        ),
        # Full-table aggregate forcing peeled projection over all 100k rows
        (
            "full_table_peeled_agg",
            """
            SELECT
                COALESCE(LOWER(SUBSTRING(s, 1, 5)), 'null_grp') AS g,
                COUNT(*) AS n,
                SUM(COALESCE(CAST(num_s AS BIGINT), 0)) AS sum_num,
                SUM(CASE WHEN s IS NULL THEN 1 ELSE STRLEN(s) END) AS sum_len
            FROM items
            GROUP BY 1
            ORDER BY 1
            """,
        ),
    ]

    with duckdb.connect(str(src_db), config={"threads": 2}) as cpu:
        expected = {name: cpu.execute(sql).fetchall() for name, sql in queries}

    target_db = tz_shell if backend == "tzdb" else src_db
    monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", str(disabled))
    with tenzza.connect(
        str(target_db),
        device=device,
        mode="gpu",
        require_native=True,
        read_only=True,
        cpu_threads=2,
    ) as gpu:
        gpu.execute(f"SET tenzza_disable_specializations={disabled}")
        # Warm resident table columns first on resident backend so VARCHAR_DICT_REF is active.
        gpu.execute("SELECT COUNT(*), COUNT(s), COUNT(num_s) FROM items").fetchall()
        ev_before = int(tenzza.storage_stats(gpu).get("eviction_count", 0))
        for name, sql in queries:
            got = gpu.execute(sql).fetchall()
            assert got == expected[name], f"[{backend} ds={disabled}] mismatch in {name}"
            _assert_gpu_clean(gpu, ev_before, f"{backend}:ds={disabled}:{name}")


@pytest.mark.parametrize("disabled", [0, 1])
def test_dict_peel_dead_entry_throw_and_high_selectivity_decline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, disabled: int
) -> None:
    device = _require_gpu_device()
    src_db, _ = _build_resident_and_tzdb_tables(tmp_path, device)

    filtered_cast_sql = """
        SELECT
            grp,
            COUNT(*) AS cnt,
            SUM(CAST(code_str AS INTEGER)) AS sum_v,
            MIN(CAST(code_str AS INTEGER)) AS min_v,
            MAX(CAST(code_str AS INTEGER)) AS max_v
        FROM cast_edge
        WHERE code_str IS NULL OR code_str <> 'not_a_number'
        GROUP BY grp
        ORDER BY grp
    """
    filtered_proj_sql = """
        SELECT id, CAST(code_str AS INTEGER) + 1 AS v
        FROM cast_edge
        WHERE code_str <> 'not_a_number' AND id < 600
        ORDER BY id
        LIMIT 100
    """
    transient_dead_throw_sql = """
        WITH td AS (
            SELECT id, grp, LOWER(code_str) AS low_code
            FROM cast_edge
        )
        SELECT grp, SUM(CAST(low_code AS INTEGER)) AS sum_v, COUNT(*) AS cnt
        FROM td
        WHERE low_code IS NULL OR low_code <> 'not_a_number'
        GROUP BY grp
        ORDER BY grp
    """
    live_throw_sql = "SELECT SUM(CAST(code_str AS INTEGER)) FROM cast_edge"
    high_sel_sql = """
        SELECT
            id,
            LOWER(SUBSTRING(label, 1, 8)) AS low_l,
            COALESCE(label, 'missing') AS coal_l,
            STRLEN(label) AS len_l
        FROM high_sel
        WHERE id < 80
        ORDER BY id
    """

    with duckdb.connect(str(src_db), config={"threads": 2}) as cpu:
        exp_filtered_cast = cpu.execute(filtered_cast_sql).fetchall()
        exp_filtered_proj = cpu.execute(filtered_proj_sql).fetchall()
        exp_transient_dead = cpu.execute(transient_dead_throw_sql).fetchall()
        exp_high_sel = cpu.execute(high_sel_sql).fetchall()
        with pytest.raises(duckdb.ConversionException):
            cpu.execute(live_throw_sql).fetchall()

    monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", str(disabled))
    with tenzza.connect(
        str(src_db),
        device=device,
        mode="gpu",
        require_native=True,
        read_only=True,
        cpu_threads=2,
    ) as gpu:
        gpu.execute(f"SET tenzza_disable_specializations={disabled}")
        # Warm columns into resident GPU store (VARCHAR_DICT_REF).
        gpu.execute("SELECT COUNT(*), COUNT(code_str) FROM cast_edge").fetchall()
        gpu.execute("SELECT COUNT(*), COUNT(label) FROM high_sel").fetchall()
        ev_before = int(tenzza.storage_stats(gpu).get("eviction_count", 0))

        # 1. Dead (filtered-out) dict entry 'not_a_number' MUST NOT throw.
        assert gpu.execute(filtered_cast_sql).fetchall() == exp_filtered_cast
        _assert_gpu_clean(gpu, ev_before, f"ds={disabled}:filtered_cast")

        assert gpu.execute(filtered_proj_sql).fetchall() == exp_filtered_proj
        _assert_gpu_clean(gpu, ev_before, f"ds={disabled}:filtered_proj")

        assert gpu.execute(transient_dead_throw_sql).fetchall() == exp_transient_dead
        _assert_gpu_clean(gpu, ev_before, f"ds={disabled}:transient_dead_throw")

        # 2. Live row containing 'not_a_number' MUST still throw ConversionException cleanly.
        with pytest.raises(duckdb.ConversionException):
            gpu.execute(live_throw_sql).fetchall()
        assert int(_read_memory_stats(gpu)["query_live_bytes"]) == 0
        assert int(tenzza.storage_stats(gpu).get("eviction_count", 0)) == ev_before

        # 3. High-selectivity filter (raw 100k > 4*64, but EffectiveObservedRows=80 <= 256)
        #    declines peeling cleanly and releases any lifted dict buffers.
        assert gpu.execute(high_sel_sql).fetchall() == exp_high_sel
        _assert_gpu_clean(gpu, ev_before, f"ds={disabled}:high_sel")
