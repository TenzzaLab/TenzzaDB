# SPDX-License-Identifier: Apache-2.0
"""Differential GPU vs live DuckDB 1.3.0 tests for generalized DATE_TRUNC / DATETRUNC (AC-4.2).

Covers every WS4B / AC-4.2 requirement:
  - DATE_TRUNC and DATETRUNC alias for 'second'/'seconds', 'minute'/'minutes',
    'hour'/'hours', 'day'/'days', 'week'/'weeks', 'month'/'months',
    'quarter'/'quarters', and 'year'/'years' (case-insensitive)
  - Projection and filter expressions
  - Unfiltered and filtered GROUP BY DATE_TRUNC(unit, ts) on BOTH full-column AND sparse-RG
  - String-composite GROUP BY str_col, DATE_TRUNC(unit, ts)
  - Explicit schema type check (DESCRIBE) AND Python return value type check:
      * 'day'/'week'/'month'/'quarter'/'year' -> DATE (datetime.date and NOT datetime.datetime for finite values)
      * 'second'/'minute'/'hour' -> TIMESTAMP (datetime.datetime for finite values)
  - Edge values: positive, pre-1970 (1969-12-31 23:59:59.999999 -> 1969-12-31),
    exact boundaries, NULL, and DuckDB TIMESTAMP 'infinity' / TIMESTAMP '-infinity'
  - mode='tqex-gpu' runs with 0 fallbacks and native_physical_children == 0
  - Truly unsupported units ('millisecond', 'microsecond', 'decade', 'century') fail closed
    cleanly to DuckDB in mode='auto' and raise an unsupported error in mode='tqex-gpu' (require_native=True)
"""

from __future__ import annotations

import ctypes
import datetime
import os
from pathlib import Path
import re
import sys
from typing import Any

import duckdb
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import tqex  # noqa: E402

def _open_pure_oracle(db_path: Path) -> duckdb.DuckDBPyConnection:
    import shutil
    oracle_path = db_path.with_name(db_path.stem + "_oracle" + db_path.suffix)
    if not oracle_path.exists():
        shutil.copy2(db_path, oracle_path)
    return duckdb.connect(str(oracle_path), read_only=True, config={"threads": "4"})



def _detect_gpu_device() -> str | None:
    raw = os.environ.get("TQEX_TEST_DUCKDB_NATIVE_DEVICE", "").strip().lower()
    if raw == "cpu":
        return None
    if raw:
        match = re.fullmatch(r"(?:cuda|rocm|hip):(\d+)", raw)
        if match:
            return f"cuda:{match.group(1)}"
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda:0"
    except Exception:
        pass
    lib_path = PROJECT_ROOT / "native" / "build" / "libtqex_libtorch.so"
    if lib_path.is_file():
        try:
            lib = ctypes.CDLL(str(lib_path))
            lib.tqex_backend_available.argtypes = [
                ctypes.c_int32,
                ctypes.c_char_p,
                ctypes.c_size_t,
            ]
            lib.tqex_backend_available.restype = ctypes.c_int32
            err = ctypes.create_string_buffer(256)
            if lib.tqex_backend_available(0, err, len(err)) == 1:
                return "cuda:0"
        except Exception:
            pass
    return None


_GPU_DEVICE = _detect_gpu_device()
pytestmark = pytest.mark.skipif(
    _GPU_DEVICE is None,
    reason="Generalized DATE_TRUNC differential suite requires a CUDA or ROCm/HIP GPU",
)


def _assert_zero_fallbacks(status: dict[str, Any], sql: str) -> None:
    assert status.get("selected_engine") == "tqex", (
        f"Expected selected_engine='tqex' on SQL: {sql}\nstatus={status!r}"
    )
    assert status.get("support_code") == "SUPPORTED", (
        f"Expected support_code='SUPPORTED' on SQL: {sql}\nstatus={status!r}"
    )
    assert status.get("cpu_fallback_executions", 0) == 0, (
        f"Unexpected CPU fallback on SQL: {sql}\nstatus={status!r}"
    )
    assert status.get("native_physical_children", 0) == 0, (
        f"Expected childless native plan (native_physical_children == 0) on SQL: {sql}\n"
        f"status={status!r}"
    )


def _assert_exact_rows_and_types(
    actual: list[tuple[Any, ...]],
    expected: list[tuple[Any, ...]],
    sql: str,
    *,
    temporal_col_idx: int | None = None,
    expect_date: bool = False,
) -> None:
    assert len(actual) == len(expected), (
        f"Row count mismatch on SQL: {sql}\nactual={actual!r}\nexpected={expected!r}"
    )
    saw_finite_temporal = False
    for r_idx, (row_a, row_e) in enumerate(zip(actual, expected)):
        assert len(row_a) == len(row_e), f"Arity mismatch at row {r_idx}: {row_a!r} vs {row_e!r}"
        for c_idx, (va, ve) in enumerate(zip(row_a, row_e)):
            assert type(va) is type(ve), (
                f"Python type mismatch at ({r_idx}, {c_idx}) on SQL: {sql}\n"
                f"actual={va!r} ({type(va).__name__}) vs expected={ve!r} ({type(ve).__name__})"
            )
            assert va == ve, (
                f"Value mismatch at ({r_idx}, {c_idx}) on SQL: {sql}\n"
                f"actual={va!r} vs expected={ve!r}"
            )
        if temporal_col_idx is not None:
            v = row_a[temporal_col_idx]
            if v is not None and not isinstance(v, str):
                saw_finite_temporal = True
                if expect_date:
                    assert isinstance(v, datetime.date) and not isinstance(v, datetime.datetime), (
                        f"Expected datetime.date (not datetime.datetime) for 'day' unit, "
                        f"got {v!r} ({type(v).__name__}) on SQL: {sql}"
                    )
                else:
                    assert isinstance(v, datetime.datetime), (
                        f"Expected datetime.datetime for sub-day unit, "
                        f"got {v!r} ({type(v).__name__}) on SQL: {sql}"
                    )
    if temporal_col_idx is not None and expected:
        has_expected_finite = any(
            row[temporal_col_idx] is not None and not isinstance(row[temporal_col_idx], str)
            for row in expected
        )
        if has_expected_finite:
            assert saw_finite_temporal


def _assert_describe_type(
    gpu_conn: Any, oracle: duckdb.DuckDBPyConnection, sql: str, col_idx: int, expected_sql_type: str
) -> None:
    desc_gpu = gpu_conn.execute(f"DESCRIBE {sql}").fetchall()
    desc_oracle = oracle.execute(f"DESCRIBE {sql}").fetchall()
    assert desc_gpu[col_idx][1] == expected_sql_type, (
        f"DESCRIBE type mismatch on GPU for SQL: {sql}\n"
        f"got {desc_gpu[col_idx][1]!r}, expected {expected_sql_type!r}"
    )
    assert desc_gpu[col_idx][1] == desc_oracle[col_idx][1], (
        f"DESCRIBE GPU vs DuckDB mismatch on SQL: {sql}: {desc_gpu!r} vs {desc_oracle!r}"
    )


@pytest.fixture(scope="module")
def date_trunc_db_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Create a checkpointed DuckDB 1.3.0 DB with edge timestamps and a multi-RG sparse table."""

    db_path = tmp_path_factory.mktemp("date_trunc_gen") / "date_trunc_generalized.duckdb"
    con = duckdb.connect(str(db_path), config={"threads": "1"})
    try:
        # 1. Edge-case table: positive, pre-1970, boundaries, NULL, +infinity, -infinity.
        con.execute(
            """
            CREATE TABLE t_edge (
                id INTEGER,
                grp VARCHAR,
                tag INTEGER,
                ts TIMESTAMP
            );
            INSERT INTO t_edge VALUES
                (1,  'alpha', 1, TIMESTAMP '1969-12-31 23:59:59.999999'),
                (2,  'alpha', 1, TIMESTAMP '1969-12-31 23:59:59.000001'),
                (3,  'alpha', 1, TIMESTAMP '1969-12-31 23:59:59.000000'),
                (4,  'alpha', 1, TIMESTAMP '1969-12-31 00:00:00.000000'),
                (5,  'alpha', 1, TIMESTAMP '1969-12-30 23:59:59.999999'),
                (6,  'beta',  2, TIMESTAMP '1950-06-15 12:34:56.789012'),
                (7,  'beta',  2, TIMESTAMP '1970-01-01 00:00:00.000000'),
                (8,  'beta',  2, TIMESTAMP '1970-01-01 00:00:00.000001'),
                (9,  'beta',  2, TIMESTAMP '1970-01-01 00:00:59.999999'),
                (10, 'gamma', 3, TIMESTAMP '2024-02-29 23:59:59.999999'),
                (11, 'gamma', 3, TIMESTAMP '2024-03-01 00:00:00.000000'),
                (12, 'gamma', 3, TIMESTAMP '2025-07-04 14:45:30.123456'),
                (13, 'gamma', 3, TIMESTAMP '2025-07-04 14:45:30.987654'),
                (14, 'delta', 4, NULL),
                (15, 'delta', 4, NULL),
                (16, 'inf',   5, TIMESTAMP 'infinity'),
                (17, 'inf',   5, TIMESTAMP 'infinity'),
                (18, 'ninf',  6, TIMESTAMP '-infinity'),
                (19, 'ninf',  6, TIMESTAMP '-infinity'),
                (20, 'alpha', 1, TIMESTAMP '1969-12-31 23:59:59.500000'),
                (21, 'beta',  2, TIMESTAMP '2025-07-04 14:45:01.000000'),
                (22, 'gamma', 3, TIMESTAMP '2025-07-04 14:12:34.567890'),
                (23, 'delta', 4, TIMESTAMP '1969-12-31 12:00:00.000001'),
                (24, 'alpha', 2, TIMESTAMP '2025-07-04 14:45:30.000000');
            """
        )

        # 2. Multi-row-group table (~650K rows across >= 5 RGs) for sparse-RG + full-column tests.
        # rg_bucket is monotonic with row order so `WHERE rg_bucket = 3` prunes ~80% of RGs.
        con.execute(
            """
            CREATE TABLE t_multi_rg (
                rg_bucket INTEGER,
                str_col VARCHAR,
                ts TIMESTAMP
            );
            INSERT INTO t_multi_rg
            SELECT
                CAST(i // 122880 AS INTEGER) AS rg_bucket,
                CASE (i % 6)
                    WHEN 0 THEN 'cat_a'
                    WHEN 1 THEN 'cat_b'
                    WHEN 2 THEN 'cat_c'
                    WHEN 3 THEN 'cat_d'
                    WHEN 4 THEN 'cat_e'
                    ELSE 'cat_f'
                END AS str_col,
                CASE
                    WHEN i % 50000 = 0 THEN NULL
                    WHEN i % 50000 = 1 THEN TIMESTAMP 'infinity'
                    WHEN i % 50000 = 2 THEN TIMESTAMP '-infinity'
                    WHEN i % 50000 = 3 THEN TIMESTAMP '1969-12-31 23:59:59.999999'
                    ELSE TIMESTAMP '1969-12-28 00:00:00'
                         + INTERVAL ((i % 200) * 3713) SECOND
                         + INTERVAL (i % 999999) MICROSECOND
                END AS ts
            FROM range(614400) t(i);
            """
        )
        con.execute("CHECKPOINT;")
    finally:
        con.close()
    return db_path


@pytest.mark.parametrize(
    "fn_name,unit,expected_sql_type,expect_date",
    [
        ("DATE_TRUNC", "second", "TIMESTAMP", False),
        ("DATETRUNC", "SECONDS", "TIMESTAMP", False),
        ("DATE_TRUNC", "minute", "TIMESTAMP", False),
        ("DATETRUNC", "Minutes", "TIMESTAMP", False),
        ("DATE_TRUNC", "hour", "TIMESTAMP", False),
        ("DATETRUNC", "HOURS", "TIMESTAMP", False),
        ("DATE_TRUNC", "day", "DATE", True),
        ("DATETRUNC", "DAYS", "DATE", True),
        ("DATE_TRUNC", "week", "DATE", True),
        ("DATETRUNC", "WEEKS", "DATE", True),
        ("DATE_TRUNC", "month", "DATE", True),
        ("DATETRUNC", "MONTHS", "DATE", True),
        ("DATE_TRUNC", "quarter", "DATE", True),
        ("DATETRUNC", "QUARTERS", "DATE", True),
        ("DATE_TRUNC", "year", "DATE", True),
        ("DATETRUNC", "YEARS", "DATE", True),
    ],
)
def test_date_trunc_projection_and_filter_gpu(
    date_trunc_db_path: Path,
    fn_name: str,
    unit: str,
    expected_sql_type: str,
    expect_date: bool,
) -> None:
    """AC-4.2(a): Projection & filter expressions for all 8 native units + aliases + edge values."""

    oracle = _open_pure_oracle(date_trunc_db_path)
    try:
        with tqex.connect(
            date_trunc_db_path,
            mode="tqex-gpu",
            device=_GPU_DEVICE,
            require_native=True,
            read_only=True,
        ) as gpu_conn:
            gpu_conn.execute("SET tqex_execution_cache=false")

            proj_sql = f"SELECT id, {fn_name}('{unit}', ts) AS dt FROM t_edge ORDER BY id"
            _assert_describe_type(gpu_conn, oracle, proj_sql, 1, expected_sql_type)
            expected = oracle.execute(proj_sql).fetchall()
            actual = gpu_conn.execute(proj_sql).fetchall()
            _assert_zero_fallbacks(gpu_conn.status(), proj_sql)
            _assert_exact_rows_and_types(
                actual, expected, proj_sql, temporal_col_idx=1, expect_date=expect_date
            )

            # Spot-check pre-1970 floor division on row 1 (1969-12-31 23:59:59.999999).
            row1_val = dict(actual)[1]
            lu = unit.lower()
            if expect_date:
                assert not isinstance(row1_val, datetime.datetime)
                if lu.startswith("day"):
                    assert row1_val == datetime.date(1969, 12, 31)
                elif lu.startswith("week"):
                    assert row1_val == datetime.date(1969, 12, 29)
                elif lu.startswith("month"):
                    assert row1_val == datetime.date(1969, 12, 1)
                elif lu.startswith("quarter"):
                    assert row1_val == datetime.date(1969, 10, 1)
                elif lu.startswith("year"):
                    assert row1_val == datetime.date(1969, 1, 1)
            elif lu.startswith("second"):
                assert row1_val == datetime.datetime(1969, 12, 31, 23, 59, 59)
            elif lu.startswith("minute"):
                assert row1_val == datetime.datetime(1969, 12, 31, 23, 59, 0)
            elif lu.startswith("hour"):
                assert row1_val == datetime.datetime(1969, 12, 31, 23, 0, 0)

            # Filter expression using DATE_TRUNC in WHERE predicate.
            if expect_date:
                filt_sql = (
                    f"SELECT id, {fn_name}('{unit}', ts) AS dt FROM t_edge "
                    f"WHERE {fn_name}('{unit}', ts) >= DATE '1970-01-01' ORDER BY id"
                )
            else:
                filt_sql = (
                    f"SELECT id, {fn_name}('{unit}', ts) AS dt FROM t_edge "
                    f"WHERE {fn_name}('{unit}', ts) >= TIMESTAMP '1970-01-01 00:00:00' ORDER BY id"
                )
            expected_f = oracle.execute(filt_sql).fetchall()
            actual_f = gpu_conn.execute(filt_sql).fetchall()
            _assert_zero_fallbacks(gpu_conn.status(), filt_sql)
            _assert_exact_rows_and_types(
                actual_f, expected_f, filt_sql, temporal_col_idx=1, expect_date=expect_date
            )
    finally:
        oracle.close()


@pytest.mark.parametrize(
    "fn_name,unit,expected_sql_type,expect_date",
    [
        ("DATE_TRUNC", "second", "TIMESTAMP", False),
        ("DATETRUNC", "seconds", "TIMESTAMP", False),
        ("DATE_TRUNC", "minute", "TIMESTAMP", False),
        ("DATETRUNC", "minutes", "TIMESTAMP", False),
        ("DATE_TRUNC", "hour", "TIMESTAMP", False),
        ("DATETRUNC", "hours", "TIMESTAMP", False),
        ("DATE_TRUNC", "day", "DATE", True),
        ("DATETRUNC", "days", "DATE", True),
        ("DATE_TRUNC", "week", "DATE", True),
        ("DATETRUNC", "weeks", "DATE", True),
        ("DATE_TRUNC", "month", "DATE", True),
        ("DATETRUNC", "months", "DATE", True),
        ("DATE_TRUNC", "quarter", "DATE", True),
        ("DATE_TRUNC", "year", "DATE", True),
    ],
)
def test_date_trunc_grouped_full_sparse_and_string_composite_gpu(
    date_trunc_db_path: Path,
    fn_name: str,
    unit: str,
    expected_sql_type: str,
    expect_date: bool,
) -> None:
    """AC-4.2(b,c): Unfiltered full-column, filtered sparse-RG, and string-composite GROUP BY."""

    oracle = _open_pure_oracle(date_trunc_db_path)
    try:
        with tqex.connect(
            date_trunc_db_path,
            mode="tqex-gpu",
            device=_GPU_DEVICE,
            require_native=True,
            read_only=True,
        ) as gpu_conn:
            gpu_conn.execute("SET tqex_execution_cache=false")

            # (b1) Unfiltered GROUP BY on edge table (exercises positive, pre-1970, NULL, +/-infinity).
            unfilt_edge_sql = (
                f"SELECT {fn_name}('{unit}', ts) AS bucket, COUNT(*) AS cnt "
                f"FROM t_edge GROUP BY 1 ORDER BY 1 ASC NULLS LAST LIMIT 100"
            )
            _assert_describe_type(gpu_conn, oracle, unfilt_edge_sql, 0, expected_sql_type)
            expected = oracle.execute(unfilt_edge_sql).fetchall()
            actual = gpu_conn.execute(unfilt_edge_sql).fetchall()
            _assert_zero_fallbacks(gpu_conn.status(), unfilt_edge_sql)
            _assert_exact_rows_and_types(
                actual, expected, unfilt_edge_sql, temporal_col_idx=0, expect_date=expect_date
            )

            # (b2) Filtered sparse-RG GROUP BY on multi-RG table (`rg_bucket = 3` prunes ~80% RGs).
            sparse_sql = (
                f"SELECT {fn_name}('{unit}', ts) AS bucket, COUNT(*) AS cnt "
                f"FROM t_multi_rg WHERE rg_bucket = 3 "
                f"GROUP BY 1 ORDER BY 1 ASC NULLS LAST LIMIT 50"
            )
            _assert_describe_type(gpu_conn, oracle, sparse_sql, 0, expected_sql_type)
            expected_sp = oracle.execute(sparse_sql).fetchall()
            actual_sp = gpu_conn.execute(sparse_sql).fetchall()
            _assert_zero_fallbacks(gpu_conn.status(), sparse_sql)
            _assert_exact_rows_and_types(
                actual_sp, expected_sp, sparse_sql, temporal_col_idx=0, expect_date=expect_date
            )

            # (b3) Unfiltered full-column GROUP BY on multi-RG table.
            full_sql = (
                f"SELECT {fn_name}('{unit}', ts) AS bucket, COUNT(*) AS cnt "
                f"FROM t_multi_rg GROUP BY 1 ORDER BY 1 ASC NULLS LAST LIMIT 50"
            )
            expected_full = oracle.execute(full_sql).fetchall()
            actual_full = gpu_conn.execute(full_sql).fetchall()
            _assert_zero_fallbacks(gpu_conn.status(), full_sql)
            _assert_exact_rows_and_types(
                actual_full, expected_full, full_sql, temporal_col_idx=0, expect_date=expect_date
            )

            # (c) String-composite GROUP BY str_col, DATE_TRUNC(unit, ts).
            # Wrap with deterministic outer ORDER BY over full grouped set or distinct top counts.
            str_comp_sql = (
                f"SELECT str_col, {fn_name}('{unit}', ts) AS bucket, COUNT(*) AS cnt "
                f"FROM t_multi_rg GROUP BY 1, 2 ORDER BY 3 DESC LIMIT 10"
            )
            _assert_describe_type(gpu_conn, oracle, str_comp_sql, 1, expected_sql_type)
            expected_sc = oracle.execute(str_comp_sql).fetchall()
            actual_sc = gpu_conn.execute(str_comp_sql).fetchall()
            _assert_zero_fallbacks(gpu_conn.status(), str_comp_sql)
            # Compare counts and exact bucket types; validate every emitted row exists in full oracle.
            assert len(actual_sc) == len(expected_sc)
            assert [r[2] for r in actual_sc] == [r[2] for r in expected_sc]
            oracle_full_map = {
                (r[0], r[1]): r[2]
                for r in oracle.execute(
                    f"SELECT str_col, {fn_name}('{unit}', ts), COUNT(*) FROM t_multi_rg GROUP BY 1, 2"
                ).fetchall()
            }
            for str_v, bucket_v, cnt_v in actual_sc:
                assert (str_v, bucket_v) in oracle_full_map, (
                    f"Unexpected composite key {(str_v, bucket_v)!r} for SQL: {str_comp_sql}"
                )
                assert oracle_full_map[(str_v, bucket_v)] == cnt_v
                if bucket_v is not None and not isinstance(bucket_v, str):
                    if expect_date:
                        assert isinstance(bucket_v, datetime.date) and not isinstance(
                            bucket_v, datetime.datetime
                        )
                    else:
                        assert isinstance(bucket_v, datetime.datetime)
    finally:
        oracle.close()


@pytest.mark.parametrize("bad_unit", ["millisecond", "microsecond", "decade", "century"])
def test_date_trunc_unsupported_units_fail_closed(
    date_trunc_db_path: Path, bad_unit: str
) -> None:
    """AC-4.2 fail-closed: unsupported units fall back cleanly in auto and error in tqex-gpu."""

    oracle = _open_pure_oracle(date_trunc_db_path)
    queries = [
        f"SELECT DATE_TRUNC('{bad_unit}', ts) FROM t_edge LIMIT 5",
        f"SELECT id, DATE_TRUNC('{bad_unit}', ts) FROM t_edge ORDER BY id",
        f"SELECT DATE_TRUNC('{bad_unit}', ts), COUNT(*) FROM t_edge GROUP BY 1 ORDER BY 1 ASC NULLS LAST LIMIT 20",
    ]
    try:
        # In mode='auto', unsupported units must fall back cleanly to DuckDB with exact parity.
        with tqex.connect(
            date_trunc_db_path,
            mode="auto",
            device=_GPU_DEVICE,
            require_native=False,
            read_only=True,
        ) as auto_conn:
            auto_conn.execute("SET tqex_execution_cache=false")
            for sql in queries:
                expected = oracle.execute(sql).fetchall()
                actual = auto_conn.execute(sql).fetchall()
                st = auto_conn.status()
                assert st.get("selected_engine") == "duckdb", (
                    f"Expected clean DuckDB fallback in mode='auto' for {sql}, got {st!r}"
                )
                _assert_exact_rows_and_types(actual, expected, sql)

        # In mode='tqex-gpu' with require_native=True, unsupported units must fail closed cleanly.
        with tqex.connect(
            date_trunc_db_path,
            mode="tqex-gpu",
            device=_GPU_DEVICE,
            require_native=True,
            read_only=True,
        ) as gpu_conn:
            gpu_conn.execute("SET tqex_execution_cache=false")
            for sql in queries:
                with pytest.raises(duckdb.Error):
                    gpu_conn.execute(sql).fetchall()
    finally:
        oracle.close()

