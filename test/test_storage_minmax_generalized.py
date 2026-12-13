# SPDX-License-Identifier: Apache-2.0
"""Differential GPU vs live DuckDB 1.3.0 tests for generalized storage_minmax (AC-4.1).

Covers every WS4A / AC-4.1 requirement on read-only checkpointed DuckDB 1.3.0 tables:
  (a) Single ungrouped MIN / MAX aggregate -> storage_minmax, native_physical_children == 0
  (b) Two aggregates on the same column -> storage_minmax, native_physical_children == 0
  (c) Four+ aggregates across 3+ distinct columns (INTEGER + DATE + TIMESTAMP, plus BIGINT
      and DECIMAL parity) -> storage_minmax, native_physical_children == 0
  (d) Empty checkpointed table -> returns (None, ...) via storage_minmax, matching DuckDB
  (e) All-NULL INTEGER (and multi-column mixed with all-NULL) -> fails closed cleanly and
      returns (None, None) matching DuckDB (never sentinel (2147483647, -2147483648))
  (f) Nullable columns with mixed NULLs and finite values -> storage_minmax exact values
  (g) DOUBLE / FLOAT columns with NaN-only, +inf-only, -inf-only, mixed finite + NaN + +-inf,
      all-NULL DOUBLE, and finite-only DOUBLE -> fails closed cleanly on non-finite/all-NULL
      and matches DuckDB 1.3.0 bit-for-bit (math.isnan / signed math.isinf)
  (h) VARCHAR column MIN / MAX -> fails closed cleanly (no crash/garbage) matching DuckDB
  (+) Pushed WHERE filter and mixed non-MIN/MAX aggregates -> fail closed out of storage_minmax
"""

from __future__ import annotations

import ctypes
import math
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
    """Detect an available CUDA or ROCm/HIP GPU device, honoring CPU-only overrides."""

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
    reason="Generalized storage_minmax differential suite requires a CUDA or ROCm/HIP GPU",
)


def _values_exact_equal(actual: Any, expected: Any) -> bool:
    """Bit-accurate scalar equality handling NULL, NaN, and signed +-inf."""

    if actual is None or expected is None:
        return actual is None and expected is None
    if isinstance(actual, float) and isinstance(expected, float):
        if math.isnan(actual) and math.isnan(expected):
            return True
        if math.isinf(actual) or math.isinf(expected):
            return math.isinf(actual) and math.isinf(expected) and actual == expected
        return actual == expected
    return actual == expected


def _rows_exact_equal(
    actual: list[tuple[Any, ...]],
    expected: list[tuple[Any, ...]],
) -> bool:
    if len(actual) != len(expected):
        return False
    for row_a, row_e in zip(actual, expected):
        if len(row_a) != len(row_e):
            return False
        if not all(_values_exact_equal(a, e) for a, e in zip(row_a, row_e)):
            return False
    return True


def _run_differential(
    gpu_conn: Any,
    oracle_conn: duckdb.DuckDBPyConnection,
    sql: str,
    *,
    expect_storage_minmax: bool | None = None,
) -> tuple[list[tuple[Any, ...]], list[tuple[Any, ...]], dict[str, Any]]:
    expected = oracle_conn.execute(sql).fetchall()
    actual = gpu_conn.execute(sql).fetchall()
    status = gpu_conn.status()

    assert _rows_exact_equal(actual, expected), (
        f"DuckDB 1.3.0 parity mismatch on SQL: {sql}\n"
        f"actual={actual!r}\nexpected={expected!r}\n"
        f"operator_family={status.get('operator_family')!r}, "
        f"kernel_tier={status.get('kernel_tier')!r}"
    )

    if expect_storage_minmax is True:
        assert status["operator_family"] == "storage_minmax", (
            f"Expected operator_family='storage_minmax', got {status['operator_family']!r} "
            f"(kernel_tier={status['kernel_tier']!r}, support={status.get('support_code')!r}: "
            f"{status.get('support_message')!r}) on SQL: {sql}"
        )
        assert status["native_physical_children"] == 0, (
            f"Expected native_physical_children == 0, got "
            f"{status['native_physical_children']} on SQL: {sql}"
        )
        assert status["cpu_fallback_executions"] == 0, (
            f"Expected cpu_fallback_executions == 0, got "
            f"{status['cpu_fallback_executions']} on SQL: {sql}"
        )
    elif expect_storage_minmax is False:
        assert status["operator_family"] != "storage_minmax", (
            f"Expected storage_minmax to fail closed, but got "
            f"operator_family='storage_minmax' on SQL: {sql}"
        )

    return actual, expected, status


@pytest.fixture(scope="module")
def minmax_db_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Create one deterministic checkpointed DuckDB 1.3.0 database for all AC-4.1 cases."""

    db_path = tmp_path_factory.mktemp("storage_minmax") / "minmax_generalized.duckdb"
    con = duckdb.connect(str(db_path), config={"threads": "4"})
    try:
        # Multi-column non-null table (INTEGER, DATE, TIMESTAMP, BIGINT, DECIMAL(18, 2)).
        con.execute(
            """
            CREATE TABLE t_basic (
                a INTEGER,
                b DATE,
                c TIMESTAMP,
                d_i64 BIGINT,
                dec_col DECIMAL(18, 2)
            );
            INSERT INTO t_basic
            SELECT
                CAST((i * 37) % 1001 - 500 AS INTEGER) AS a,
                DATE '2020-01-01' + CAST(i % 730 AS INTEGER) AS b,
                TIMESTAMP '2020-01-01 00:00:00' + INTERVAL (i * 13) SECOND AS c,
                CAST(i * 100000 - 250000000 AS BIGINT) AS d_i64,
                CAST(((i % 2001) - 1000) AS DECIMAL(18, 2)) / 100 AS dec_col
            FROM range(5000) t(i);
            """
        )

        # (d) Empty checkpointed table.
        con.execute(
            """
            CREATE TABLE t_empty (
                a INTEGER,
                b DATE,
                c TIMESTAMP
            );
            """
        )

        # (e) All-NULL INTEGER / BIGINT / DATE / TIMESTAMP plus a non-null companion column.
        con.execute(
            """
            CREATE TABLE t_allnull (
                a INTEGER,
                b BIGINT,
                d DATE,
                ts TIMESTAMP,
                nonnull_col INTEGER
            );
            INSERT INTO t_allnull
            SELECT
                CAST(NULL AS INTEGER),
                CAST(NULL AS BIGINT),
                CAST(NULL AS DATE),
                CAST(NULL AS TIMESTAMP),
                CAST(10 + i AS INTEGER)
            FROM range(256) t(i);
            """
        )

        # (f) Nullable columns with mixed NULLs and finite values.
        con.execute(
            """
            CREATE TABLE t_nullable (
                a INTEGER,
                b DATE,
                c TIMESTAMP
            );
            INSERT INTO t_nullable
            SELECT
                CASE WHEN i % 3 = 0 THEN NULL ELSE CAST(i - 200 AS INTEGER) END AS a,
                CASE WHEN i % 4 = 0 THEN NULL ELSE DATE '2021-06-01' + CAST(i % 365 AS INTEGER) END AS b,
                CASE WHEN i % 5 = 0 THEN NULL ELSE TIMESTAMP '2022-01-01 00:00:00' + INTERVAL (i * 7) SECOND END AS c
            FROM range(1000) t(i);
            """
        )

        # (g) DOUBLE & FLOAT special-value tables.
        con.execute(
            """
            CREATE TABLE t_dbl_nan_only (d DOUBLE);
            INSERT INTO t_dbl_nan_only VALUES
                ('nan'::DOUBLE), ('nan'::DOUBLE), ('nan'::DOUBLE);

            CREATE TABLE t_dbl_pinf_only (d DOUBLE);
            INSERT INTO t_dbl_pinf_only VALUES
                ('inf'::DOUBLE), ('inf'::DOUBLE), ('inf'::DOUBLE);

            CREATE TABLE t_dbl_ninf_only (d DOUBLE);
            INSERT INTO t_dbl_ninf_only VALUES
                ('-inf'::DOUBLE), ('-inf'::DOUBLE), ('-inf'::DOUBLE);

            CREATE TABLE t_dbl_mixed_all (d DOUBLE);
            INSERT INTO t_dbl_mixed_all VALUES
                (1.5), (-2.5), ('nan'::DOUBLE), ('inf'::DOUBLE), ('-inf'::DOUBLE), (NULL), (0.0);

            CREATE TABLE t_dbl_mixed_nan (d DOUBLE);
            INSERT INTO t_dbl_mixed_nan VALUES
                (1.5), (-2.5), ('nan'::DOUBLE), (NULL), (42.0);

            CREATE TABLE t_dbl_mixed_inf (d DOUBLE);
            INSERT INTO t_dbl_mixed_inf VALUES
                (1.5), (-2.5), ('inf'::DOUBLE), ('-inf'::DOUBLE), (NULL);

            CREATE TABLE t_dbl_allnull (d DOUBLE);
            INSERT INTO t_dbl_allnull VALUES
                (NULL), (NULL), (NULL);

            CREATE TABLE t_dbl_finite (d DOUBLE);
            INSERT INTO t_dbl_finite VALUES
                (-100.5), (0.0), (42.25), (NULL), (999.125);

            CREATE TABLE t_flt_nan_inf (d FLOAT);
            INSERT INTO t_flt_nan_inf VALUES
                (-3.5::FLOAT), (7.25::FLOAT), ('nan'::FLOAT), ('inf'::FLOAT), ('-inf'::FLOAT), (NULL);
            """
        )

        # (h) VARCHAR table (ASCII, empty string, NULL, UTF-8).
        con.execute(
            """
            CREATE TABLE t_varchar (s VARCHAR);
            INSERT INTO t_varchar VALUES
                ('banana'), ('apple'), ('cherry'), (''), (NULL), ('caf\u00e9'), ('zebra');
            """
        )

        con.execute("CHECKPOINT;")
    finally:
        con.close()
    return db_path


@pytest.mark.parametrize("mode", ["tqex-gpu", "auto"])
def test_storage_minmax_single_and_multi_column(minmax_db_path: Path, mode: str) -> None:
    """AC-4.1 (a), (b), (c), (f): 1..N ungrouped MIN/MAX across 1..N columns (non-null & nullable)."""

    oracle = _open_pure_oracle(minmax_db_path)
    try:
        with tqex.connect(
            minmax_db_path,
            mode=mode,
            device=_GPU_DEVICE,
            require_native=(mode == "tqex-gpu"),
            read_only=True,
        ) as gpu_conn:
            gpu_conn.execute("SET tqex_execution_cache=false")

            queries = [
                # (a) Single aggregate
                "SELECT MIN(a) FROM t_basic",
                "SELECT MAX(b) FROM t_basic",
                "SELECT MIN(c) FROM t_basic",
                "SELECT MAX(a) FROM t_basic",
                # (b) Two aggregates on the same column
                "SELECT MIN(a), MAX(a) FROM t_basic",
                "SELECT MAX(b), MIN(b) FROM t_basic",
                "SELECT MIN(c), MAX(c) FROM t_basic",
                # (c) 4+ aggregates across 3+ columns (int + date + timestamp [+ bigint])
                "SELECT MIN(a), MAX(b), MIN(c), MAX(a) FROM t_basic",
                "SELECT MIN(a), MAX(b), MIN(c), MAX(a), MIN(d_i64), MAX(d_i64) FROM t_basic",
                "SELECT MIN(a), MIN(a), MAX(c), MAX(c) FROM t_basic",
                # (f) Nullable columns with mixed NULLs and finite values
                "SELECT MIN(a) FROM t_nullable",
                "SELECT MIN(a), MAX(a) FROM t_nullable",
                "SELECT MIN(a), MAX(b), MIN(c), MAX(a) FROM t_nullable",
            ]
            for sql in queries:
                _run_differential(gpu_conn, oracle, sql, expect_storage_minmax=True)
    finally:
        oracle.close()


def test_storage_minmax_decimal_parity(minmax_db_path: Path) -> None:
    """AC-4.1 (c) companion: DECIMAL ungrouped MIN/MAX matches DuckDB 1.3.0 exactly."""

    oracle = _open_pure_oracle(minmax_db_path)
    try:
        with tqex.connect(
            minmax_db_path,
            mode="auto",
            device=_GPU_DEVICE,
            read_only=True,
        ) as gpu_conn:
            gpu_conn.execute("SET tqex_execution_cache=false")
            for sql in (
                "SELECT MIN(dec_col), MAX(dec_col) FROM t_basic",
                "SELECT MIN(a), MAX(b), MIN(dec_col), MAX(a) FROM t_basic",
            ):
                _run_differential(gpu_conn, oracle, sql, expect_storage_minmax=None)
    finally:
        oracle.close()


@pytest.mark.parametrize("mode", ["tqex-gpu", "auto"])
def test_storage_minmax_empty_checkpointed_table(minmax_db_path: Path, mode: str) -> None:
    """AC-4.1 (d): Empty checkpointed table returns (None, ...) via storage_minmax."""

    oracle = _open_pure_oracle(minmax_db_path)
    try:
        with tqex.connect(
            minmax_db_path,
            mode=mode,
            device=_GPU_DEVICE,
            require_native=(mode == "tqex-gpu"),
            read_only=True,
        ) as gpu_conn:
            gpu_conn.execute("SET tqex_execution_cache=false")

            cases = [
                ("SELECT MIN(a) FROM t_empty", (None,)),
                ("SELECT MIN(a), MAX(a) FROM t_empty", (None, None)),
                ("SELECT MIN(a), MAX(b), MIN(c), MAX(a) FROM t_empty", (None, None, None, None)),
            ]
            for sql, expected_tuple in cases:
                actual, _, _ = _run_differential(
                    gpu_conn, oracle, sql, expect_storage_minmax=True
                )
                assert actual == [expected_tuple], f"Expected {[expected_tuple]!r}, got {actual!r}"
    finally:
        oracle.close()


@pytest.mark.parametrize("mode", ["tqex-gpu", "auto"])
def test_storage_minmax_all_null_integer_fails_closed(minmax_db_path: Path, mode: str) -> None:
    """AC-4.1 (e): All-NULL INTEGER fails closed cleanly and returns (None, None), never sentinel."""

    oracle = _open_pure_oracle(minmax_db_path)
    try:
        with tqex.connect(
            minmax_db_path,
            mode=mode,
            device=_GPU_DEVICE,
            require_native=(mode == "tqex-gpu"),
            read_only=True,
        ) as gpu_conn:
            gpu_conn.execute("SET tqex_execution_cache=false")

            actual, _, _ = _run_differential(
                gpu_conn,
                oracle,
                "SELECT MIN(a), MAX(a) FROM t_allnull",
                expect_storage_minmax=False,
            )
            assert actual == [(None, None)], (
                f"All-NULL INTEGER leaked sentinel values instead of (None, None): {actual!r}"
            )
            for sql in (
                "SELECT MIN(a) FROM t_allnull",
                "SELECT MAX(a) FROM t_allnull",
            ):
                single, _, _ = _run_differential(
                    gpu_conn, oracle, sql, expect_storage_minmax=False
                )
                assert single == [(None,)], f"Unexpected all-NULL result on {sql}: {single!r}"
    finally:
        oracle.close()


def test_storage_minmax_all_null_multicolumn_fails_closed(minmax_db_path: Path) -> None:
    """AC-4.1 (e) multi-column: mix of non-null and all-NULL columns fails closed cleanly."""

    oracle = _open_pure_oracle(minmax_db_path)
    try:
        with tqex.connect(
            minmax_db_path,
            mode="auto",
            device=_GPU_DEVICE,
            read_only=True,
        ) as gpu_conn:
            gpu_conn.execute("SET tqex_execution_cache=false")
            actual, _, _ = _run_differential(
                gpu_conn,
                oracle,
                "SELECT MIN(nonnull_col), MAX(a), MIN(b), MAX(d), MIN(ts) FROM t_allnull",
                expect_storage_minmax=False,
            )
            assert actual == [(10, None, None, None, None)], f"Unexpected result: {actual!r}"
    finally:
        oracle.close()


def test_storage_minmax_double_nan_inf_fails_closed(minmax_db_path: Path) -> None:
    """AC-4.1 (g): DOUBLE/FLOAT NaN-only, +inf-only, -inf-only, mixed, and all-NULL fail closed."""

    oracle = _open_pure_oracle(minmax_db_path)
    try:
        with tqex.connect(
            minmax_db_path,
            mode="auto",
            device=_GPU_DEVICE,
            read_only=True,
        ) as gpu_conn:
            gpu_conn.execute("SET tqex_execution_cache=false")

            fail_closed_tables = (
                "t_dbl_nan_only",
                "t_dbl_pinf_only",
                "t_dbl_ninf_only",
                "t_dbl_mixed_all",
                "t_dbl_mixed_nan",
                "t_dbl_mixed_inf",
                "t_dbl_allnull",
                "t_flt_nan_inf",
            )
            for table in fail_closed_tables:
                for sql in (
                    f"SELECT MIN(d), MAX(d) FROM {table}",
                    f"SELECT MIN(d) FROM {table}",
                    f"SELECT MAX(d) FROM {table}",
                ):
                    _run_differential(gpu_conn, oracle, sql, expect_storage_minmax=False)

            # Sanity-check explicit DuckDB 1.3.0 NaN / +-inf bit expectations.
            nan_res = gpu_conn.execute("SELECT MIN(d), MAX(d) FROM t_dbl_nan_only").fetchone()
            assert math.isnan(nan_res[0]) and math.isnan(nan_res[1]), f"Got {nan_res!r}"

            pinf_res = gpu_conn.execute("SELECT MIN(d), MAX(d) FROM t_dbl_pinf_only").fetchone()
            assert math.isinf(pinf_res[0]) and pinf_res[0] > 0
            assert math.isinf(pinf_res[1]) and pinf_res[1] > 0

            ninf_res = gpu_conn.execute("SELECT MIN(d), MAX(d) FROM t_dbl_ninf_only").fetchone()
            assert math.isinf(ninf_res[0]) and ninf_res[0] < 0
            assert math.isinf(ninf_res[1]) and ninf_res[1] < 0

            mix_res = gpu_conn.execute("SELECT MIN(d), MAX(d) FROM t_dbl_mixed_all").fetchone()
            assert math.isinf(mix_res[0]) and mix_res[0] < 0
            assert math.isnan(mix_res[1])

            # Finite-only DOUBLE with NULLs must also match DuckDB 1.3.0 exactly.
            _run_differential(
                gpu_conn,
                oracle,
                "SELECT MIN(d), MAX(d) FROM t_dbl_finite",
                expect_storage_minmax=None,
            )
    finally:
        oracle.close()


def test_storage_minmax_varchar_fails_closed(minmax_db_path: Path) -> None:
    """AC-4.1 (h): VARCHAR MIN/MAX rejects STRING_STATS cleanly and matches DuckDB 1.3.0."""

    oracle = _open_pure_oracle(minmax_db_path)
    try:
        with tqex.connect(
            minmax_db_path,
            mode="auto",
            device=_GPU_DEVICE,
            read_only=True,
        ) as gpu_conn:
            gpu_conn.execute("SET tqex_execution_cache=false")

            for sql in (
                "SELECT MIN(s), MAX(s) FROM t_varchar",
                "SELECT MIN(s) FROM t_varchar",
                "SELECT MAX(s) FROM t_varchar",
            ):
                _run_differential(gpu_conn, oracle, sql, expect_storage_minmax=False)
    finally:
        oracle.close()


def test_storage_minmax_rejects_filters_and_non_minmax_aggregates(minmax_db_path: Path) -> None:
    """Spec WS4A guard #5: pushed WHERE filters and non-MIN/MAX aggregates fail closed."""

    oracle = _open_pure_oracle(minmax_db_path)
    try:
        with tqex.connect(
            minmax_db_path,
            mode="auto",
            device=_GPU_DEVICE,
            read_only=True,
        ) as gpu_conn:
            gpu_conn.execute("SET tqex_execution_cache=false")

            for sql in (
                "SELECT MIN(a), MAX(a) FROM t_basic WHERE a > 0",
                "SELECT MIN(a), MAX(b) FROM t_basic WHERE a BETWEEN -10 AND 10",
                "SELECT MIN(a), MAX(a), COUNT(a), SUM(a) FROM t_basic",
            ):
                _run_differential(gpu_conn, oracle, sql, expect_storage_minmax=False)
    finally:
        oracle.close()
