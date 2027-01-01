# SPDX-License-Identifier: Apache-2.0
"""End-to-end GPU vs DuckDB 1.3.0 CPU parity tests for OP3 Join Core & Null-Free Gather polish:
  1. Edge / sentinel key values (0, INT64_MIN, INT64_MAX, UINT64_MAX, -0.0/+0.0, NaN, +/-Inf, NULL)
     across inline-key J1, J2, J3, single-pass J6, and contiguous arena-pooled J7 range joins
     in BOTH DS=0 and DS=1 (`SET tenzza_disable_specializations = false/true`).
  2. Algebraic `<>` reduction in `ExecuteSemiAntiMarkExtremalRewrite` for SEMI / ANTI / RIGHT_SEMI /
     RIGHT_ANTI covering all 3 group regimes:
       - all `min_v == max_v` (single `probe.v <> min_v`),
       - all `min_v != max_v` (pure equi + non-null `probe.v`, incl. NULL `probe.v` in ANTI),
       - mixed groups (multi-value pure equi UNION single-value `<>`),
     across INT32, BIGINT, DOUBLE (-0.0/+0.0/NaN), DECIMAL(30,4), and VARCHAR, plus filtered probes.
  3. Large J3 multi-match (1:1, 1:4, 1:10) and range joins with exact DuckDB parity.
"""

from __future__ import annotations

from decimal import Decimal
import math
import os
from pathlib import Path
import shutil
import sys
from typing import Any

import duckdb
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for _entry in (str(PROJECT_ROOT / "python"), str(PROJECT_ROOT)):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

import tenzza  # noqa: E402
from verification.core.gpu_probe import detect_gpu_device  # noqa: E402
from verification.core.oracle import read_status  # noqa: E402


def _require_gpu() -> str:
    dev = detect_gpu_device()
    if dev is None:
        pytest.skip("OP3 join core polish E2E parity tests require a GPU")
    return dev


def _cell_equal(a: Any, b: Any, rel_tol: float = 1e-6, abs_tol: float = 1e-6) -> bool:
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if isinstance(a, Decimal) and isinstance(b, Decimal):
        return a == b
    if isinstance(a, int) and isinstance(b, int):
        return a == b
    if isinstance(a, (int, float, Decimal)) and isinstance(b, (int, float, Decimal)):
        fa, fb = float(a), float(b)
        if math.isnan(fa) or math.isnan(fb):
            return math.isnan(fa) and math.isnan(fb)
        if math.isinf(fa) or math.isinf(fb):
            return fa == fb
        return math.isclose(fa, fb, rel_tol=rel_tol, abs_tol=abs_tol)
    return a == b


def _assert_gpu_parity(
    gpu_con: Any,
    cpu_con: duckdb.DuckDBPyConnection,
    sql: str,
    *,
    label: str,
) -> None:
    actual = gpu_con.execute(sql).fetchall()
    st = read_status(gpu_con)
    assert st["selected_engine"] == "tenzza", f"[{label}] engine={st!r} sql={sql}"
    assert st["support_code"] == "SUPPORTED", f"[{label}] support={st!r}"
    assert int(st["cpu_fallback_executions"]) == 0, f"[{label}] fallback={st!r}"
    expected = cpu_con.execute(sql).fetchall()
    assert len(actual) == len(expected), (
        f"[{label}] row count mismatch: actual={len(actual)} expected={len(expected)}\n"
        f"  actual[:5]={actual[:5]!r}\n  expected[:5]={expected[:5]!r}"
    )
    for r_i, (ra, re_row) in enumerate(zip(actual, expected)):
        for c_i, (va, ve) in enumerate(zip(ra, re_row)):
            assert _cell_equal(va, ve), f"[{label}] row {r_i} col {c_i}: {ra!r} != {re_row!r}"


def _open_pair(db_path: Path, device: str):
    cpu_copy = db_path.with_suffix(".cpu.duckdb")
    shutil.copy2(db_path, cpu_copy)
    g = tenzza.connect(str(db_path), device=device)
    c = duckdb.connect(str(cpu_copy), config={"threads": 2})
    return g, c


@pytest.mark.parametrize("disable_spec", [False, True])
def test_edge_sentinel_keys_across_j1_j3_j6_j7(tmp_path: Path, disable_spec: bool) -> None:
    dev = _require_gpu()
    db_path = tmp_path / f"edge_keys_ds{int(disable_spec)}.duckdb"
    init = duckdb.connect(str(db_path), config={"threads": 2})
    init.execute(
        """
        CREATE TABLE b_i64(k BIGINT, v BIGINT);
        INSERT INTO b_i64 VALUES
            (0, 10), (0, 20), (-1, 30),
            (-9223372036854775808, 40), (9223372036854775807, 50),
            (NULL, 60), (7, 70), (7, 71), (7, 72), (7, 73), (7, 74);

        CREATE TABLE p_i64(id INT, k BIGINT, v BIGINT);
        INSERT INTO p_i64 VALUES
            (1, 0, 15), (2, -9223372036854775808, 45),
            (3, 9223372036854775807, 55), (4, -1, 25),
            (5, NULL, 99), (6, 7, 72), (7, 999, 1);

        CREATE TABLE b_u64(k UBIGINT, v INT);
        INSERT INTO b_u64 VALUES
            (0, 1), (0, 2), (18446744073709551615, 3), (9223372036854775808, 4), (NULL, 5);
        CREATE TABLE p_u64(id INT, k UBIGINT);
        INSERT INTO p_u64 VALUES
            (1, 0), (2, 18446744073709551615), (3, 9223372036854775808), (4, 123), (5, NULL);

        CREATE TABLE b_f64(k DOUBLE, v INT);
        INSERT INTO b_f64 VALUES
            (0.0, 1), (-0.0, 2), ('nan'::DOUBLE, 3), ('inf'::DOUBLE, 4),
            ('-inf'::DOUBLE, 5), (1.5, 6), (NULL, 7);
        CREATE TABLE p_f64(id INT, k DOUBLE);
        INSERT INTO p_f64 VALUES
            (1, -0.0), (2, 0.0), (3, 'nan'::DOUBLE), (4, 'inf'::DOUBLE),
            (5, '-inf'::DOUBLE), (6, 1.5), (7, 9.9), (8, NULL);
        """
    )
    init.close()

    g, c = _open_pair(db_path, dev)
    try:
        g.execute(f"SET tenzza_disable_specializations = {'true' if disable_spec else 'false'}")
        queries = [
            # Equi joins on I64, U64, F64 edge/sentinel keys (hits J1/J2 inline key & zero side-slot)
            "SELECT p.id, b.v FROM p_i64 p JOIN b_i64 b ON p.k = b.k ORDER BY p.id, b.v",
            "SELECT p.id, b.v FROM p_i64 p LEFT JOIN b_i64 b ON p.k = b.k ORDER BY p.id, b.v NULLS LAST",
            "SELECT p.id FROM p_i64 p WHERE EXISTS (SELECT 1 FROM b_i64 b WHERE b.k = p.k) ORDER BY p.id",
            "SELECT p.id FROM p_i64 p WHERE NOT EXISTS (SELECT 1 FROM b_i64 b WHERE b.k = p.k) ORDER BY p.id",
            "SELECT p.id, b.v FROM p_u64 p JOIN b_u64 b ON p.k = b.k ORDER BY p.id, b.v",
            "SELECT p.id, b.v FROM p_u64 p FULL JOIN b_u64 b ON p.k = b.k ORDER BY p.id NULLS LAST, b.v NULLS LAST",
            "SELECT p.id, b.v FROM p_f64 p JOIN b_f64 b ON p.k = b.k ORDER BY p.id, b.v",
            "SELECT p.id FROM p_f64 p WHERE EXISTS (SELECT 1 FROM b_f64 b WHERE b.k = p.k) ORDER BY p.id",
            "SELECT p.id FROM p_f64 p WHERE NOT EXISTS (SELECT 1 FROM b_f64 b WHERE b.k = p.k) ORDER BY p.id",
            # Equi + residual (hits J6 single-pass / core residual)
            "SELECT p.id, b.v FROM p_i64 p JOIN b_i64 b ON p.k = b.k AND b.v < p.v ORDER BY p.id, b.v",
            # Range join (hits J7 contiguous sorted keys + ArenaPool)
            "SELECT p.id, b.v FROM p_i64 p JOIN b_i64 b ON p.k = b.k AND p.v >= b.v ORDER BY p.id, b.v",
            "SELECT p.id, b.v FROM p_f64 p JOIN b_f64 b ON p.k <= b.k ORDER BY p.id, b.v",
        ]
        for idx, sql in enumerate(queries):
            _assert_gpu_parity(g, c, sql, label=f"edge_ds{int(disable_spec)}_q{idx}")

        # Force J3 explicitly on the edge tables to exercise J3 inline-key mode 2 on SQL path
        prev_fv = os.environ.get("TENZZA_FORCE_VARIANT")
        os.environ["TENZZA_FORCE_VARIANT"] = "join.j3_radix_partitioned"
        try:
            for idx, sql in enumerate(queries[:9]):
                _assert_gpu_parity(g, c, sql, label=f"edge_j3_ds{int(disable_spec)}_q{idx}")
        finally:
            if prev_fv is None:
                os.environ.pop("TENZZA_FORCE_VARIANT", None)
            else:
                os.environ["TENZZA_FORCE_VARIANT"] = prev_fv
    finally:
        g.close()
        c.close()


@pytest.mark.parametrize("disable_spec", [False, True])
def test_neq_algebraic_reduction_all_three_regimes(tmp_path: Path, disable_spec: bool) -> None:
    dev = _require_gpu()
    db_path = tmp_path / f"neq_reduction_ds{int(disable_spec)}.duckdb"
    init = duckdb.connect(str(db_path), config={"threads": 2})
    # Build table with > 1024 rows to ensure residual extremal rewrite activates cleanly across:
    #   - t_all_same: every group has min_v == max_v (all identical v within each k)
    #   - t_all_diff: every group has min_v != max_v (multiple distinct v per k)
    #   - t_mixed:    even k have min_v != max_v, odd k have min_v == max_v
    init.execute(
        """
        CREATE TABLE p_tbl AS
        SELECT
            i::INT AS pid,
            (i % 40)::INT AS k,
            CASE WHEN i % 11 = 0 THEN NULL ELSE (i % 5)::INT END AS v_i32,
            CASE WHEN i % 13 = 0 THEN NULL
                 WHEN i % 17 = 0 THEN 'nan'::DOUBLE
                 WHEN i % 7 = 0 THEN -0.0::DOUBLE
                 ELSE (i % 4)::DOUBLE END AS v_f64,
            CASE WHEN i % 9 = 0 THEN NULL ELSE ((i % 5)::DECIMAL(30, 4) * 100000000000.1234) END AS v_dec,
            CASE WHEN i % 10 = 0 THEN NULL ELSE 'val_' || (i % 5)::VARCHAR END AS v_str
        FROM range(0, 600) t(i);

        CREATE TABLE b_all_same AS
        SELECT
            (i % 30)::INT AS k,
            CASE WHEN (i % 30) = 29 OR ((i % 30) = 1 AND i % 4 = 0) THEN NULL
                 ELSE ((i % 30) % 5)::INT END AS v_i32,
            CASE WHEN (i % 30) = 29 OR ((i % 30) = 1 AND i % 4 = 0) THEN NULL
                 WHEN (i % 30) = 0 THEN 'nan'::DOUBLE
                 WHEN (i % 30) = 2 THEN 0.0::DOUBLE
                 ELSE ((i % 30) % 4)::DOUBLE END AS v_f64,
            CASE WHEN (i % 30) = 29 OR ((i % 30) = 1 AND i % 4 = 0) THEN NULL
                 ELSE (((i % 30) % 5)::DECIMAL(30, 4) * 100000000000.1234) END AS v_dec,
            CASE WHEN (i % 30) = 29 OR ((i % 30) = 1 AND i % 4 = 0) THEN NULL
                 ELSE 'val_' || ((i % 30) % 5)::VARCHAR END AS v_str
        FROM range(0, 4096) t(i);

        CREATE TABLE b_all_diff AS
        SELECT
            (i % 30)::INT AS k,
            CASE WHEN (i % 30) = 29 OR ((i % 30) = 1 AND i % 5 = 0) THEN NULL
                 ELSE (i % 5)::INT END AS v_i32,
            CASE WHEN (i % 30) = 29 OR ((i % 30) = 1 AND i % 5 = 0) THEN NULL
                 WHEN i % 2 = 0 THEN 0.0::DOUBLE ELSE 'nan'::DOUBLE END AS v_f64,
            CASE WHEN (i % 30) = 29 OR ((i % 30) = 1 AND i % 5 = 0) THEN NULL
                 ELSE ((i % 5)::DECIMAL(30, 4) * 100000000000.1234) END AS v_dec,
            CASE WHEN (i % 30) = 29 OR ((i % 30) = 1 AND i % 5 = 0) THEN NULL
                 ELSE 'val_' || (i % 5)::VARCHAR END AS v_str
        FROM range(0, 4096) t(i);

        CREATE TABLE b_mixed AS
        SELECT
            (i % 30)::INT AS k,
            CASE WHEN (i % 30) = 29 OR ((i % 30) IN (1, 2) AND i % 4 = 0) THEN NULL
                 WHEN (i % 30) % 2 = 0 THEN (i % 5)::INT
                 ELSE ((i % 30) % 5)::INT END AS v_i32,
            CASE WHEN (i % 30) = 29 OR ((i % 30) IN (1, 2) AND i % 4 = 0) THEN NULL
                 WHEN (i % 30) % 2 = 0 THEN (i % 4)::DOUBLE
                 WHEN (i % 30) = 1 THEN 'nan'::DOUBLE
                 ELSE 0.0::DOUBLE END AS v_f64,
            CASE WHEN (i % 30) = 29 OR ((i % 30) IN (1, 2) AND i % 4 = 0) THEN NULL
                 WHEN (i % 30) % 2 = 0 THEN ((i % 5)::DECIMAL(30, 4) * 100000000000.1234)
                 ELSE (((i % 30) % 5)::DECIMAL(30, 4) * 100000000000.1234) END AS v_dec,
            CASE WHEN (i % 30) = 29 OR ((i % 30) IN (1, 2) AND i % 4 = 0) THEN NULL
                 WHEN (i % 30) % 2 = 0 THEN 'val_' || (i % 5)::VARCHAR
                 ELSE 'val_' || ((i % 30) % 5)::VARCHAR END AS v_str
        FROM range(0, 4096) t(i);
        """
    )
    init.close()

    g, c = _open_pair(db_path, dev)
    try:
        # DuckDB 1.3.0 CPU has an upstream bug in flipped RIGHT_SEMI hash join on DOUBLE <> with NaN;
        # disabling build_side_probe_side on the CPU oracle only produces exact mathematical SEMI/ANTI
        # ground truth while GPU executes the full default (including flipped RIGHT_SEMI/RIGHT_ANTI) plan.
        c.execute("PRAGMA disabled_optimizers='build_side_probe_side'")
        g.execute(f"SET tenzza_disable_specializations = {'true' if disable_spec else 'false'}")
        for btbl in ("b_all_same", "b_all_diff", "b_mixed"):
            for col in ("v_i32", "v_f64", "v_dec", "v_str"):
                sql_semi = (
                    f"SELECT p.pid FROM p_tbl p WHERE EXISTS ("
                    f"SELECT 1 FROM {btbl} b WHERE b.k = p.k AND p.{col} <> b.{col}) ORDER BY p.pid"
                )
                sql_anti = (
                    f"SELECT p.pid FROM p_tbl p WHERE NOT EXISTS ("
                    f"SELECT 1 FROM {btbl} b WHERE b.k = p.k AND p.{col} <> b.{col}) ORDER BY p.pid"
                )
                _assert_gpu_parity(g, c, sql_semi, label=f"neq_semi_{btbl}_{col}_ds{int(disable_spec)}")
                _assert_gpu_parity(g, c, sql_anti, label=f"neq_anti_{btbl}_{col}_ds{int(disable_spec)}")

        # MARK (NOT IN / IN with build-side NULLs and probe-side NULLs) across all 3 regimes
        for btbl in ("b_all_same", "b_all_diff", "b_mixed"):
            sql_mark_notin = (
                f"SELECT p.pid, p.v_i32 NOT IN ("
                f"SELECT b.v_i32 FROM {btbl} b WHERE b.k = p.k) AS m "
                f"FROM p_tbl p ORDER BY p.pid"
            )
            sql_mark_neq_any = (
                f"SELECT p.pid, p.v_i32 <> ANY ("
                f"SELECT b.v_i32 FROM {btbl} b WHERE b.k = p.k) AS m "
                f"FROM p_tbl p ORDER BY p.pid"
            )
            _assert_gpu_parity(g, c, sql_mark_notin, label=f"mark_notin_{btbl}_ds{int(disable_spec)}")
            _assert_gpu_parity(g, c, sql_mark_neq_any, label=f"mark_neq_any_{btbl}_ds{int(disable_spec)}")

        # Filtered probe + <> reduction
        sql_flt = (
            "SELECT p.pid FROM p_tbl p WHERE p.pid % 3 <> 0 AND EXISTS ("
            "SELECT 1 FROM b_mixed b WHERE b.k = p.k AND p.v_i32 <> b.v_i32) ORDER BY p.pid"
        )
        _assert_gpu_parity(g, c, sql_flt, label=f"neq_filtered_ds{int(disable_spec)}")
    finally:
        g.close()
        c.close()


@pytest.mark.parametrize("disable_spec", [False, True])
def test_j3_large_multi_match_and_null_free_gather_parity(tmp_path: Path, disable_spec: bool) -> None:
    dev = _require_gpu()
    db_path = tmp_path / f"j3_gather_ds{int(disable_spec)}.duckdb"
    init = duckdb.connect(str(db_path), config={"threads": 2})
    init.execute(
        """
        CREATE TABLE b_big AS
        SELECT
            (CASE WHEN i < 8 THEN 0 WHEN i < 18 THEN 1 ELSE (i / 2) END)::INT AS k32,
            (CASE WHEN i < 8 THEN 0 WHEN i < 18 THEN -9223372036854775808 ELSE (i / 2)::BIGINT END) AS k64,
            (i * 3)::BIGINT AS bval
        FROM range(0, 12000) t(i);

        CREATE TABLE p_big AS
        SELECT
            i::INT AS pid,
            (i % 7000)::INT AS k32,
            (CASE WHEN i % 7000 = 1 THEN -9223372036854775808 ELSE (i % 7000)::BIGINT END) AS k64,
            (i * 2)::BIGINT AS pval
        FROM range(0, 20000) t(i);
        """
    )
    init.close()

    g, c = _open_pair(db_path, dev)
    prev_fv = os.environ.get("TENZZA_FORCE_VARIANT")
    os.environ["TENZZA_FORCE_VARIANT"] = "join.j3_radix_partitioned"
    try:
        g.execute(f"SET tenzza_disable_specializations = {'true' if disable_spec else 'false'}")
        _assert_gpu_parity(
            g,
            c,
            "SELECT COUNT(*), SUM(p.pval + b.bval) FROM p_big p JOIN b_big b ON p.k32 = b.k32",
            label=f"j3_k32_inner_ds{int(disable_spec)}",
        )
        _assert_gpu_parity(
            g,
            c,
            "SELECT COUNT(*), SUM(p.pval + b.bval) FROM p_big p JOIN b_big b ON p.k64 = b.k64",
            label=f"j3_k64_inner_ds{int(disable_spec)}",
        )
        _assert_gpu_parity(
            g,
            c,
            "SELECT p.pid, b.bval FROM p_big p JOIN b_big b ON p.k32 = b.k32 "
            "WHERE p.pid < 30 ORDER BY p.pid, b.bval",
            label=f"j3_k32_gather_ds{int(disable_spec)}",
        )
        _assert_gpu_parity(
            g,
            c,
            "SELECT p.pid, b.bval FROM p_big p JOIN b_big b ON p.k64 = b.k64 "
            "WHERE p.pid < 30 ORDER BY p.pid, b.bval",
            label=f"j3_k64_gather_ds{int(disable_spec)}",
        )
    finally:
        if prev_fv is None:
            os.environ.pop("TENZZA_FORCE_VARIANT", None)
        else:
            os.environ["TENZZA_FORCE_VARIANT"] = prev_fv
        g.close()
        c.close()
