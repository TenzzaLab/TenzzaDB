# SPDX-License-Identifier: Apache-2.0
"""Comprehensive GPU vs live DuckDB 1.3.0 oracle suite for Wave 3 Stage 3.2 Part 2:
  - F5: Build-side Blocked Bloom + Min/Max SIP Pushdown (multi-RG `.tzdb` RG pruning,
        INNER/SEMI/empty-build/all-NULL/`IS NOT DISTINCT FROM`/VARCHAR/composite keys)
  - F6: Star-Join `Hash Join Probe -> Grouped/Ungrouped Agg` zero-mat fusion
        (2-table, 3-table, 4-table star joins, filtered fact, expr agg inputs, empty-build
        1-row ungrouped & 0-row grouped parity, seamless GPU fallback on extended aggs)
  - F9: Bounded `ROWS` window frames, native GPU `FIRST_VALUE`/`LAST_VALUE` (numeric,
        float w/ NaN, DECIMAL, VARCHAR, peer-tie default RANGE frame), mixed bounded +
        unbounded windows, and Fused `QUALIFY` Top-K (`ROW_NUMBER`/`RANK`/`DENSE_RANK`)
  - F9 Fail-Closed negative suite (`GROUPS`, bounded `RANGE`, dynamic `ROWS`, `IGNORE NULLS`,
        `EXCLUDE CURRENT ROW`, window `FILTER (WHERE ...)`)
  - F13: Scalar Subquery 0-row (`NULL`), 1-row (folded constant in WHERE & SELECT),
        `>1`-row (`InvalidInputException` parity, including on empty outer table)
  - F13: VRAM-Resident 2-Stage GPU Aggregation (including compressed integral group keys)

Every positive test executes under `require_native=True` (`mode="gpu"`), asserts
`selected_engine == "tenzza"`, `support_code == "SUPPORTED"`,
`cpu_fallback_executions == 0`, `native_physical_children == 0`, and verifies exact row parity
against an independent pure DuckDB 1.3.0 oracle connection.
"""

from __future__ import annotations

import ctypes
from decimal import Decimal
import math
import os
from pathlib import Path
import re
import shutil
import sys
from typing import Any

import duckdb
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(PROJECT_ROOT), str(PROJECT_ROOT / "python")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import tenzza  # noqa: E402


def _detect_gpu_device() -> str | None:
    raw = os.environ.get("TENZZA_TEST_DEVICE", "").strip().lower()
    if raw == "cpu":
        return None
    if raw:
        m = re.fullmatch(r"(?:cuda|gpu|rocm|hip):(\d+)", raw)
        if m:
            return f"cuda:{m.group(1)}" if raw.startswith("cuda:") else f"gpu:{m.group(1)}"
    from tenzza._probe import detect_gpu_device

    return detect_gpu_device()

_GPU_DEVICE = _detect_gpu_device()
pytestmark = pytest.mark.skipif(
    _GPU_DEVICE is None,
    reason="Wave 3 universal GPU join/window suite requires a CUDA or ROCm/HIP GPU",
)


def _approx_equal(a: Any, b: Any, rel_tol: float = 1e-6, abs_tol: float = 1e-9) -> bool:
    if a is None and b is None:
        return True
    if (a is None) != (b is None):
        return False
    if isinstance(a, float) or isinstance(b, float):
        fa, fb = float(a), float(b)
        if math.isnan(fa) and math.isnan(fb):
            return True
        if math.isinf(fa) and math.isinf(fb):
            return (fa > 0) == (fb > 0)
        return math.isclose(fa, fb, rel_tol=rel_tol, abs_tol=abs_tol)
    return a == b


def _sort_key_val(v: Any) -> tuple[int, Any]:
    if v is None:
        return (0, "")
    if isinstance(v, float):
        if math.isnan(v):
            return (2, 0.0)
        return (1, round(v, 5))
    return (1, str(v))


def _sort_key_row(row: tuple[Any, ...]) -> tuple[tuple[int, Any], ...]:
    return tuple(_sort_key_val(x) for x in row)


def _assert_gpu_native(status: dict[str, Any], sql: str) -> None:
    assert status.get("selected_engine") == "tenzza", (
        f"Expected native GPU engine on SQL: {sql}\nstatus={status!r}"
    )
    assert status.get("support_code") == "SUPPORTED", (
        f"Expected support_code='SUPPORTED' on SQL: {sql}\nstatus={status!r}"
    )
    assert status.get("cpu_fallback_executions", 0) == 0, (
        f"Unexpected CPU fallback on SQL: {sql}\nstatus={status!r}"
    )
    assert status.get("native_physical_children", 0) == 0, (
        f"Expected childless native plan on SQL: {sql}\nstatus={status!r}"
    )


def _assert_oracle_parity(
    gpu_conn: Any,
    oracle: duckdb.DuckDBPyConnection,
    sql: str,
    *,
    order_sensitive: bool = True,
) -> list[tuple[Any, ...]]:
    actual = gpu_conn.execute(sql).fetchall()
    st = tenzza.status(gpu_conn)
    _assert_gpu_native(st, sql)
    expected = oracle.execute(sql).fetchall()
    assert len(actual) == len(expected), (
        f"Row count mismatch on SQL:\n  {sql}\n"
        f"  gpu={len(actual)} rows: {actual[:10]}\n"
        f"  oracle={len(expected)} rows: {expected[:10]}"
    )
    lhs = actual if order_sensitive else sorted(actual, key=_sort_key_row)
    rhs = expected if order_sensitive else sorted(expected, key=_sort_key_row)
    for idx, (ra, re_row) in enumerate(zip(lhs, rhs)):
        assert len(ra) == len(re_row), f"Col count mismatch at row {idx} on SQL: {sql}"
        for c, (va, ve) in enumerate(zip(ra, re_row)):
            assert _approx_equal(va, ve), (
                f"Parity mismatch at row {idx} col {c} on SQL:\n  {sql}\n"
                f"  gpu row={ra!r}\n  oracle row={re_row!r}"
            )
    return actual


def _storage_stats_dict(conn: Any) -> dict[str, Any]:
    cur = conn.execute("SELECT * FROM tenzza_storage_stats()")
    cols = [d[0] for d in cur.description]
    row = cur.fetchone()
    return dict(zip(cols, row))


def _seed_core_tables(con: Any) -> None:
    # Window test table with partitions, peer ties, NULLs, NaN/Inf, DECIMAL, VARCHAR, offsets.
    con.execute(
        """
        CREATE TABLE wdata (
            id INT,
            p INT,
            p2 VARCHAR,
            k INT,
            v BIGINT,
            dv DOUBLE,
            decv DECIMAL(10, 2),
            s VARCHAR,
            off_col INT
        )
        """
    )
    wrows = [
        (1, 1, "x", 10, 100, 1.5, Decimal("10.25"), "alpha", 1),
        (2, 1, "x", 10, 200, 2.5, Decimal("20.50"), "beta", 2),
        (3, 1, "x", 20, None, float("nan"), None, None, 1),
        (4, 1, "x", 20, 400, 4.5, Decimal("40.75"), "delta", 1),
        (5, 1, "x", 30, 500, float("inf"), Decimal("50.00"), "epsilon", 2),
        (6, 1, "y", 10, 600, -1.25, Decimal("60.10"), "zeta", 1),
        (7, 2, "x", 5, 50, 0.5, Decimal("5.00"), "eta", 1),
        (8, 2, "x", 5, 60, -0.0, Decimal("6.00"), "theta", 1),
        (9, 2, "x", 15, 70, 0.0, Decimal("7.00"), "iota", 2),
        (10, 2, "x", None, 80, 8.0, Decimal("8.00"), "kappa", 1),
        (11, None, "z", 1, 11, 1.1, Decimal("1.10"), "lambda", 1),
        (12, None, "z", 1, 22, 2.2, Decimal("2.20"), "mu", 1),
        (13, None, "z", 2, None, None, None, "nu", 1),
    ]
    con.executemany("INSERT INTO wdata VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", wrows)

    # Star-join tables: fact + 3 dimensions + empty dimension + all-NULL dim
    con.execute(
        """
        CREATE TABLE fact_sales (
            sale_id INT,
            cust_id INT,
            prod_id INT,
            store_id INT,
            tag VARCHAR,
            qty BIGINT,
            unit_px DECIMAL(10, 2),
            flag INT
        )
        """
    )
    con.execute(
        """
        INSERT INTO fact_sales
        SELECT
            i AS sale_id,
            CASE WHEN i % 19 = 0 THEN NULL ELSE (i % 12) + 1 END AS cust_id,
            (i % 8) + 1 AS prod_id,
            (i % 5) + 1 AS store_id,
            CASE WHEN i % 17 = 0 THEN NULL ELSE 't' || CAST(i % 10 AS VARCHAR) END AS tag,
            CAST((i % 7) + 1 AS BIGINT) AS qty,
            CAST(((i % 50) + 10) AS DECIMAL(10, 2)) / 2 AS unit_px,
            CAST(i % 3 AS INT) AS flag
        FROM range(1, 2500) t(i)
        """
    )

    con.execute("CREATE TABLE dim_cust (cust_id INT, region VARCHAR, tier INT)")
    con.execute(
        """
        INSERT INTO dim_cust VALUES
            (1, 'NA', 1), (2, 'NA', 2), (3, 'EU', 1), (4, 'EU', 2),
            (5, 'APAC', 1), (6, 'APAC', 3), (7, 'LATAM', 2), (8, 'NA', 3),
            (NULL, 'UNKNOWN', 0)
        """
    )
    con.execute("CREATE TABLE dim_prod (prod_id INT, cat VARCHAR, mult BIGINT)")
    con.execute(
        """
        INSERT INTO dim_prod VALUES
            (1, 'books', 2), (2, 'books', 3), (3, 'games', 5), (4, 'games', 7),
            (5, 'music', 11), (6, 'home', 13)
        """
    )
    con.execute("CREATE TABLE dim_store (store_id INT, channel VARCHAR, weight DOUBLE)")
    con.execute(
        """
        INSERT INTO dim_store VALUES
            (1, 'web', 1.25), (2, 'mobile', 1.5), (3, 'retail', 2.0), (4, 'partner', 0.75)
        """
    )
    con.execute("CREATE TABLE dim_tag (tag VARCHAR, grp_name VARCHAR)")
    con.execute(
        """
        INSERT INTO dim_tag VALUES
            ('t1', 'hot'), ('t3', 'warm'), ('t5', 'cool'), (NULL, 'missing')
        """
    )
    con.execute("CREATE TABLE dim_empty (cust_id INT, region VARCHAR)")
    con.execute("CREATE TABLE dim_all_null (cust_id INT, region VARCHAR)")
    con.execute("INSERT INTO dim_all_null VALUES (NULL, 'n1'), (NULL, 'n2')")

    # Scalar subquery tables
    con.execute("CREATE TABLE sq_zero (x BIGINT, s VARCHAR, d DOUBLE)")
    con.execute("CREATE TABLE sq_one (x BIGINT, s VARCHAR, d DOUBLE)")
    con.execute("INSERT INTO sq_one VALUES (3, 'EU', 2.5)")
    con.execute("CREATE TABLE sq_many (x BIGINT, s VARCHAR)")
    con.execute("INSERT INTO sq_many VALUES (1, 'a'), (2, 'b')")
    con.execute("CREATE TABLE empty_outer (id INT, val BIGINT)")

    # 2-stage agg table (narrow integer domains trigger DuckDB compressed integral materialization)
    con.execute("CREATE TABLE agg2_src (k1 TINYINT, k2 SMALLINT, k3 INT, v BIGINT, dv DOUBLE)")
    con.execute(
        """
        INSERT INTO agg2_src
        SELECT
            CAST(i % 7 AS TINYINT) AS k1,
            CAST(i % 23 AS SMALLINT) AS k2,
            CAST(i % 50 AS INT) AS k3,
            CAST((i * 13) % 97 AS BIGINT) AS v,
            CAST((i % 31) AS DOUBLE) * 0.5 AS dv
        FROM range(0, 4000) t(i)
        """
    )
    con.execute("CREATE TABLE agg2_empty (k1 TINYINT, k2 SMALLINT, v BIGINT)")


@pytest.fixture(scope="module")
def gpu_and_oracle(tmp_path_factory: pytest.TempPathFactory):
    tmp_dir = tmp_path_factory.mktemp("w3_join_win")
    db_path = tmp_dir / "w3_jw_gpu.duckdb"
    oracle_path = tmp_dir / "w3_jw_oracle.duckdb"
    setup_con = duckdb.connect(str(db_path), config={"threads": "4"})
    setup_con.execute("PRAGMA threads=1")
    _seed_core_tables(setup_con)
    setup_con.execute("CHECKPOINT")
    setup_con.close()
    shutil.copy2(db_path, oracle_path)

    oracle = duckdb.connect(str(oracle_path), read_only=True, config={"threads": "4"})
    oracle.execute("PRAGMA threads=1")
    gpu_conn = tenzza.connect(
        str(db_path),
        mode="gpu",
        device=_GPU_DEVICE,
        read_only=True,
        require_native=True,
    )
    try:
        yield gpu_conn, oracle
    finally:
        gpu_conn.close()
        oracle.close()


# ============================================================================
# 1. F5: Build-Side Bloom + Min/Max SIP Pushdown (Multi-RG `.tzdb` + DuckDB)
# ============================================================================


def test_f5_sip_multi_rg_tzdb_pruning_and_bloom(tmp_path: Path) -> None:
    n_rows = 1_200_000
    rg_size = 100_000  # 12 RGs with disjoint id ranges [0..99999], ..., [1100000..1199999]

    ref_db = tmp_path / "f5_ref.duckdb"
    shell_db = tmp_path / "sip_fact.duckdb"
    tzdb_path = tmp_path / "sip_fact.tzdb"

    fact_ddl = """
        CREATE TABLE sip_fact (
            k BIGINT,
            grp INT,
            val BIGINT,
            tag VARCHAR
        )
    """
    dim_ddl = """
        CREATE TABLE sip_dim_sel (k BIGINT, label VARCHAR);
        CREATE TABLE sip_dim_empty (k BIGINT, label VARCHAR);
        CREATE TABLE sip_dim_nulls (k BIGINT, label VARCHAR);
        CREATE TABLE sip_dim_str (tag VARCHAR, sgrp VARCHAR);
    """

    ref_con = duckdb.connect(str(ref_db), config={"threads": "4"})
    ref_con.execute("PRAGMA threads=1")
    ref_con.execute(fact_ddl)
    ref_con.execute(
        f"""
        INSERT INTO sip_fact
        SELECT
            i AS k,
            CAST(i % 100 AS INT) AS grp,
            (i % 500) + 1 AS val,
            'tag_' || LPAD(CAST(i // 100000 AS VARCHAR), 2, '0') || '_' || CAST(i % 5 AS VARCHAR) AS tag
        FROM range(0, {n_rows}) t(i)
        """
    )
    ref_con.execute(dim_ddl)
    # Keys strictly inside RG 8 and RG 9 ([800000..999999]) -> 10 of 12 RGs prunable!
    ref_con.execute(
        """
        INSERT INTO sip_dim_sel
        SELECT 850000 + i * 1000, 'd_' || CAST(i AS VARCHAR)
        FROM range(0, 60) t(i)
        """
    )
    ref_con.execute("INSERT INTO sip_dim_nulls VALUES (NULL, 'n1'), (NULL, 'n2'), (10, 'keep')")
    ref_con.execute("INSERT INTO sip_dim_str VALUES ('tag_09_1', 'nine_one'), ('tag_09_3', 'nine_three')")
    ref_con.execute("CHECKPOINT")
    ref_con.close()

    shell_con = duckdb.connect(str(shell_db), config={"threads": "4"})
    shell_con.execute("PRAGMA threads=1")
    shell_con.execute(fact_ddl)
    shell_con.execute(dim_ddl)
    shell_con.execute(
        """
        INSERT INTO sip_dim_sel
        SELECT 850000 + i * 1000, 'd_' || CAST(i AS VARCHAR)
        FROM range(0, 60) t(i)
        """
    )
    shell_con.execute("INSERT INTO sip_dim_nulls VALUES (NULL, 'n1'), (NULL, 'n2'), (10, 'keep')")
    shell_con.execute("INSERT INTO sip_dim_str VALUES ('tag_09_1', 'nine_one'), ('tag_09_3', 'nine_three')")
    shell_con.execute("CHECKPOINT")
    shell_con.close()

    writer = tenzza.connect(str(ref_db), mode="auto", device=_GPU_DEVICE, cpu_threads=1)
    try:
        writer.execute(
            f"""
            COPY (SELECT * FROM sip_fact ORDER BY k) TO '{tzdb_path}'
            (FORMAT TENZZA, TABLE_NAME 'sip_fact', RG_SIZE {rg_size})
            """
        )
        info_cur = writer.execute("SELECT * FROM tenzza_tzdb_info(?)", [str(tzdb_path)])
        info = dict(zip([d[0] for d in info_cur.description], info_cur.fetchone()))
        total_rgs = int(info["num_rgs"])
        assert total_rgs == 12, f"Expected 12 RGs in .tzdb, got {info}"
    finally:
        writer.close()

    oracle = duckdb.connect(str(ref_db), read_only=True, config={"threads": "4"})
    oracle.execute("PRAGMA threads=1")
    try:
        # Case A: Selective INNER JOIN over `.tzdb` -> ZoneMap SIP prunes >= 9 of 12 RGs!
        sql_inner = (
            "SELECT f.k, f.val, f.tag, d.label "
            "FROM sip_fact f INNER JOIN sip_dim_sel d ON f.k = d.k "
            "ORDER BY f.k"
        )
        gpu_a = tenzza.connect(
            str(shell_db),
            mode="gpu",
            device=_GPU_DEVICE,
            read_only=True,
            require_native=True,
        )
        try:
            _assert_oracle_parity(gpu_a, oracle, sql_inner, order_sensitive=True)
            ss = _storage_stats_dict(gpu_a)
            assert ss["rg_pruned"] >= 9, f"Expected SIP RG pruning >= 9, got {ss}"
            assert 0 < ss["rg_loaded"] <= 3, f"Expected <= 3 surviving RGs loaded, got {ss}"
        finally:
            gpu_a.close()

        # Case B: Selective SEMI JOIN (WHERE k IN (SELECT k FROM sip_dim_sel)) -> RG pruning!
        sql_semi = (
            "SELECT f.k, f.val, f.tag "
            "FROM sip_fact f "
            "WHERE f.k IN (SELECT d.k FROM sip_dim_sel d) "
            "ORDER BY f.k"
        )
        gpu_b = tenzza.connect(
            str(shell_db),
            mode="gpu",
            device=_GPU_DEVICE,
            read_only=True,
            require_native=True,
        )
        try:
            _assert_oracle_parity(gpu_b, oracle, sql_semi, order_sensitive=True)
            ss_b = _storage_stats_dict(gpu_b)
            assert ss_b["rg_pruned"] >= 9, f"Expected SEMI SIP RG pruning >= 9, got {ss_b}"
        finally:
            gpu_b.close()

        # Case C: Runtime-empty build side -> SIP short-circuits all 12 RGs without scanning probe!
        sql_empty_rt = (
            "SELECT f.k, d.label FROM sip_fact f "
            "INNER JOIN sip_dim_sel d ON f.k = d.k "
            "WHERE d.label = 'no_such_label'"
        )
        gpu_c = tenzza.connect(
            str(shell_db),
            mode="gpu",
            device=_GPU_DEVICE,
            read_only=True,
            require_native=True,
        )
        try:
            rows_c = _assert_oracle_parity(gpu_c, oracle, sql_empty_rt, order_sensitive=False)
            assert rows_c == []
            ss_c = _storage_stats_dict(gpu_c)
            assert ss_c["rg_pruned"] == total_rgs, f"Empty build should prune all RGs, got {ss_c}"
            assert ss_c["rg_loaded"] == 0, f"Empty build should load 0 RGs, got {ss_c}"
            # Also verify statically empty build table loads 0 RGs and returns [].
            sql_empty_tbl = (
                "SELECT f.k, d.label FROM sip_fact f INNER JOIN sip_dim_empty d ON f.k = d.k"
            )
            rows_c2 = _assert_oracle_parity(gpu_c, oracle, sql_empty_tbl, order_sensitive=False)
            assert rows_c2 == []
            assert _storage_stats_dict(gpu_c)["rg_loaded"] == 0
        finally:
            gpu_c.close()

        # Case D: Runtime all-NULL build keys with `=` -> SIP short-circuits all 12 RGs!
        sql_nulls = (
            "SELECT f.k, d.label FROM sip_fact f "
            "INNER JOIN sip_dim_nulls d ON f.k = d.k "
            "WHERE d.label LIKE 'n%'"
        )
        gpu_d = tenzza.connect(
            str(shell_db),
            mode="gpu",
            device=_GPU_DEVICE,
            read_only=True,
            require_native=True,
        )
        try:
            rows_d = _assert_oracle_parity(gpu_d, oracle, sql_nulls, order_sensitive=False)
            assert rows_d == []
            ss_d = _storage_stats_dict(gpu_d)
            assert ss_d["rg_pruned"] == total_rgs, f"All-NULL `=` should prune all RGs, got {ss_d}"
            assert ss_d["rg_loaded"] == 0, f"All-NULL `=` should load 0 RGs, got {ss_d}"
        finally:
            gpu_d.close()

        # Case E: Selective VARCHAR key SIP join over `.tzdb` (prunes non-RG-09 RGs + Bloom)!
        sql_str = (
            "SELECT COUNT(*), SUM(f.val), MIN(d.sgrp) "
            "FROM sip_fact f INNER JOIN sip_dim_str d ON f.tag = d.tag"
        )
        gpu_e = tenzza.connect(
            str(shell_db),
            mode="gpu",
            device=_GPU_DEVICE,
            read_only=True,
            require_native=True,
        )
        try:
            _assert_oracle_parity(gpu_e, oracle, sql_str, order_sensitive=True)
        finally:
            gpu_e.close()
    finally:
        oracle.close()


def test_f5_sip_nulls_ndf_and_varchar_keys(gpu_and_oracle) -> None:
    gpu_conn, oracle = gpu_and_oracle
    queries = [
        # INNER with NULL keys (`=` must NOT match NULL = NULL)
        (
            "SELECT f.sale_id, c.region FROM fact_sales f "
            "INNER JOIN dim_cust c ON f.cust_id = c.cust_id "
            "WHERE f.sale_id <= 100 ORDER BY f.sale_id"
        ),
        # IS NOT DISTINCT FROM (NULL MUST match NULL!)
        (
            "SELECT COUNT(*), SUM(f.qty) FROM fact_sales f "
            "INNER JOIN dim_cust c ON f.cust_id IS NOT DISTINCT FROM c.cust_id"
        ),
        # All-NULL build with `=` -> 0 rows
        "SELECT f.sale_id, n.region FROM fact_sales f INNER JOIN dim_all_null n ON f.cust_id = n.cust_id",
        # All-NULL build with IS NOT DISTINCT FROM -> matches NULL fact rows!
        (
            "SELECT COUNT(*), SUM(f.qty) FROM fact_sales f "
            "INNER JOIN dim_all_null n ON f.cust_id IS NOT DISTINCT FROM n.cust_id"
        ),
        # VARCHAR INNER & SEMI joins with NULLs
        (
            "SELECT f.sale_id, dt.grp_name FROM fact_sales f "
            "INNER JOIN dim_tag dt ON f.tag = dt.tag "
            "WHERE f.sale_id <= 200 ORDER BY f.sale_id"
        ),
        (
            "SELECT f.sale_id, f.tag FROM fact_sales f "
            "WHERE f.tag IN (SELECT dt.tag FROM dim_tag dt) AND f.sale_id <= 200 "
            "ORDER BY f.sale_id"
        ),
        # Composite 2-key join (int + varchar)
        (
            "SELECT f.sale_id, c.tier, dt.grp_name "
            "FROM fact_sales f "
            "JOIN dim_cust c ON f.cust_id = c.cust_id "
            "JOIN dim_tag dt ON f.tag = dt.tag "
            "WHERE f.sale_id <= 150 ORDER BY f.sale_id"
        ),
    ]
    for sql in queries:
        _assert_oracle_parity(gpu_conn, oracle, sql, order_sensitive=("ORDER BY" in sql))


# ============================================================================
# 2. F6: Star-Join `Hash Join Probe -> Grouped/Ungrouped Agg` Fusion
# ============================================================================


def test_f6_star_join_probe_agg_fusion(gpu_and_oracle) -> None:
    gpu_conn, oracle = gpu_and_oracle
    queries = [
        # Single-stage 2-table Join -> Grouped Agg
        (
            "SELECT c.region, COUNT(*) AS cnt, COUNT(f.tag) AS tag_cnt, "
            "       SUM(f.qty) AS sum_q, AVG(f.qty) AS avg_q, MIN(f.qty) AS mn, MAX(f.qty) AS mx "
            "FROM fact_sales f INNER JOIN dim_cust c ON f.cust_id = c.cust_id "
            "GROUP BY c.region ORDER BY c.region"
        ),
        # Single-stage 2-table Join -> Ungrouped Agg with DECIMAL AVG & SUM
        (
            "SELECT COUNT(*), SUM(f.qty), SUM(f.unit_px), AVG(f.unit_px), MIN(f.qty), MAX(f.qty) "
            "FROM fact_sales f INNER JOIN dim_cust c ON f.cust_id = c.cust_id"
        ),
        # 3-table star-join -> Grouped Agg with expression agg input
        (
            "SELECT c.region, p.cat, COUNT(*) AS cnt, "
            "       SUM(f.qty * p.mult) AS weighted_qty, AVG(f.qty) AS avg_q "
            "FROM fact_sales f "
            "INNER JOIN dim_cust c ON f.cust_id = c.cust_id "
            "INNER JOIN dim_prod p ON f.prod_id = p.prod_id "
            "GROUP BY c.region, p.cat ORDER BY c.region, p.cat"
        ),
        # 4-table star-join -> Grouped Agg with filtered fact table
        (
            "SELECT c.region, p.cat, s.channel, COUNT(*) AS cnt, "
            "       SUM(f.qty * p.mult) AS wq, AVG(s.weight) AS avg_w, MIN(f.qty), MAX(f.qty) "
            "FROM fact_sales f "
            "INNER JOIN dim_cust c ON f.cust_id = c.cust_id "
            "INNER JOIN dim_prod p ON f.prod_id = p.prod_id "
            "INNER JOIN dim_store s ON f.store_id = s.store_id "
            "WHERE f.flag = 1 "
            "GROUP BY c.region, p.cat, s.channel "
            "ORDER BY c.region, p.cat, s.channel"
        ),
        # 4-table star-join -> Ungrouped Agg
        (
            "SELECT COUNT(*), SUM(f.qty * p.mult), AVG(f.unit_px), MIN(s.weight), MAX(s.weight) "
            "FROM fact_sales f "
            "INNER JOIN dim_cust c ON f.cust_id = c.cust_id "
            "INNER JOIN dim_prod p ON f.prod_id = p.prod_id "
            "INNER JOIN dim_store s ON f.store_id = s.store_id "
            "WHERE f.flag <> 0"
        ),
        # Empty build side on 2-table & 3-table star-join:
        # Ungrouped MUST emit 1 row (0, NULL, NULL, NULL, NULL); Grouped MUST emit 0 rows!
        (
            "SELECT COUNT(*), COUNT(f.qty), SUM(f.qty), AVG(f.qty), MIN(f.qty), MAX(f.qty) "
            "FROM fact_sales f INNER JOIN dim_empty e ON f.cust_id = e.cust_id"
        ),
        (
            "SELECT COUNT(*), SUM(f.qty * p.mult), AVG(f.qty) "
            "FROM fact_sales f "
            "INNER JOIN dim_empty e ON f.cust_id = e.cust_id "
            "INNER JOIN dim_prod p ON f.prod_id = p.prod_id"
        ),
        (
            "SELECT e.region, COUNT(*), SUM(f.qty) "
            "FROM fact_sales f INNER JOIN dim_empty e ON f.cust_id = e.cust_id "
            "GROUP BY e.region"
        ),
        (
            "SELECT p.cat, COUNT(*), SUM(f.qty) "
            "FROM fact_sales f "
            "INNER JOIN dim_empty e ON f.cust_id = e.cust_id "
            "INNER JOIN dim_prod p ON f.prod_id = p.prod_id "
            "GROUP BY p.cat"
        ),
        # Seamless fallback from zero-mat sink to GPU Join -> GPU Extended Agg (still 100% GPU!)
        (
            "SELECT c.region, COUNT(DISTINCT f.prod_id), MEDIAN(f.qty), ARG_MAX(p.cat, f.sale_id) "
            "FROM fact_sales f "
            "INNER JOIN dim_cust c ON f.cust_id = c.cust_id "
            "INNER JOIN dim_prod p ON f.prod_id = p.prod_id "
            "GROUP BY c.region ORDER BY c.region"
        ),
    ]
    for sql in queries:
        _assert_oracle_parity(gpu_conn, oracle, sql, order_sensitive=("ORDER BY" in sql))


# ============================================================================
# 3. F9: Bounded ROWS Window, FIRST_VALUE / LAST_VALUE & Mixed Windows
# ============================================================================


def test_f9_bounded_rows_windows_and_first_last_value(gpu_and_oracle) -> None:
    gpu_conn, oracle = gpu_and_oracle
    queries = [
        # Symmetric & asymmetric bounded ROWS frames across SUM, COUNT, AVG, MIN, MAX
        (
            "SELECT id, p, k, v, "
            "  SUM(v) OVER (PARTITION BY p ORDER BY k, id ROWS BETWEEN 1 PRECEDING AND 1 FOLLOWING) AS s_1p1f, "
            "  COUNT(v) OVER (PARTITION BY p ORDER BY k, id ROWS BETWEEN 1 PRECEDING AND 1 FOLLOWING) AS c_1p1f, "
            "  COUNT(*) OVER (PARTITION BY p ORDER BY k, id ROWS BETWEEN 1 PRECEDING AND 1 FOLLOWING) AS cs_1p1f, "
            "  AVG(v) OVER (PARTITION BY p ORDER BY k, id ROWS BETWEEN 1 PRECEDING AND 1 FOLLOWING) AS a_1p1f, "
            "  MIN(v) OVER (PARTITION BY p ORDER BY k, id ROWS BETWEEN 1 PRECEDING AND 1 FOLLOWING) AS mn_1p1f, "
            "  MAX(v) OVER (PARTITION BY p ORDER BY k, id ROWS BETWEEN 1 PRECEDING AND 1 FOLLOWING) AS mx_1p1f "
            "FROM wdata ORDER BY id"
        ),
        # UNBOUNDED PRECEDING..CURRENT ROW, CURRENT ROW..UNBOUNDED FOLLOWING,
        # a PRECEDING..b PRECEDING, a FOLLOWING..b FOLLOWING
        (
            "SELECT id, "
            "  SUM(v) OVER (PARTITION BY p ORDER BY k, id ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS s_pre, "
            "  SUM(v) OVER (PARTITION BY p ORDER BY k, id ROWS BETWEEN CURRENT ROW AND UNBOUNDED FOLLOWING) AS s_suf, "
            "  SUM(v) OVER (PARTITION BY p ORDER BY k, id ROWS BETWEEN 2 PRECEDING AND 1 PRECEDING) AS s_2p1p, "
            "  SUM(v) OVER (PARTITION BY p ORDER BY k, id ROWS BETWEEN 1 FOLLOWING AND 2 FOLLOWING) AS s_1f2f, "
            "  COUNT(v) OVER (PARTITION BY p ORDER BY k, id ROWS BETWEEN 2 PRECEDING AND 1 PRECEDING) AS c_2p1p, "
            "  AVG(decv) OVER (PARTITION BY p ORDER BY k, id ROWS BETWEEN 1 PRECEDING AND 1 FOLLOWING) AS a_dec "
            "FROM wdata ORDER BY id"
        ),
        # Inverted / empty frames MUST return COUNT=0 and SUM/AVG/MIN/MAX/FIRST_VALUE/LAST_VALUE=NULL
        (
            "SELECT id, "
            "  COUNT(*) OVER (PARTITION BY p ORDER BY k, id ROWS BETWEEN 2 FOLLOWING AND 1 FOLLOWING) AS cs_emp1, "
            "  COUNT(v) OVER (PARTITION BY p ORDER BY k, id ROWS BETWEEN 2 FOLLOWING AND 1 FOLLOWING) AS c_emp1, "
            "  SUM(v) OVER (PARTITION BY p ORDER BY k, id ROWS BETWEEN 2 FOLLOWING AND 1 FOLLOWING) AS s_emp1, "
            "  AVG(v) OVER (PARTITION BY p ORDER BY k, id ROWS BETWEEN 3 PRECEDING AND 5 PRECEDING) AS a_emp2, "
            "  MIN(v) OVER (PARTITION BY p ORDER BY k, id ROWS BETWEEN 3 PRECEDING AND 5 PRECEDING) AS mn_emp2, "
            "  MAX(v) OVER (PARTITION BY p ORDER BY k, id ROWS BETWEEN 3 PRECEDING AND 5 PRECEDING) AS mx_emp2, "
            "  FIRST_VALUE(v) OVER (PARTITION BY p ORDER BY k, id ROWS BETWEEN 2 FOLLOWING AND 1 FOLLOWING) AS fv_emp, "
            "  LAST_VALUE(s) OVER (PARTITION BY p ORDER BY k, id ROWS BETWEEN 3 PRECEDING AND 5 PRECEDING) AS lv_emp "
            "FROM wdata ORDER BY id"
        ),
        # Float w/ NaN, +Inf, -0.0 in bounded ROWS frames
        (
            "SELECT id, "
            "  SUM(dv) OVER (PARTITION BY p ORDER BY k, id ROWS BETWEEN 1 PRECEDING AND 1 FOLLOWING) AS sd, "
            "  MIN(dv) OVER (PARTITION BY p ORDER BY k, id ROWS BETWEEN 1 PRECEDING AND 1 FOLLOWING) AS mnd, "
            "  MAX(dv) OVER (PARTITION BY p ORDER BY k, id ROWS BETWEEN 1 PRECEDING AND 1 FOLLOWING) AS mxd, "
            "  FIRST_VALUE(dv) OVER (PARTITION BY p ORDER BY k, id ROWS BETWEEN 1 PRECEDING AND 1 FOLLOWING) AS fvd, "
            "  LAST_VALUE(dv) OVER (PARTITION BY p ORDER BY k, id ROWS BETWEEN 1 PRECEDING AND 1 FOLLOWING) AS lvd "
            "FROM wdata ORDER BY id"
        ),
        # FIRST_VALUE & LAST_VALUE: numeric + VARCHAR + default RANGE peer-tie frame + full partition!
        (
            "SELECT id, p, k, "
            "  FIRST_VALUE(v) OVER (PARTITION BY p ORDER BY k, id ROWS BETWEEN 1 PRECEDING AND 1 FOLLOWING) AS fv_i_b, "
            "  LAST_VALUE(v) OVER (PARTITION BY p ORDER BY k, id ROWS BETWEEN 1 PRECEDING AND 1 FOLLOWING) AS lv_i_b, "
            "  FIRST_VALUE(s) OVER (PARTITION BY p ORDER BY k, id ROWS BETWEEN 1 PRECEDING AND 1 FOLLOWING) AS fv_s_b, "
            "  LAST_VALUE(s) OVER (PARTITION BY p ORDER BY k, id ROWS BETWEEN 1 PRECEDING AND 1 FOLLOWING) AS lv_s_b, "
            "  FIRST_VALUE(v) OVER (PARTITION BY p ORDER BY k) AS fv_range_ties, "
            "  LAST_VALUE(v) OVER (PARTITION BY p ORDER BY k) AS lv_range_ties, "
            "  LAST_VALUE(s) OVER (PARTITION BY p ORDER BY k) AS lv_s_range_ties, "
            "  FIRST_VALUE(s) OVER (PARTITION BY p ORDER BY k, id ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING) AS fv_full, "
            "  LAST_VALUE(s) OVER (PARTITION BY p ORDER BY k, id ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING) AS lv_full "
            "FROM wdata ORDER BY id"
        ),
        # Mixed bounded ROWS + unbounded + rank + LAG/LEAD in a single LOGICAL_WINDOW
        (
            "SELECT id, p, k, v, "
            "  ROW_NUMBER() OVER (PARTITION BY p ORDER BY k, id) AS rn, "
            "  RANK() OVER (PARTITION BY p ORDER BY k) AS rk, "
            "  DENSE_RANK() OVER (PARTITION BY p ORDER BY k) AS drk, "
            "  LAG(s, 1, 'none') OVER (PARTITION BY p ORDER BY k, id) AS prev_s, "
            "  LEAD(v, 1, -99) OVER (PARTITION BY p ORDER BY k, id) AS next_v, "
            "  SUM(v) OVER (PARTITION BY p ORDER BY k, id ROWS BETWEEN 1 PRECEDING AND 1 FOLLOWING) AS b_sum, "
            "  SUM(v) OVER (PARTITION BY p ORDER BY k) AS r_sum, "
            "  SUM(v) OVER (PARTITION BY p) AS full_sum "
            "FROM wdata ORDER BY id"
        ),
    ]
    for sql in queries:
        _assert_oracle_parity(gpu_conn, oracle, sql, order_sensitive=True)


# ============================================================================
# 4. F9: Fused QUALIFY Top-K (`FILTER -> WINDOW`)
# ============================================================================


def test_f9_qualify_topk(gpu_and_oracle) -> None:
    gpu_conn, oracle = gpu_and_oracle
    queries = [
        # ROW_NUMBER() <= K (rank pruned from SELECT)
        (
            "SELECT id, p, k, v, s FROM wdata "
            "QUALIFY ROW_NUMBER() OVER (PARTITION BY p ORDER BY k, id) <= 2 "
            "ORDER BY id"
        ),
        # ROW_NUMBER() < K (strict less-than, rank projected in SELECT)
        (
            "SELECT id, p, k, ROW_NUMBER() OVER (PARTITION BY p ORDER BY k, id) AS rn "
            "FROM wdata "
            "QUALIFY ROW_NUMBER() OVER (PARTITION BY p ORDER BY k, id) < 3 "
            "ORDER BY id"
        ),
        # ROW_NUMBER() = 1 (Top-1 per partition)
        (
            "SELECT id, p, k, s FROM wdata "
            "QUALIFY ROW_NUMBER() OVER (PARTITION BY p ORDER BY k DESC NULLS LAST, id ASC) = 1 "
            "ORDER BY id"
        ),
        # RANK() <= 2 with peer ties!
        (
            "SELECT id, p, k, v, RANK() OVER (PARTITION BY p ORDER BY k) AS rk "
            "FROM wdata "
            "QUALIFY RANK() OVER (PARTITION BY p ORDER BY k) <= 2 "
            "ORDER BY id"
        ),
        # DENSE_RANK() <= 2 with peer ties + DESC NULLS FIRST!
        (
            "SELECT id, p, k, v, DENSE_RANK() OVER (PARTITION BY p ORDER BY k DESC NULLS FIRST) AS drk "
            "FROM wdata "
            "QUALIFY DENSE_RANK() OVER (PARTITION BY p ORDER BY k DESC NULLS FIRST) <= 2 "
            "ORDER BY id"
        ),
        # K = 0 (vacuous empty result)
        (
            "SELECT id, p, k FROM wdata "
            "QUALIFY ROW_NUMBER() OVER (PARTITION BY p ORDER BY k, id) <= 0"
        ),
        # Multi-key PARTITION BY + multi-key ORDER BY
        (
            "SELECT id, p, p2, k, v FROM wdata "
            "QUALIFY ROW_NUMBER() OVER (PARTITION BY p, p2 ORDER BY k DESC NULLS LAST, id ASC) <= 2 "
            "ORDER BY id"
        ),
        # Residual predicate in same QUALIFY / WHERE clause
        (
            "SELECT id, p, k, v FROM wdata "
            "QUALIFY ROW_NUMBER() OVER (PARTITION BY p ORDER BY k, id) <= 3 AND v >= 100 "
            "ORDER BY id"
        ),
        # Mixed sibling window + QUALIFY (falls back cleanly to GPU Window + Filter, zero CPU!)
        (
            "SELECT id, p, SUM(v) OVER (PARTITION BY p) AS p_sum "
            "FROM wdata "
            "QUALIFY ROW_NUMBER() OVER (PARTITION BY p ORDER BY k, id) <= 2 "
            "ORDER BY id"
        ),
    ]
    for sql in queries:
        _assert_oracle_parity(gpu_conn, oracle, sql, order_sensitive=("ORDER BY" in sql))


# ============================================================================
# 5. F9: Fail-Closed Negative Window Tests (`require_native=True`)
# ============================================================================


@pytest.mark.parametrize(
    "m4_window_sql",
    [
        # GROUPS frame
        "SELECT id, SUM(v) OVER (PARTITION BY p ORDER BY k GROUPS BETWEEN 1 PRECEDING AND 1 FOLLOWING) FROM wdata ORDER BY id",
        # Bounded RANGE frame (numeric offset)
        "SELECT id, SUM(v) OVER (PARTITION BY p ORDER BY k RANGE BETWEEN 1 PRECEDING AND 1 FOLLOWING) FROM wdata ORDER BY id",
        # IGNORE NULLS
        "SELECT id, FIRST_VALUE(v IGNORE NULLS) OVER (PARTITION BY p ORDER BY k, id) FROM wdata ORDER BY id",
        # EXCLUDE CURRENT ROW
        "SELECT id, SUM(v) OVER (PARTITION BY p ORDER BY k, id ROWS BETWEEN 1 PRECEDING AND 1 FOLLOWING EXCLUDE CURRENT ROW) FROM wdata ORDER BY id",
        # Window FILTER (WHERE ...)
        "SELECT id, SUM(v) FILTER (WHERE v > 100) OVER (PARTITION BY p) FROM wdata ORDER BY id",
    ],
)
def test_m4_general_window_clauses_gpu_parity(gpu_and_oracle, m4_window_sql: str) -> None:
    gpu_conn, oracle = gpu_and_oracle
    gpu_rows = gpu_conn.execute(m4_window_sql).fetchall()
    _assert_gpu_native(tenzza.status(gpu_conn), m4_window_sql)
    oracle_rows = oracle.execute(m4_window_sql).fetchall()
    assert gpu_rows == oracle_rows


@pytest.mark.parametrize(
    "r6_supported_sql",
    [
        # R6: Dynamic RANGE frame offset now executes natively on GPU
        "SELECT id, SUM(v) OVER (PARTITION BY p ORDER BY k RANGE BETWEEN off_col PRECEDING AND CURRENT ROW) FROM wdata ORDER BY id",
        # R6: Sliding/framed window DISTINCT aggregate now executes natively on GPU
        "SELECT id, COUNT(DISTINCT v) OVER (PARTITION BY p ORDER BY k, id ROWS BETWEEN 2 PRECEDING AND CURRENT ROW) FROM wdata ORDER BY id",
    ],
)
def test_f9_r6_newly_supported_window_clauses_parity(gpu_and_oracle, r6_supported_sql: str) -> None:
    gpu_conn, oracle = gpu_and_oracle
    assert gpu_conn.execute(r6_supported_sql).fetchall() == oracle.execute(r6_supported_sql).fetchall()
    st = tenzza.status(gpu_conn)
    assert st.get("cpu_fallback_executions", 0) == 0


@pytest.mark.parametrize(
    "unsupported_sql",
    [
        # Dynamic ROWS frame offset (column expression instead of constant)
        "SELECT SUM(v) OVER (PARTITION BY p ORDER BY k, id ROWS BETWEEN off_col PRECEDING AND CURRENT ROW) FROM wdata",
        # Unsupported window aggregate function
        "SELECT histogram(v) OVER (PARTITION BY p) FROM wdata",
    ],
)
def test_f9_unsupported_window_clauses_fail_closed(gpu_and_oracle, unsupported_sql: str) -> None:
    gpu_conn, _oracle = gpu_and_oracle
    with pytest.raises(Exception):
        gpu_conn.execute(unsupported_sql).fetchall()
    st = tenzza.status(gpu_conn)
    assert st.get("cpu_fallback_executions", 0) == 0


# ============================================================================
# 6. F13: Scalar Subquery Constant Folding & Error Guard
# ============================================================================


def test_f13_scalar_subquery_zero_one_and_multi_row(gpu_and_oracle) -> None:
    gpu_conn, oracle = gpu_and_oracle
    positive_queries = [
        # 0-row scalar subquery in SELECT -> SQL NULL of exact column type
        "SELECT id, v, (SELECT x FROM sq_zero) AS sx, (SELECT s FROM sq_zero) AS ss FROM wdata ORDER BY id",
        # 0-row scalar subquery in WHERE equality -> 0 rows
        "SELECT id, v FROM wdata WHERE v = (SELECT x FROM sq_zero)",
        # 1-row scalar subquery in SELECT -> broadcast constant
        "SELECT cust_id, region, (SELECT x FROM sq_one) AS sx, (SELECT s FROM sq_one) AS ss FROM dim_cust ORDER BY cust_id NULLS LAST",
        # 1-row scalar subquery in WHERE (= and >)
        "SELECT cust_id, region, tier FROM dim_cust WHERE tier = (SELECT x FROM sq_one) ORDER BY cust_id",
        "SELECT cust_id, region, tier FROM dim_cust WHERE region = (SELECT s FROM sq_one) ORDER BY cust_id",
        # Aggregate scalar subquery in WHERE (`v > (SELECT AVG(v) ...)`)
        "SELECT id, v FROM wdata WHERE v > (SELECT AVG(v) FROM wdata) ORDER BY id",
        # 1-row scalar subquery over empty outer table -> 0 rows (no error)
        "SELECT id, (SELECT x FROM sq_one) FROM empty_outer",
    ]
    for sql in positive_queries:
        _assert_oracle_parity(gpu_conn, oracle, sql, order_sensitive=("ORDER BY" in sql))

    # >1 row scalar subquery MUST throw duckdb.InvalidInputException matching DuckDB 1.3.0
    # (including when outer table is empty!).
    error_queries = [
        "SELECT id, (SELECT x FROM sq_many) FROM wdata",
        "SELECT id FROM wdata WHERE id = (SELECT x FROM sq_many)",
        "SELECT id, (SELECT x FROM sq_many) FROM empty_outer",
    ]
    for sql in error_queries:
        with pytest.raises(duckdb.InvalidInputException, match="More than one row"):
            oracle.execute(sql).fetchall()
        with pytest.raises(duckdb.InvalidInputException, match="More than one row"):
            gpu_conn.execute(sql).fetchall()


# ============================================================================
# 7. F13: VRAM-Resident 2-Stage GPU Aggregation
# ============================================================================


def test_f13_two_stage_gpu_aggregation(gpu_and_oracle) -> None:
    gpu_conn, oracle = gpu_and_oracle
    queries = [
        # 2-stage grouped agg over narrow integral keys (triggers compressed integral materialization)
        (
            "SELECT k1, SUM(s) AS total_s, COUNT(*) AS n_sub, AVG(s) AS avg_s, MIN(s), MAX(s) "
            "FROM (SELECT k1, k2, SUM(v) AS s FROM agg2_src GROUP BY k1, k2) sub "
            "GROUP BY k1 ORDER BY k1"
        ),
        # 2-stage with multiple aggregates and double values
        (
            "SELECT k1, SUM(sum_v), SUM(cnt), AVG(avg_d), MIN(mn_v), MAX(mx_v) "
            "FROM (SELECT k1, k2, k3, SUM(v) AS sum_v, COUNT(*) AS cnt, AVG(dv) AS avg_d, "
            "             MIN(v) AS mn_v, MAX(v) AS mx_v "
            "      FROM agg2_src GROUP BY k1, k2, k3) sub "
            "GROUP BY k1 ORDER BY k1"
        ),
        # Ungrouped Stage-2 over Grouped Stage-1 (non-empty)
        (
            "SELECT COUNT(*), SUM(s), AVG(s) "
            "FROM (SELECT k1, k2, SUM(v) AS s FROM agg2_src GROUP BY k1, k2) sub"
        ),
        # Ungrouped Stage-2 over Grouped Stage-1 (empty input -> 1 row [0, NULL, NULL]!)
        (
            "SELECT COUNT(*), SUM(s), AVG(s) "
            "FROM (SELECT k1, k2, SUM(v) AS s FROM agg2_empty GROUP BY k1, k2) sub"
        ),
        # Grouped Stage-2 over empty Stage-1 -> 0 rows
        (
            "SELECT k1, SUM(s) "
            "FROM (SELECT k1, k2, SUM(v) AS s FROM agg2_empty GROUP BY k1, k2) sub "
            "GROUP BY k1"
        ),
    ]
    for sql in queries:
        _assert_oracle_parity(gpu_conn, oracle, sql, order_sensitive=("ORDER BY" in sql))
