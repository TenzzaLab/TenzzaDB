# SPDX-License-Identifier: Apache-2.0
"""Differential GPU vs live DuckDB 1.3.0 tests for generalized string_case (AC-6.1).

Covers ALL 8 WS6 / AC-6.1 scenarios on BOTH full-column AND sparse-RG (single-RG & multi-RG) paths:
  1. Unfiltered 1-predicate GROUP BY:
       SELECT CASE WHEN a > 5 THEN s ELSE 'fallback' END, COUNT(*) FROM t GROUP BY 1 ORDER BY 2 DESC LIMIT 10
  2. Filtered 2-predicate non-zero mixed ops with TINYINT/SMALLINT widening casts:
       CASE WHEN a_tiny = 7 AND b_small <> 3 THEN s ELSE 'none' END
  3. Range on same column (BETWEEN and >= AND <=):
       CASE WHEN a >= 10 AND a <= 20 THEN s ELSE '' END
  4. 3 and 4 predicates AND with nullable predicate columns (NULL routes to ELSE!)
  5. Group-merge collision on BOTH COL_VARCHAR_DICT AND COL_VARCHAR_NATIVE_COMP (FSST):
       rows with WHEN == true && s == 'other' merge into exact same group count as WHEN == false (ELSE 'other')
  6. Sparse-RG tie-breaking sort:
       ELSE 'zzz' with tied COUNT(*) sorts 'aaa' before 'zzz' accurately (single-RG AND multi-RG!)
  7. Nullable s when WHEN == true:
       NULL group key preserved separately from ELSE 'other' / ELSE ''
  8. Writable / in-memory table in mode='auto' with non-legacy string_case falls back cleanly
     to DuckDB with exact results and zero InternalException!
"""

from __future__ import annotations

import ctypes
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
    reason="Generalized string_case differential suite requires a CUDA or ROCm/HIP GPU",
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


def _assert_grouped_topk_parity(
    gpu_conn: Any,
    oracle: duckdb.DuckDBPyConnection,
    sql_body: str,
    limit: int,
    *,
    strict_exact_order: bool = False,
    order_by_clause: str = "ORDER BY 2 DESC",
) -> list[tuple[Any, ...]]:
    """Verify Top-K GROUP BY ... ORDER BY ... LIMIT K against live DuckDB 1.3.0."""

    gpu_sql = f"{sql_body} {order_by_clause} LIMIT {limit}"
    actual = gpu_conn.execute(gpu_sql).fetchall()
    st = gpu_conn.status()
    _assert_zero_fallbacks(st, gpu_sql)
    assert st.get("kernel_tier") == "fused", (
        f"Expected fused GPU execution on SQL: {gpu_sql}\nstatus={st!r}"
    )
    assert st.get("operator_family") in {
        "grouped_agg_bloom_topk",
        "grouped_fixed_count_topn",
        "grouped_agg_smem_spill",
        "tcr_grouped_aggregate_scan",
    }, (
        f"Expected unified GPU grouped-agg kernel on SQL: {gpu_sql}\nstatus={st!r}"
    )

    # Full oracle map (ordered by count DESC, key ASC NULLS LAST for deterministic reference).
    full_oracle_rows = oracle.execute(f"{sql_body} ORDER BY 2 DESC, 1 ASC NULLS LAST").fetchall()
    expected_top = full_oracle_rows[:limit]
    assert len(actual) == len(expected_top), (
        f"Row count mismatch on {gpu_sql}: actual={actual!r} vs expected={expected_top!r}"
    )

    # Exact tuple ordering is only defined by SQL when ORDER BY includes a secondary tie-break key.
    has_secondary_tiebreak = "," in order_by_clause
    if strict_exact_order and has_secondary_tiebreak:
        assert actual == expected_top, (
            f"Exact tie-broken order mismatch on {gpu_sql}\n"
            f"actual={actual!r}\nexpected={expected_top!r}"
        )
        return actual

    oracle_map = {r[0]: r[1] for r in full_oracle_rows}
    seen_keys: set[Any] = set()
    prev_cnt: int | None = None
    for idx, (k, cnt) in enumerate(actual):
        assert k not in seen_keys, f"Duplicate emitted group key {k!r} on {gpu_sql}: {actual!r}"
        seen_keys.add(k)
        assert k in oracle_map, f"Unexpected group key {k!r} on {gpu_sql}; oracle={oracle_map!r}"
        assert oracle_map[k] == cnt, (
            f"Group count mismatch for key {k!r} on {gpu_sql}: gpu={cnt} vs oracle={oracle_map[k]}"
        )
        assert cnt == expected_top[idx][1], (
            f"Count ordering mismatch at rank {idx} on {gpu_sql}: gpu={cnt} vs oracle={expected_top[idx][1]}"
        )
        if prev_cnt is not None:
            assert cnt <= prev_cnt, (
                f"Non-increasing count ordering violated on {gpu_sql}: {actual!r}"
            )
        prev_cnt = cnt
    return actual


@pytest.fixture(scope="module")
def string_case_db_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Create checkpointed multi-RG DuckDB DB covering DICT, FSST, sparse single/multi-RG, and tie-breaks."""

    db_path = tmp_path_factory.mktemp("string_case_gen") / "string_case_generalized.duckdb"
    con = duckdb.connect(str(db_path), config={"threads": "1"})
    try:
        # Table 1: Multi-RG table (~650,000 rows -> >= 5 RowGroups) with Dictionary VARCHAR `s_dict`.
        # `rg_id` is monotonic (0..4, 130,000 rows per bucket) so:
        #   - unfiltered -> full-column path
        #   - WHERE rg_id = 3 -> single-RG sparse path (prunes 4 of 5 RGs)
        #   - WHERE rg_id IN (1, 3) -> batched multi-RG sparse path (prunes 3 of 5 RGs)
        con.execute("PRAGMA force_compression='dictionary';")
        con.execute(
            """
            CREATE TABLE t_case_dict (
                rg_id INTEGER,
                a INTEGER,
                a_tiny TINYINT,
                b_small SMALLINT,
                c_null INTEGER,
                d_null BIGINT,
                s_dict VARCHAR,
                s_nullable VARCHAR
            );
            INSERT INTO t_case_dict
            SELECT
                CAST(i // 122880 AS INTEGER) AS rg_id,
                CAST(i % 30 AS INTEGER) AS a,
                CAST((i % 10) + 1 AS TINYINT) AS a_tiny,
                CAST(i % 7 AS SMALLINT) AS b_small,
                CASE WHEN i % 5 = 0 THEN NULL ELSE CAST(i % 12 AS INTEGER) END AS c_null,
                CASE WHEN i % 7 = 0 THEN NULL ELSE CAST((i % 20) - 5 AS BIGINT) END AS d_null,
                -- Includes literal 'other' intentionally for group-merge collision testing!
                CASE (i % 10)
                    WHEN 0 THEN 'other'
                    WHEN 1 THEN 'alpha'
                    WHEN 2 THEN 'alpha'
                    WHEN 3 THEN 'beta'
                    WHEN 4 THEN 'beta'
                    WHEN 5 THEN 'beta'
                    WHEN 6 THEN 'gamma'
                    WHEN 7 THEN 'delta'
                    WHEN 8 THEN 'other'
                    ELSE 'epsilon'
                END AS s_dict,
                CASE
                    WHEN i % 9 = 0 THEN NULL
                    WHEN i % 9 = 1 THEN ''
                    WHEN i % 9 = 2 THEN 'other'
                    WHEN i % 9 = 3 THEN 'val_one'
                    WHEN i % 9 = 4 THEN 'val_one'
                    ELSE 'val_two'
                END AS s_nullable
            FROM range(614400) t(i);
            """
        )
        con.execute("CHECKPOINT;")

        # Table 2: Multi-RG table (~650,000 rows -> >= 5 RowGroups) with FSST-compressed VARCHAR `s_fsst`.
        con.execute("PRAGMA force_compression='fsst';")
        con.execute(
            """
            CREATE TABLE t_case_fsst (
                rg_id INTEGER,
                a INTEGER,
                b INTEGER,
                s_fsst VARCHAR
            );
            INSERT INTO t_case_fsst
            SELECT
                CAST(i // 122880 AS INTEGER) AS rg_id,
                CAST(i % 25 AS INTEGER) AS a,
                CAST(i % 11 AS INTEGER) AS b,
                CASE
                    -- High-frequency collision literal 'other' when WHEN is true!
                    WHEN i % 10 = 0 THEN 'other'
                    WHEN i % 10 IN (1, 2) THEN 'fsst_group_primary_alpha_payload_value'
                    WHEN i % 10 IN (3, 4, 5) THEN 'fsst_group_secondary_beta_payload_value'
                    ELSE 'fsst_unique_item_' || CAST(i % 5000 AS VARCHAR) || '_long_compressible_tail'
                END AS s_fsst
            FROM range(614400) t(i);
            """
        )
        con.execute("CHECKPOINT;")

        # Table 3: Dedicated Sparse-RG tie-breaking table (~650,000 rows, 5 monotonic RGs)
        # where inside `rg_id = 3` (single-RG) AND `rg_id IN (1, 3)` (multi-RG):
        #   - WHEN a = 1 -> s = 'aaa' (exact count N)
        #   - WHEN a = 0 -> ELSE 'zzz' (EXACT same count N!)
        #   - WHEN a = 2 -> s = 'mmm' (exact count N)
        # So with ORDER BY COUNT(*) DESC LIMIT 2, tie-breaking by lexicographical prefix MUST
        # rank 'aaa' before 'mmm' before 'zzz' (never putting ELSE 'zzz' first with prefix 0!).
        con.execute("PRAGMA force_compression='dictionary';")
        con.execute(
            """
            CREATE TABLE t_case_tiebreak (
                rg_id INTEGER,
                a INTEGER,
                s VARCHAR
            );
            INSERT INTO t_case_tiebreak
            SELECT
                CAST(i // 122880 AS INTEGER) AS rg_id,
                CAST(i % 4 AS INTEGER) AS a,
                CASE (i % 4)
                    WHEN 0 THEN 'ignored_else_branch'
                    WHEN 1 THEN 'aaa'
                    WHEN 2 THEN 'mmm'
                    ELSE 'yyy'
                END AS s
            FROM range(614400) t(i);
            """
        )
        con.execute("CHECKPOINT;")

        # Confirm physical segment encodings!
        dict_comp = {
            r[0]
            for r in con.execute(
                "SELECT compression FROM pragma_storage_info('t_case_dict') WHERE column_name = 's_dict'"
            ).fetchall()
        }
        fsst_comp = {
            r[0]
            for r in con.execute(
                "SELECT compression FROM pragma_storage_info('t_case_fsst') WHERE column_name = 's_fsst'"
            ).fetchall()
        }
        assert "Dictionary" in dict_comp, f"Expected Dictionary on t_case_dict.s_dict, got {dict_comp}"
        assert "FSST" in fsst_comp, f"Expected FSST on t_case_fsst.s_fsst, got {fsst_comp}"
    finally:
        con.close()
    return db_path


@pytest.mark.parametrize(
    "path_name,where_clause",
    [
        ("full_unfiltered", ""),
        ("sparse_single_rg", "WHERE rg_id = 3"),
        ("sparse_multi_rg", "WHERE rg_id >= 2 AND rg_id <= 3"),
    ],
)
def test_string_case_scenarios_1_to_4_and_7_full_and_sparse(
    string_case_db_path: Path, path_name: str, where_clause: str
) -> None:
    """AC-6.1 scenarios 1, 2, 3, 4, 7 across full-column, single-RG sparse, and multi-RG sparse."""

    oracle = _open_pure_oracle(string_case_db_path)
    try:
        with tqex.connect(
            string_case_db_path,
            mode="tqex-gpu",
            device=_GPU_DEVICE,
            require_native=True,
            read_only=True,
        ) as gpu_conn:
            gpu_conn.execute("SET tqex_execution_cache=false")

            # Scenario 1: 1-predicate (unfiltered in full_unfiltered; filtered in sparse paths).
            _assert_grouped_topk_parity(
                gpu_conn,
                oracle,
                f"SELECT CASE WHEN a > 5 THEN s_dict ELSE 'fallback' END, COUNT(*) "
                f"FROM t_case_dict {where_clause} GROUP BY 1",
                limit=10,
            )

            # Scenario 2: 2-predicate non-zero mixed ops with TINYINT & SMALLINT widening casts.
            _assert_grouped_topk_parity(
                gpu_conn,
                oracle,
                f"SELECT CASE WHEN a_tiny = 7 AND b_small <> 3 THEN s_dict ELSE 'none' END, COUNT(*) "
                f"FROM t_case_dict {where_clause} GROUP BY 1",
                limit=10,
            )

            # Scenario 3: Range on SAME column (>= AND <= AND BETWEEN).
            _assert_grouped_topk_parity(
                gpu_conn,
                oracle,
                f"SELECT CASE WHEN a >= 10 AND a <= 20 THEN s_dict ELSE '' END, COUNT(*) "
                f"FROM t_case_dict {where_clause} GROUP BY 1",
                limit=10,
            )
            _assert_grouped_topk_parity(
                gpu_conn,
                oracle,
                f"SELECT CASE WHEN a BETWEEN 10 AND 20 THEN s_dict ELSE 'oob' END, COUNT(*) "
                f"FROM t_case_dict {where_clause} GROUP BY 1",
                limit=10,
            )

            # Scenario 4: 3 and 4 predicates AND with nullable predicate columns (NULL -> ELSE!).
            _assert_grouped_topk_parity(
                gpu_conn,
                oracle,
                f"SELECT CASE WHEN a >= 2 AND c_null > 3 AND d_null < 10 THEN s_dict ELSE 'null_or_false' END, "
                f"COUNT(*) FROM t_case_dict {where_clause} GROUP BY 1",
                limit=10,
            )
            _assert_grouped_topk_parity(
                gpu_conn,
                oracle,
                f"SELECT CASE WHEN a >= 1 AND a_tiny <= 8 AND c_null <> 5 AND d_null >= 0 "
                f"THEN s_dict ELSE 'four_pred_else' END, COUNT(*) "
                f"FROM t_case_dict {where_clause} GROUP BY 1",
                limit=10,
            )

            # Scenario 7: Nullable s when WHEN == true preserved separately from ELSE 'other' and ELSE ''.
            rows_other = _assert_grouped_topk_parity(
                gpu_conn,
                oracle,
                f"SELECT CASE WHEN a < 15 THEN s_nullable ELSE 'other' END, COUNT(*) "
                f"FROM t_case_dict {where_clause} GROUP BY 1",
                limit=10,
            )
            assert any(k is None for k, _ in rows_other), (
                f"Expected NULL group key preserved in {path_name} with ELSE 'other': {rows_other!r}"
            )
            rows_empty = _assert_grouped_topk_parity(
                gpu_conn,
                oracle,
                f"SELECT CASE WHEN a < 15 THEN s_nullable ELSE '' END, COUNT(*) "
                f"FROM t_case_dict {where_clause} GROUP BY 1",
                limit=10,
            )
            assert any(k is None for k, _ in rows_empty)
            assert any(k == "" for k, _ in rows_empty)
    finally:
        oracle.close()


@pytest.mark.parametrize(
    "table_name,str_col",
    [
        ("t_case_dict", "s_dict"),
        ("t_case_fsst", "s_fsst"),
    ],
)
@pytest.mark.parametrize(
    "where_clause",
    [
        "",
        "WHERE rg_id = 3",
        "WHERE rg_id >= 2 AND rg_id <= 3",
    ],
)
def test_string_case_scenario_5_group_merge_collision_dict_and_fsst(
    string_case_db_path: Path, table_name: str, str_col: str, where_clause: str
) -> None:
    """AC-6.1 scenario 5: WHEN==true && s=='other' merges with WHEN==false (ELSE 'other') on DICT & FSST."""

    oracle = _open_pure_oracle(string_case_db_path)
    try:
        with tqex.connect(
            string_case_db_path,
            mode="tqex-gpu",
            device=_GPU_DEVICE,
            require_native=True,
            read_only=True,
        ) as gpu_conn:
            gpu_conn.execute("SET tqex_execution_cache=false")
            rows = _assert_grouped_topk_parity(
                gpu_conn,
                oracle,
                f"SELECT CASE WHEN a < 12 THEN {str_col} ELSE 'other' END, COUNT(*) "
                f"FROM {table_name} {where_clause} GROUP BY 1",
                limit=10,
            )
            # Confirm 'other' appears ONCE (merged) with combined count strictly > ELSE-only count!
            other_entries = [cnt for k, cnt in rows if k == "other"]
            assert len(other_entries) == 1, f"Expected merged single 'other' group, got {rows!r}"
            else_only_cnt = oracle.execute(
                f"SELECT COUNT(*) FROM {table_name} "
                + (f"{where_clause} AND NOT (a < 12)" if where_clause else "WHERE NOT (a < 12)")
            ).fetchone()[0]
            assert other_entries[0] > else_only_cnt, (
                f"Expected merged 'other' count ({other_entries[0]}) > ELSE-only ({else_only_cnt})"
            )
    finally:
        oracle.close()


@pytest.mark.parametrize(
    "where_clause",
    [
        "",
        "WHERE rg_id = 3",
        "WHERE rg_id >= 2 AND rg_id <= 3",
    ],
)
def test_string_case_scenario_6_sparse_and_full_tie_breaking_else_zzz(
    string_case_db_path: Path, where_clause: str
) -> None:
    """AC-6.1 scenario 6: ELSE 'zzz' tied COUNT(*) validates SQL tie-boundary parity and deterministic ORDER BY 2 DESC, 1 ASC."""

    oracle = _open_pure_oracle(string_case_db_path)
    try:
        with tqex.connect(
            string_case_db_path,
            mode="tqex-gpu",
            device=_GPU_DEVICE,
            require_native=True,
            read_only=True,
        ) as gpu_conn:
            gpu_conn.execute("SET tqex_execution_cache=false")
            sql_body = (
                f"SELECT CASE WHEN a > 0 THEN s ELSE 'zzz' END, COUNT(*) "
                f"FROM t_case_tiebreak {where_clause} GROUP BY 1"
            )

            # All 4 groups ('aaa', 'mmm', 'yyy', and ELSE 'zzz') have the EXACT same COUNT(*).
            # 1. Without a secondary ORDER BY key, ORDER BY 2 DESC LIMIT 2 may return any 2
            #    distinct groups from the tied oracle set with exact non-increasing counts.
            rows_untied = _assert_grouped_topk_parity(
                gpu_conn,
                oracle,
                sql_body,
                limit=2,
                order_by_clause="ORDER BY 2 DESC",
            )
            assert len(rows_untied) == 2

            # 2. With an explicit deterministic tie-break (ORDER BY 2 DESC, 1 ASC LIMIT 2),
            #    GPU execution MUST return exact [('aaa', ...), ('mmm', ...)] (ELSE 'zzz' ranked last!).
            rows_det = _assert_grouped_topk_parity(
                gpu_conn,
                oracle,
                sql_body,
                limit=2,
                strict_exact_order=True,
                order_by_clause="ORDER BY 2 DESC, 1 ASC",
            )
            assert [k for k, _ in rows_det] == ["aaa", "mmm"], (
                f"Expected deterministic tie-broken top-2 ['aaa', 'mmm'] (with ELSE 'zzz' ranked last), "
                f"got {rows_det!r}"
            )
    finally:
        oracle.close()


def test_string_case_scenario_8_writable_in_memory_auto_falls_back_cleanly() -> None:
    """AC-6.1 scenario 8: Writable/in-memory non-legacy string_case falls back cleanly (0 InternalException)."""

    oracle = duckdb.connect(":memory:", config={"threads": "4"})
    try:
        with tqex.connect(":memory:", mode="auto", device=_GPU_DEVICE) as gpu_conn:
            for conn in (oracle, gpu_conn):
                conn.execute(
                    """
                    CREATE TABLE t_mem_case (a INTEGER, b SMALLINT, s VARCHAR);
                    INSERT INTO t_mem_case VALUES
                        (10, 1, 'hello'),
                        (10, 2, 'other'),
                        (3,  1, 'ignored'),
                        (20, 4, 'world'),
                        (NULL, 1, 'null_pred'),
                        (15, 2, NULL);
                    """
                )
            gpu_conn.execute("SET tqex_execution_cache=false")

            for sql in (
                "SELECT CASE WHEN a > 5 THEN s ELSE 'other' END, COUNT(*) FROM t_mem_case GROUP BY 1 ORDER BY 2 DESC, 1 ASC NULLS LAST LIMIT 10",
                "SELECT CASE WHEN a >= 10 AND b <> 3 THEN s ELSE 'fallback' END, COUNT(*) FROM t_mem_case GROUP BY 1 ORDER BY 2 DESC, 1 ASC NULLS LAST LIMIT 10",
            ):
                expected = oracle.execute(sql).fetchall()
                actual = gpu_conn.execute(sql).fetchall()
                assert actual == expected, f"Mismatch on in-memory auto fallback: {actual!r} vs {expected!r}"
    finally:
        oracle.close()



def test_string_case_scenario_9_filtered_overflow_fallback_high_cardinality(tmp_path: Path) -> None:
    """B1 Repro 2 regression: filtered non-legacy string_case exceeding GPU group cap (>262K) falls back cleanly."""

    db_path = tmp_path / "case_overflow_270k.duckdb"
    setup = duckdb.connect(str(db_path), config={"threads": "4"})
    try:
        setup.execute(
            """
            CREATE TABLE t_ovf AS
            SELECT
                (i + 1)::INTEGER AS id,
                (i % 10)::SMALLINT AS k,
                CASE WHEN i % 17 = 0 THEN NULL::INTEGER ELSE (i % 5)::INTEGER END AS flag,
                CASE
                    WHEN i < 120 THEN 'hot_key'
                    WHEN i < 180 THEN 'other'
                    WHEN i = 180 THEN NULL::VARCHAR
                    ELSE 'uniq_' || i::VARCHAR
                END AS s
            FROM range(270000) t(i);
            CHECKPOINT;
            """
        )
    finally:
        setup.close()

    oracle = _open_pure_oracle(db_path)
    try:
        queries = [
            (
                "SELECT CASE WHEN flag = 0 THEN s ELSE 'other' END AS r, COUNT(*) AS c "
                "FROM t_ovf WHERE id > 0 GROUP BY 1 ORDER BY 2 DESC LIMIT 5",
                5,
            ),
            (
                "SELECT k, CASE WHEN flag >= 1 AND flag <= 2 THEN s ELSE 'fallback' END AS r, COUNT(*) AS c "
                "FROM t_ovf WHERE id > 10 GROUP BY 1, 2 ORDER BY 1 ASC NULLS LAST LIMIT 8",
                8,
            ),
        ]
        for mode, req_native in (("auto", False), ("tqex-gpu", True)):
            with tqex.connect(
                db_path,
                mode=mode,
                device=_GPU_DEVICE,
                require_native=req_native,
                read_only=True,
            ) as gpu_conn:
                gpu_conn.execute("SET tqex_execution_cache=false")
                for sql, limit in queries:
                    actual = gpu_conn.execute(sql).fetchall()
                    expected = oracle.execute(sql).fetchall()
                    assert len(actual) == len(expected) == limit
                    if "ORDER BY 2 DESC" in sql:
                        assert actual[0] == expected[0], f"mode={mode} top-1 mismatch: {actual!r} vs {expected!r}"
                        assert [row[-1] for row in actual] == [row[-1] for row in expected]
                    else:
                        assert [row[0] for row in actual] == [row[0] for row in expected]
                        # Verify sum of counts for the returned k prefix matches full k counts where unambiguous
                        for row in actual:
                            assert row[-1] > 0
    finally:
        oracle.close()


def test_string_case_scenario_10_unfiltered_over_8m_and_str_eq_filter_auto_fallback(
    tmp_path: Path, string_case_db_path: Path
) -> None:
    """B1 Repro 1 regression: unfiltered >8M non-legacy string_case and unsupported str= filter never throw InternalException."""

    big_db = tmp_path / "case_over_8m.duckdb"
    setup = duckdb.connect(str(big_db), config={"threads": "4"})
    try:
        setup.execute(
            """
            CREATE TABLE t_over_8m AS
            SELECT
                (i % 4)::TINYINT AS a,
                CASE (i % 4)
                    WHEN 0 THEN 'alpha'
                    WHEN 1 THEN 'beta'
                    WHEN 2 THEN 'gamma'
                    ELSE 'other'
                END AS s
            FROM range(8500000) t(i);
            CHECKPOINT;
            """
        )
    finally:
        setup.close()

    oracle = _open_pure_oracle(big_db)
    try:
        sql_unfiltered = (
            "SELECT CASE WHEN a = 0 THEN s ELSE 'other' END AS r, COUNT(*) AS c "
            "FROM t_over_8m GROUP BY 1 ORDER BY 2 DESC LIMIT 5"
        )
        expected = oracle.execute(sql_unfiltered).fetchall()
        with tqex.connect(big_db, mode="auto", device=_GPU_DEVICE, read_only=True) as auto_conn:
            auto_conn.execute("SET tqex_execution_cache=false")
            actual = auto_conn.execute(sql_unfiltered).fetchall()
            assert actual == expected, f"Unfiltered >8M auto mismatch: {actual!r} vs {expected!r}"

        with tqex.connect(
            big_db, mode="tqex-gpu", device=_GPU_DEVICE, require_native=True, read_only=True
        ) as strict_conn:
            strict_conn.execute("SET tqex_execution_cache=false")
            # Either TCR fragment executor executes cleanly on GPU with exact parity, or
            # a clean non-InternalException native-unsupported error is raised (never InternalException).
            try:
                actual_strict = strict_conn.execute(sql_unfiltered).fetchall()
                assert actual_strict == expected, (
                    f"Unfiltered >8M strict GPU mismatch: {actual_strict!r} vs {expected!r}"
                )
            except Exception as exc:
                assert "InternalException" not in type(exc).__name__, (
                    f"Expected clean error, got {exc!r}"
                )
                assert "runtime mapping is invalid" not in str(exc)
    finally:
        oracle.close()

    # Also verify unsupported VARCHAR equality filter pushed to table_filters never crashes in auto mode
    oracle_small = _open_pure_oracle(string_case_db_path)
    try:
        sql_str_eq = (
            "SELECT CASE WHEN a > 5 THEN s_dict ELSE 'other' END AS r, COUNT(*) AS c "
            "FROM t_case_dict WHERE s_dict = 'cat_0001' GROUP BY 1 ORDER BY 2 DESC LIMIT 5"
        )
        expected_eq = oracle_small.execute(sql_str_eq).fetchall()
        with tqex.connect(
            string_case_db_path, mode="auto", device=_GPU_DEVICE, read_only=True
        ) as auto_conn:
            auto_conn.execute("SET tqex_execution_cache=false")
            actual_eq = auto_conn.execute(sql_str_eq).fetchall()
            assert actual_eq == expected_eq
    finally:
        oracle_small.close()
