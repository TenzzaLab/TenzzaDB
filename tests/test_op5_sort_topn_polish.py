# SPDX-License-Identifier: Apache-2.0
"""End-to-end DuckDB 1.3.0 SQL parity tests for OP5 Sort & Top-N polish (DS=0 & DS=1).

Covers:
  1. Multi-key narrow fixed sorts & Top-N (BOOLEAN, TINYINT, SMALLINT, INTEGER,
     FLOAT, DOUBLE, BIGINT) with mixed ASC/DESC, NULLS FIRST/LAST, -0.0/+0.0,
     NaN, +/-Inf, and NULLs.
  2. Slimmer VARCHAR sort & Top-N across all length tiers (max_len == 0, <= 7,
     8..12, > 12 shared 7B & 12B prefixes) with secondary keys.
  3. Top-N with ties right at rank K + OFFSET, DESC, NULLS FIRST/LAST, sparse
     WHERE filter (< target active rows/block), and massive primary-key ties.
  4. Wide-key (> 8 keys: 10, 12, and 18 > TENZZA_SORT_MAX_KEYS=16) ORDER BY
     (adjacent narrow fixed-key packing) AND ORDER BY ... LIMIT K OFFSET M
     (exact 2-stage prefix Top-K with prefix ties at rank K + OFFSET broken by
     keys 8..17, NULL boundary values, -0.0/+0.0, NaN, and 100%-tied prefix
     fallback to CompactWideSortKeys).
  5. Filtered wide-payload tables where multi_key_filtered is bypassed (18-key
     wide sort & INTERVAL sort key over filtered wide VARCHAR payload columns),
     verifying sort-key-only compaction parity, 0 CPU fallbacks, and 0 evictions.
"""

from __future__ import annotations

import math
import os
from pathlib import Path
import re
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
    reason="OP5 end-to-end Sort/TopN SQL suite requires a CUDA or ROCm/HIP GPU",
)


def _cell_equal(a: Any, b: Any) -> bool:
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, float) and isinstance(b, float):
        if math.isnan(a) and math.isnan(b):
            return True
        if a == 0.0 and b == 0.0:
            return True
        return a == b
    return a == b


def _assert_rows_equal(
    actual: list[tuple[Any, ...]],
    expected: list[tuple[Any, ...]],
    ctx: str,
) -> None:
    assert len(actual) == len(expected), (
        f"{ctx}: row count mismatch {len(actual)} != {len(expected)}"
    )
    for idx, (ra, re_row) in enumerate(zip(actual, expected)):
        assert len(ra) == len(re_row), f"{ctx}: col count mismatch at row {idx}"
        for c, (va, vb) in enumerate(zip(ra, re_row)):
            assert _cell_equal(va, vb), (
                f"{ctx}: mismatch at row {idx} col {c}: actual={va!r} expected={vb!r}\n"
                f"  actual row  : {ra!r}\n"
                f"  expected row: {re_row!r}"
            )


@pytest.fixture(scope="module")
def op5_db_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    db_path = tmp_path_factory.mktemp("op5_sort_db") / "op5_sort.duckdb"
    con = duckdb.connect(str(db_path), config={"threads": 2})
    try:
        # 75,000-row table (> kTopKMinRows = 65536) for fixed, float, varchar, sparse filter, and tie tests
        con.execute(
            """
            CREATE TABLE sort_main AS
            SELECT
                i::INTEGER AS id,
                CASE WHEN i % 11 = 0 THEN NULL ELSE (i % 2 = 0) END AS b_col,
                CASE WHEN i % 9 = 0 THEN NULL ELSE ((i % 9) - 4)::TINYINT END AS i8_col,
                CASE WHEN i % 13 = 0 THEN NULL ELSE ((i % 23) - 11)::SMALLINT END AS i16_col,
                CASE
                    WHEN i < 30 THEN i::INTEGER
                    WHEN i < 230 THEN 50::INTEGER
                    WHEN i % 17 = 0 THEN NULL
                    ELSE (100 + ((i * 2654435761) % 50000))::INTEGER
                END AS tie_i32,
                CASE
                    WHEN i % 19 = 0 THEN NULL
                    WHEN i % 1000 = 1 THEN CAST('NaN' AS FLOAT)
                    WHEN i % 1000 = 2 THEN CAST('-Infinity' AS FLOAT)
                    WHEN i % 1000 = 3 THEN CAST('Infinity' AS FLOAT)
                    WHEN i % 1000 = 4 THEN CAST(-0.0 AS FLOAT)
                    WHEN i % 1000 = 5 THEN CAST(0.0 AS FLOAT)
                    ELSE (((i * 37) % 200) - 100)::FLOAT / 3.0::FLOAT
                END AS f32_col,
                CASE
                    WHEN i % 29 = 0 THEN NULL
                    WHEN i < 15 THEN CAST('-Infinity' AS DOUBLE)
                    WHEN i < 30 THEN CAST(-0.0 AS DOUBLE)
                    WHEN i < 45 THEN CAST(0.0 AS DOUBLE)
                    WHEN i < 60 THEN CAST('Infinity' AS DOUBLE)
                    WHEN i < 75 THEN CAST('NaN' AS DOUBLE)
                    ELSE (((i * 101) % 10000) - 5000)::DOUBLE / 7.0
                END AS f64_col,
                CASE WHEN i % 3 = 0 THEN NULL ELSE '' END AS s_empty,
                CASE
                    WHEN i % 13 = 0 THEN NULL
                    WHEN i % 7 = 0 THEN ''
                    ELSE 's7_' || chr((97 + (i % 4))::INTEGER) || chr((97 + ((i // 4) % 4))::INTEGER)
                END AS s_le7,
                CASE
                    WHEN i % 17 = 0 THEN NULL
                    WHEN i % 5 = 0 THEN 'same7__'
                    ELSE 'same7__' || chr((97 + (i % 5))::INTEGER) || chr((97 + ((i // 5) % 5))::INTEGER) || chr((97 + ((i // 25) % 3))::INTEGER)
                END AS s_8_12,
                CASE
                    WHEN i % 23 = 0 THEN NULL
                    WHEN i < 40 THEN '0000000_same12_' || lpad((40 - i)::VARCHAR, 3, '0')
                    ELSE 'prefix_12_by' || chr((97 + (i % 6))::INTEGER) || '_long_tail_' || lpad((i % 97)::VARCHAR, 3, '0')
                END AS s_gt12,
                CASE
                    WHEN i >= 72000 AND (i % 40 = 0) THEN (i - 72000) // 120
                    ELSE 5000 + (i % 2000)
                END AS sparse_key,
                (i < 70000 AND (i % 512 = 0)) OR (i >= 72000 AND (i % 40 = 0)) AS sparse_flag,
                777::BIGINT AS all_tie_k0,
                INTERVAL (i % 100) DAY AS iv_col,
                repeat('PAYLOAD_' || (i % 10)::VARCHAR || '_', 12) AS wide_p1,
                repeat('SECOND__' || (i % 10)::VARCHAR || '_', 12) AS wide_p2
            FROM range(75000) t(i);
            """
        )

        # Wide 18-key table (> 8 and > TENZZA_SORT_MAX_KEYS=16) for packing + 2-stage prefix Top-K
        con.execute(
            """
            CREATE TABLE sort_wide18 AS
            SELECT
                i::INTEGER AS id,
                CASE WHEN i < 40 THEN 0::TINYINT WHEN i < 200 THEN 1::TINYINT WHEN i % 19 = 0 THEN NULL ELSE ((i % 7) + 2)::TINYINT END AS k0,
                CASE WHEN i < 200 THEN 10::SMALLINT WHEN i % 17 = 0 THEN NULL ELSE ((i % 11) - 5)::SMALLINT END AS k1,
                CASE WHEN i < 200 THEN 20::INTEGER WHEN i % 13 = 0 THEN NULL ELSE ((i % 13) - 6)::INTEGER END AS k2,
                CASE WHEN i < 200 THEN true WHEN i % 11 = 0 THEN NULL ELSE (i % 2 = 0) END AS k3,
                CASE WHEN i < 200 THEN 'tied_str' WHEN i % 23 = 0 THEN NULL ELSE 'str_' || (i % 17)::VARCHAR END AS k4,
                CASE WHEN i < 200 THEN CAST(-0.0 AS DOUBLE) WHEN i % 31 = 0 THEN CAST('NaN' AS DOUBLE) WHEN i % 29 = 0 THEN NULL ELSE ((i % 19) - 9)::DOUBLE END AS k5,
                CASE WHEN i < 200 THEN 30::SMALLINT ELSE ((i % 5) + 1)::SMALLINT END AS k6,
                CASE WHEN i < 200 THEN 40::TINYINT ELSE (i % 4)::TINYINT END AS k7,
                -- Keys 8..17 break ties on prefix k0..k7!
                ((i * 13) % 37)::INTEGER AS k8,
                ((i * 17) % 29)::SMALLINT AS k9,
                CASE WHEN i % 7 = 0 THEN NULL ELSE ((i * 19) % 23)::TINYINT END AS k10,
                (i % 2 = 1) AS k11,
                ((i * 23) % 41)::INTEGER AS k12,
                'tail_' || lpad(((i * 29) % 53)::VARCHAR, 2, '0') AS k13,
                ((i * 31) % 19)::BIGINT AS k14,
                CASE WHEN i % 9 = 0 THEN NULL ELSE ((i * 37) % 17)::FLOAT END AS k15,
                ((i * 41) % 13)::SMALLINT AS k16,
                (75000 - i)::INTEGER AS k17,
                1::TINYINT AS const0,
                repeat('WIDE_PAYLOAD_' || (i % 10)::VARCHAR || '_', 10) AS payload_vc
            FROM range(70000) t(i);
            """
        )
    finally:
        con.close()
    return db_path


def _run_dual_mode_queries(db_path: Path, queries: list[tuple[str, str]]) -> None:
    cpu_con = duckdb.connect(str(db_path), read_only=True, config={"threads": 2})
    try:
        expected_map = {name: cpu_con.execute(sql).fetchall() for name, sql in queries}
    finally:
        cpu_con.close()

    gpu_con = tenzza.connect(str(db_path), device=_GPU_DEVICE, read_only=True)
    try:
        for ds in (False, True):
            gpu_con.execute(
                f"SET tenzza_disable_specializations = {'true' if ds else 'false'}"
            )
            mode = f"DS={1 if ds else 0}"
            for name, sql in queries:
                st_before = tenzza.status(gpu_con)
                ev_before = int(tenzza.storage_stats(gpu_con).get("eviction_count", 0))
                actual = gpu_con.execute(sql).fetchall()
                st_after = tenzza.status(gpu_con)
                ev_after = int(tenzza.storage_stats(gpu_con).get("eviction_count", 0))
                fb_delta = int(st_after.get("cpu_fallback_executions", 0)) - int(
                    st_before.get("cpu_fallback_executions", 0)
                )
                nat_delta = int(st_after.get("native_query_executions", 0)) - int(
                    st_before.get("native_query_executions", 0)
                )
                assert nat_delta >= 1, f"{mode}/{name}: query did not execute natively on GPU"
                assert fb_delta == 0, f"{mode}/{name}: unexpected CPU fallback ({fb_delta})"
                assert ev_after - ev_before == 0, (
                    f"{mode}/{name}: unexpected VRAM eviction ({ev_after - ev_before})"
                )
                _assert_rows_equal(actual, expected_map[name], f"{mode}/{name}")
    finally:
        gpu_con.close()


def test_multi_key_narrow_fixed_and_float_order_dual_mode(op5_db_path: Path) -> None:
    queries = [
        (
            "narrow_4key_full_order",
            """
            SELECT id, b_col, i8_col, i16_col, tie_i32
            FROM sort_main
            WHERE id < 5000
            ORDER BY b_col DESC NULLS FIRST, i8_col ASC NULLS LAST,
                     i16_col DESC NULLS LAST, tie_i32 ASC NULLS FIRST, id ASC
            """,
        ),
        (
            "float_f32_f64_specials_topn",
            """
            SELECT id, f64_col, f32_col
            FROM sort_main
            ORDER BY f64_col ASC NULLS LAST, f32_col DESC NULLS FIRST, id ASC
            LIMIT 40 OFFSET 20
            """,
        ),
        (
            "float_desc_nulls_first_topn",
            """
            SELECT id, f64_col, tie_i32
            FROM sort_main
            ORDER BY f64_col DESC NULLS FIRST, tie_i32 ASC NULLS LAST, id ASC
            LIMIT 35 OFFSET 15
            """,
        ),
    ]
    _run_dual_mode_queries(op5_db_path, queries)


def test_varchar_length_tiers_and_topn_dual_mode(op5_db_path: Path) -> None:
    queries = [
        (
            "vc_max_len_0",
            """
            SELECT id, s_empty, i16_col
            FROM sort_main
            WHERE id < 6000
            ORDER BY s_empty ASC NULLS FIRST, i16_col DESC NULLS LAST, id ASC
            """,
        ),
        (
            "vc_max_len_le7",
            """
            SELECT id, s_le7, i8_col
            FROM sort_main
            WHERE id < 6000
            ORDER BY s_le7 DESC NULLS LAST, i8_col ASC NULLS FIRST, id ASC
            """,
        ),
        (
            "vc_max_len_8_12",
            """
            SELECT id, s_8_12, i16_col
            FROM sort_main
            WHERE id < 6000
            ORDER BY s_8_12 ASC NULLS LAST, i16_col ASC NULLS FIRST, id ASC
            """,
        ),
        (
            "vc_max_len_gt12_full",
            """
            SELECT id, s_gt12, i16_col
            FROM sort_main
            WHERE id < 6000
            ORDER BY s_gt12 DESC NULLS FIRST, i16_col DESC NULLS LAST, id ASC
            """,
        ),
        (
            "vc_max_len_gt12_topn",
            """
            SELECT id, s_gt12, i16_col
            FROM sort_main
            ORDER BY s_gt12 ASC NULLS LAST, i16_col DESC NULLS FIRST, id ASC
            LIMIT 30 OFFSET 15
            """,
        ),
    ]
    _run_dual_mode_queries(op5_db_path, queries)


def test_topk_ties_offset_nulls_and_sparse_filter_dual_mode(op5_db_path: Path) -> None:
    queries = [
        (
            "topk_ties_at_k_plus_offset",
            """
            SELECT id, tie_i32, i16_col
            FROM sort_main
            ORDER BY tie_i32 ASC NULLS LAST, i16_col DESC NULLS FIRST, id ASC
            LIMIT 25 OFFSET 35
            """,
        ),
        (
            "topk_desc_nulls_first_cross_rank",
            """
            SELECT id, tie_i32, i8_col
            FROM sort_main
            ORDER BY tie_i32 DESC NULLS FIRST, i8_col ASC NULLS LAST, id ASC
            LIMIT 30 OFFSET 25
            """,
        ),
        (
            "topk_sparse_filter_blocks",
            """
            SELECT id, sparse_key, i16_col
            FROM sort_main
            WHERE sparse_flag
            ORDER BY sparse_key ASC NULLS LAST, i16_col DESC NULLS LAST, id ASC
            LIMIT 25 OFFSET 20
            """,
        ),
        (
            "topk_all_tie_primary_cascade",
            """
            SELECT id, all_tie_k0, tie_i32, i16_col
            FROM sort_main
            ORDER BY all_tie_k0 ASC, tie_i32 ASC NULLS FIRST, i16_col DESC NULLS LAST, id ASC
            LIMIT 20 OFFSET 15
            """,
        ),
    ]
    _run_dual_mode_queries(op5_db_path, queries)


def test_wide_keys_packing_and_two_stage_prefix_topk_dual_mode(op5_db_path: Path) -> None:
    queries = [
        (
            "wide_18_narrow_pack_full_order",
            """
            SELECT id, k0, k1, k2, k3, k6, k7, k8, k9, k10, k11, k12, k16
            FROM sort_wide18
            WHERE id < 3000
            ORDER BY k0 ASC NULLS LAST, k1 DESC NULLS FIRST, k2 ASC NULLS LAST,
                     k3 DESC NULLS FIRST, k6 ASC NULLS LAST, k7 DESC NULLS LAST,
                     k8 ASC, k9 DESC, k10 ASC NULLS FIRST, k11 DESC, k12 ASC, k16 DESC,
                     k0 DESC, k1 ASC, k2 DESC, k3 ASC, k6 DESC, id ASC
            """,
        ),
        (
            "wide_18_prefix_topk_ties_at_boundary_broken_by_tail",
            """
            SELECT id, k0, k4, k5, k8, k17
            FROM sort_wide18
            ORDER BY k0 ASC NULLS LAST, k1 ASC NULLS LAST, k2 ASC NULLS LAST,
                     k3 DESC NULLS LAST, k4 ASC NULLS LAST, k5 ASC NULLS LAST,
                     k6 ASC NULLS LAST, k7 ASC NULLS LAST,
                     const0 ASC, const0 DESC, const0 ASC, const0 DESC,
                     const0 ASC, const0 DESC, const0 ASC, const0 DESC,
                     k8 DESC NULLS FIRST, k17 ASC
            LIMIT 30 OFFSET 35
            """,
        ),
        (
            "wide_18_gt_max_keys_prefix_topk_with_nulls_and_nan",
            """
            SELECT id, k0, k4, k5, k8, k13, k15, k17
            FROM sort_wide18
            ORDER BY k0 ASC NULLS FIRST, k1 DESC NULLS LAST, k2 ASC NULLS FIRST,
                     k3 ASC NULLS LAST, k4 DESC NULLS FIRST, k5 DESC NULLS LAST,
                     k6 ASC NULLS LAST, k7 DESC NULLS LAST, k8 ASC, k9 DESC,
                     k10 ASC NULLS FIRST, k11 DESC, k12 ASC, k13 DESC, k14 ASC,
                     k15 DESC NULLS FIRST, k16 ASC, k17 ASC
            LIMIT 25 OFFSET 20
            """,
        ),
        (
            "wide_18_all_prefix16_tied_fallback_to_compact",
            """
            SELECT id, k8, k9, k10
            FROM sort_wide18
            ORDER BY const0 ASC, const0 DESC, const0 ASC, const0 DESC,
                     const0 ASC, const0 DESC, const0 ASC, const0 DESC,
                     const0 ASC, const0 DESC, const0 ASC, const0 DESC,
                     const0 ASC, const0 DESC, const0 ASC, const0 DESC,
                     k8 ASC, k9 DESC, id ASC
            LIMIT 20 OFFSET 10
            """,
        ),
    ]
    _run_dual_mode_queries(op5_db_path, queries)


def test_filtered_wide_payload_key_only_compaction_dual_mode(op5_db_path: Path) -> None:
    queries = [
        (
            "filtered_wide_18_key_only_compaction",
            """
            SELECT id, payload_vc, k0, k8, k17
            FROM sort_wide18
            WHERE (id % 5 = 0)
            ORDER BY k0 ASC NULLS LAST, k1 ASC NULLS LAST, k2 ASC NULLS LAST,
                     k3 DESC NULLS LAST, k4 ASC NULLS LAST, k5 ASC NULLS LAST,
                     k6 ASC NULLS LAST, k7 ASC NULLS LAST, k8 DESC, k9 ASC,
                     k10 DESC NULLS FIRST, k11 ASC, k12 DESC, k13 ASC, k14 DESC,
                     k15 ASC NULLS LAST, k16 DESC, k17 ASC
            LIMIT 25 OFFSET 10
            """,
        ),
        (
            "filtered_interval_key_wide_payload_compaction",
            """
            SELECT id, iv_col, wide_p1, wide_p2
            FROM sort_main
            WHERE (id % 7 = 0)
            ORDER BY iv_col DESC NULLS LAST, tie_i32 ASC NULLS FIRST, id ASC
            LIMIT 30 OFFSET 15
            """,
        ),
        (
            "filtered_wide_18_empty_result",
            """
            SELECT id, payload_vc, k0, k8, k17
            FROM sort_wide18
            WHERE id < 0
            ORDER BY k0 ASC NULLS LAST, k1 ASC NULLS LAST, k2 ASC NULLS LAST,
                     k3 DESC NULLS LAST, k4 ASC NULLS LAST, k5 ASC NULLS LAST,
                     k6 ASC NULLS LAST, k7 ASC NULLS LAST, k8 DESC, k9 ASC,
                     k10 DESC NULLS FIRST, k11 ASC, k12 DESC, k13 ASC, k14 DESC,
                     k15 ASC NULLS LAST, k16 DESC, k17 ASC
            LIMIT 25 OFFSET 10
            """,
        ),
        (
            "filtered_interval_key_empty_result",
            """
            SELECT id, iv_col, wide_p1, wide_p2
            FROM sort_main
            WHERE id < 0
            ORDER BY iv_col DESC NULLS LAST, tie_i32 ASC NULLS FIRST, id ASC
            LIMIT 30 OFFSET 15
            """,
        ),
    ]
    _run_dual_mode_queries(op5_db_path, queries)
