# SPDX-License-Identifier: Apache-2.0
"""End-to-end DuckDB 1.3.0 parity & GPU telemetry tests for OP1 scan/filter/expr polish:
  - CTA-SMEM cooperative FOR_BP / UNCOMPRESSED decoding on multi-RG .tzdb tables
  - Column-Load CSE + bytecode pattern-fused integer IN / NOT IN / NOT(IN)
  - Compressed-direct large-K (>8) IN / NOT IN without flat unpack
  - Mode F0 fused popcount propagation to COUNT(*) (exact parity in BOTH DS=0 and DS=1)
"""

from __future__ import annotations

import os
from pathlib import Path
import re
import sys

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
    reason="OP1 scan/filter/expr end-to-end suite requires a CUDA or ROCm/HIP GPU",
)

N_ROWS = 262_144 + 137  # 4 full 65,536 RGs + 137-row tail RG


@pytest.fixture(scope="module")
def op1_tzdb_pair(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    base = tmp_path_factory.mktemp("op1_scan_expr")
    ref_db = base / "ref.db"
    tz_db = base / "tz.db"

    con = duckdb.connect(str(ref_db), config={"threads": "2"})
    try:
        con.execute(
            f"""
            CREATE TABLE events AS
            SELECT
                i::BIGINT AS id,
                ((i * 37) % 1000)::INTEGER AS send_timing,
                (((i * 13) % 15) - 3)::SMALLINT AS trafic_src,
                ((i * 7) % 40)::SMALLINT AS os_id,
                CASE WHEN i % 17 = 0 THEN NULL ELSE (((i * 11) % 30) - 5)::SMALLINT END AS nullable_src,
                CASE WHEN i % 19 = 0 THEN NULL ELSE (((i * 23) % 200) - 100)::TINYINT END AS tiny_code,
                ((i * 29) % 50000)::INTEGER AS wide_code,
                ((i * 17) % 120)::USMALLINT AS u16_code,
                CASE
                    WHEN i % 101 = 0 THEN CAST('-9223372036854775808' AS BIGINT)
                    WHEN i % 101 = 1 THEN 9223372036854775805::BIGINT
                    WHEN i % 101 = 2 THEN 9223372036854775807::BIGINT
                    WHEN i % 101 = 3 THEN NULL::BIGINT
                    ELSE ((i * 73) % 1000)::BIGINT
                END AS i64_edge
            FROM range({N_ROWS}) t(i)
            """
        )
    finally:
        con.close()

    sh = duckdb.connect(str(tz_db), config={"threads": "2"})
    try:
        ref_cols = duckdb.connect(str(ref_db), read_only=True, config={"threads": "2"})
        try:
            cols = ref_cols.execute("DESCRIBE events").fetchall()
        finally:
            ref_cols.close()
        col_defs = ", ".join(
            f'"{c[0]}" {c[1]}' + (" NOT NULL" if c[2] == "NO" else "") for c in cols
        )
        sh.execute(f"CREATE TABLE events ({col_defs})")
        sh.execute("CHECKPOINT")
    finally:
        sh.close()

    tzdb_path = tz_db.with_suffix(".tzdb")
    writer = tenzza.connect(str(ref_db), mode="auto", device=_GPU_DEVICE, cpu_threads=2)
    try:
        writer.execute(
            f"COPY (SELECT * FROM events) TO '{tzdb_path}' (FORMAT tenzza, RG_SIZE 65536)"
        )
    finally:
        writer.close()
    return ref_db, tz_db


QUERIES = [
    ("for_bp_gt_count", "SELECT COUNT(*) FROM events WHERE send_timing > 0"),
    ("for_bp_eq_count", "SELECT COUNT(*) FROM events WHERE trafic_src = 0"),
    (
        "small_in_neg_base",
        "SELECT COUNT(*) FROM events WHERE trafic_src IN (-1, 0, 1, 2, 3, 6)",
    ),
    ("small_not_in", "SELECT COUNT(*) FROM events WHERE os_id NOT IN (0, 1, 2)"),
    (
        "not_wrapped_in",
        "SELECT COUNT(*) FROM events WHERE NOT (os_id IN (0, 1, 2))",
    ),
    (
        "multi_clause_cse_and_not_in",
        "SELECT COUNT(*) FROM events WHERE send_timing > 0 AND os_id NOT IN (0, 1, 2) AND trafic_src IN (-1, 0, 1, 2, 3, 6)",
    ),
    (
        "nullable_in_3vl",
        "SELECT COUNT(*) FROM events WHERE nullable_src IN (-1, 0, 1, 2, NULL)",
    ),
    (
        "nullable_not_in_3vl",
        "SELECT COUNT(*) FROM events WHERE nullable_src NOT IN (0, 1, 2, NULL)",
    ),
    (
        "nullable_not_in_clean",
        "SELECT COUNT(*) FROM events WHERE nullable_src NOT IN (0, 1, 2)",
    ),
    (
        "dup_in_literals",
        "SELECT COUNT(*) FROM events WHERE trafic_src IN (0, 0, 1, 2, 2, 6)",
    ),
    (
        "wide_span_in",
        "SELECT COUNT(*) FROM events WHERE wide_code IN (0, 500, 12345, 49999)",
    ),
    (
        "tiny_int8_unaligned_filter",
        "SELECT COUNT(*), SUM(send_timing) FROM events WHERE tiny_code > 10 AND tiny_code NOT IN (11, 12, 13)",
    ),
    (
        "u16_in_filter",
        "SELECT COUNT(*) FROM events WHERE u16_code IN (0, 5, 10, 15, 20, 25)",
    ),
    (
        "large_k_in_smem_24",
        "SELECT COUNT(*) FROM events WHERE wide_code IN ("
        + ", ".join(str(k * 100) for k in range(24))
        + ")",
    ),
    (
        "large_k_not_in_smem_20",
        "SELECT COUNT(*) FROM events WHERE os_id NOT IN ("
        + ", ".join(str(k) for k in range(20))
        + ")",
    ),
    (
        "large_k_in_global_300",
        "SELECT COUNT(*) FROM events WHERE wide_code IN ("
        + ", ".join(str(k * 13) for k in range(300))
        + ")",
    ),
    (
        "multi_clause_or_same_col",
        "SELECT COUNT(*) FROM events WHERE trafic_src = -1 OR trafic_src = 0 OR trafic_src = 1 OR trafic_src = 2 OR trafic_src = 3 OR trafic_src = 6",
    ),
    (
        "proj_3vl_in_is_null_vs_false",
        "SELECT SUM(CASE WHEN (nullable_src IN (0, 1, 2)) IS NULL THEN 1 ELSE 0 END), "
        "SUM(CASE WHEN (nullable_src IN (0, 1, 2)) IS FALSE THEN 1 ELSE 0 END), "
        "SUM(CASE WHEN (nullable_src IN (0, 1, 2)) IS TRUE THEN 1 ELSE 0 END) FROM events",
    ),
    (
        "proj_3vl_not_in_is_null_vs_false",
        "SELECT SUM(CASE WHEN (NOT (nullable_src IN (0, 1, 2))) IS NULL THEN 1 ELSE 0 END), "
        "SUM(CASE WHEN (NOT (nullable_src IN (0, 1, 2))) IS FALSE THEN 1 ELSE 0 END), "
        "SUM(CASE WHEN (NOT (nullable_src IN (0, 1, 2))) IS TRUE THEN 1 ELSE 0 END) FROM events",
    ),
    (
        "proj_3vl_in_with_null_literal",
        "SELECT (nullable_src IN (0, 1, NULL)) AS v, COUNT(*) FROM events GROUP BY 1 ORDER BY 1 NULLS LAST",
    ),
    (
        "proj_3vl_not_in_with_null_literal",
        "SELECT (nullable_src NOT IN (0, 1, NULL)) AS v, COUNT(*) FROM events GROUP BY 1 ORDER BY 1 NULLS LAST",
    ),
    (
        "proj_3vl_rows_direct",
        "SELECT id, (nullable_src IN (0, 1, 2)) IS NULL, (NOT (nullable_src IN (0, 1, 2))) IS NULL, "
        "(nullable_src IN (0, 1, NULL)) FROM events WHERE id < 200 ORDER BY id",
    ),
    (
        "i64_max_boundary_in",
        "SELECT COUNT(*) FROM events WHERE i64_edge IN (9223372036854775805, 9223372036854775807)",
    ),
    (
        "i64_wide_span_min_max_in",
        "SELECT COUNT(*) FROM events WHERE i64_edge IN (CAST('-9223372036854775808' AS BIGINT), 9223372036854775807)",
    ),
]


@pytest.mark.parametrize("disable_spec", ["0", "1"])
def test_op1_end_to_end_sql_parity(
    op1_tzdb_pair: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
    disable_spec: str,
) -> None:
    ref_db, tz_db = op1_tzdb_pair
    monkeypatch.setenv("TENZZA_E5_FUSED_AGG_MIN_ROWS", "1024")
    monkeypatch.setenv("TENZZA_JIT_SYNC_COMPILE", "1")
    if disable_spec == "1":
        monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", "1")
    else:
        monkeypatch.delenv("TENZZA_DISABLE_SPECIALIZATIONS", raising=False)

    ref_con = duckdb.connect(str(ref_db), read_only=True, config={"threads": "2"})
    tz_con = tenzza.connect(str(tz_db), device=_GPU_DEVICE, read_only=True)
    try:
        ev_baseline = int(tenzza.storage_stats(tz_con).get("eviction_count", 0))
        for name, sql in QUERIES:
            expected = ref_con.execute(sql).fetchall()
            actual = tz_con.execute(sql).fetchall()
            assert actual == expected, (
                f"[DS={disable_spec}] {name} mismatch: actual={actual} expected={expected}"
            )
        st = tenzza.status(tz_con)
        ss = tenzza.storage_stats(tz_con)
        assert int(st.get("native_query_executions", 0)) >= len(QUERIES), (
            f"[DS={disable_spec}] expected native GPU executions: {st}"
        )
        assert int(st.get("cpu_fallback_executions", 0)) == 0, (
            f"[DS={disable_spec}] unexpected cpu fallback: {st}"
        )
        assert ss.get("storage_backend") == "tzdb", (
            f"[DS={disable_spec}] expected tzdb backend: {ss}"
        )
        assert int(ss.get("eviction_count", 0)) - ev_baseline == 0, (
            f"[DS={disable_spec}] unexpected eviction: {ss} (baseline={ev_baseline})"
        )
    finally:
        tz_con.close()
        ref_con.close()
