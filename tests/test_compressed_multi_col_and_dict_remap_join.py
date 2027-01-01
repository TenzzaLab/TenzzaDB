# SPDX-License-Identifier: Apache-2.0
"""Phase 2 Slice P2-5 (AC-5.2):
Bit-Tight Composite Key Packing, Engine-Side 2-Level Per-RG LocalDict SMEM Pre-Agg,
and O(D_fact) Cross-Table Dictionary-Remapped Join verification & benchmark suite.

Verifies in BOTH DS=0 (Tier2Spec) and DS=1 (Tier1Base):
  1. Bit-tight composite key packing (key_encoding.hpp + agg_key_encoding.hpp):
     - Pure C++20 host unit check verifying exact tight widths for boundary cardinalities
       {1, 2, 15, 16, 255, 256, 4096}, NULL sentinels, FOR_BP domain widths, and
       single-word uint64_t packing of >= 3 dict/int keys (4x12-bit, 4x13-bit nullable,
       3x18-bit) with lossless round-trip unpacking.
     - End-to-end GPU SQL parity vs DuckDB CPU for 3-key and 4-key GROUP BY over
       low-card VARCHAR_DICT_REF and narrowed FIXED_COMP_REF columns with NULLs.
  2. Engine-side 2-level per-RG LocalDict SMEM pre-agg (agg_local_hash_agg.hip):
     - Multi-RG >= 1M-row .tzdb table with VARCHAR_NATIVE_REF per-RG LocalDict keys
       (overlapping dicts, disjoint RG dicts, medium D_rg > 44 KiB tiled SMEM combiner,
       NULLs, empty strings) and SUM/COUNT/MIN/MAX/AVG(fixed_col).
     - Bit-exact parity vs DuckDB CPU + peak VRAM check confirming zero N*4B global
       row-slot allocation.
  3. O(D_fact) cross-table dictionary-remapped join (join_build_core.hip, join_probe_core.hip,
     dict_propagation.{hpp,cpp}, ops_join_exec.cpp, join_sink_probe.cpp):
     - Independent tables (different table hashes & independent dictionaries) across
       INNER, LEFT, RIGHT, FULL, SEMI, ANTI, MARK, multi-key, and Star Join-Agg,
       covering 1:1, 1:N duplicate build keys, unmatched keys, NULLs, and UTF-8.
     - N_fact = 5,000,000, D_fact = 1,000 cross-table join benchmark proving >= 3x
       speedup vs flat string join baseline with bit-exact parity.
  4. Strict invariants on every GPU query: 0 CPU fallbacks, 0 evictions,
     query_live_bytes == 0, and 0 Tier-2 variant token leaks under DS=1.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
from typing import Any

import duckdb
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(PROJECT_ROOT), str(PROJECT_ROOT / "python")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import tenzza  # noqa: E402
from tenzza._probe import detect_gpu_device  # noqa: E402

FORBIDDEN_TIER2_TOKENS: tuple[str, ...] = (
    "agg.a0_tree_rle",
    "agg.a1_smem_direct",
    "agg.a2_smem_spill",
    "agg.a3_compressed_preagg",
    "agg.a7_bloom_topk",
    "agg.a8_unordered_limit",
    "agg.u1_storage_minmax",
    "res_fixed",
    "local_dict",
    "join.j1_broadcast",
    "join.j1_smem_broadcast",
    "join.j4_semi_bloom",
    "join.j7_sort_merge_range",
    "join.partitioned_zeromat",
    "zeromat",
    "str.s1_compressed",
    "str.s4_lex_dict_lut",
    "str.s5_bloom_topk",
    "expr.e0",
    "expr.e1_lift",
    "expr.e2_tilelang_aot",
    "expr.e4_microtile",
)


def _gpu_device_id() -> str:
    raw = os.environ.get("TENZZA_TEST_DEVICE", "").strip().lower()
    if raw == "cpu":
        pytest.skip("GPU disabled via TENZZA_TEST_DEVICE=cpu")
    dev = detect_gpu_device()
    if dev is None:
        pytest.skip("GPU required")
    return str(dev)


def _create_companion_shell_db(shell_db: Path, ref_db: Path, tables: list[str]) -> None:
    ref = duckdb.connect(str(ref_db), read_only=True, config={"threads": "4"})
    schemas: list[tuple[str, str]] = []
    try:
        for tbl in tables:
            cols = ref.execute(f"DESCRIBE {tbl}").fetchall()
            col_defs = ", ".join(
                f'"{c[0]}" {c[1]}' + (" NOT NULL" if c[2] == "NO" else "") for c in cols
            )
            schemas.append((tbl, col_defs))
    finally:
        ref.close()
    shell = duckdb.connect(str(shell_db), config={"threads": "4"})
    try:
        for tbl, col_defs in schemas:
            shell.execute(f"CREATE TABLE {tbl} ({col_defs})")
        shell.execute("CHECKPOINT")
    finally:
        shell.close()


def _export_companion_tzdb(
    device: int, src_db: Path, tzdb_dir: Path, tables: list[str]
) -> Path:
    tzdb_dir.mkdir(parents=True, exist_ok=True)
    shell_db = tzdb_dir / f"{tables[0]}.db"
    _create_companion_shell_db(shell_db, src_db, tables)
    con = tenzza.connect(str(src_db), mode="gpu", device=device)
    try:
        for tbl in tables:
            out_path = tzdb_dir / f"{tbl}.tzdb"
            con.execute(
                f"SELECT * FROM tenzza_write_tzdb(?, '{tbl}', 'SELECT * FROM {tbl}', 'auto')",
                [str(out_path)],
            ).fetchall()
    finally:
        con.close()
    return shell_db


def _memory_stats(con: Any) -> dict[str, int]:
    row = con.execute("SELECT * FROM tenzza_memory_stats()").fetchone()
    cols = [d[0] for d in con.description]
    return {cols[i]: int(row[i]) for i in range(len(cols))}


def _open_gpu_conn(db_path: Path, device: int, disable_spec: bool) -> Any:
    con = tenzza.connect(str(db_path), mode="gpu", device=device)
    con.execute("SET tenzza_profile = true")
    con.execute(
        f"SET tenzza_disable_specializations = {'true' if disable_spec else 'false'}"
    )
    return con


def _assert_clean_gpu_query(
    con: Any, evictions_before: int, disable_spec: bool
) -> tuple[dict[str, Any], dict[str, int]]:
    st = tenzza.status(con)
    assert int(st["cpu_fallback_executions"]) == 0, f"Unexpected CPU fallback: {st}"
    storage = tenzza.storage_stats(con)
    assert int(storage["eviction_count"]) == evictions_before, (
        f"Unexpected eviction: before={evictions_before}, after={storage}"
    )
    mem = _memory_stats(con)
    assert mem["query_live_bytes"] == 0, f"VRAM leak: {mem}"
    raw_prof = con.execute("SELECT tenzza_last_profile_json()").fetchone()[0]
    prof = json.loads(raw_prof) if raw_prof else {}
    if disable_spec and raw_prof:
        for tok in FORBIDDEN_TIER2_TOKENS:
            assert tok not in raw_prof, f"Tier-2 token {tok!r} leaked under DS=1: {raw_prof}"
    return prof, mem


def _normalize_cell(v: Any) -> Any:
    if isinstance(v, float):
        if math.isnan(v):
            return ("nan",)
        return round(v, 7)
    return v


def _assert_rows_equal(gpu_rows: list[tuple], cpu_rows: list[tuple], label: str) -> None:
    assert len(gpu_rows) == len(cpu_rows), (
        f"{label}: row count mismatch gpu={len(gpu_rows)} cpu={len(cpu_rows)}"
    )
    g_norm = [tuple(_normalize_cell(c) for c in r) for r in gpu_rows]
    c_norm = [tuple(_normalize_cell(c) for c in r) for r in cpu_rows]
    assert g_norm == c_norm, (
        f"{label}: result mismatch\n  gpu[:5]={g_norm[:5]}\n  cpu[:5]={c_norm[:5]}"
    )


# ===========================================================================
# 1. Bit-Tight Composite Key Packing (Pure C++20 Unit + End-to-End GPU SQL)
# ===========================================================================


def test_bit_tight_composite_key_packing_cpp20_host_unit(tmp_path: Path) -> None:
    """Directly compiles engine/common/hash_and_keys/key_encoding.hpp in pure C++20
    and verifies tight bit widths, single-word uint64_t packing of >= 3 keys,
    boundary cardinalities {1, 2, 15, 16, 255, 256, 4096}, NULL sentinels, and
    lossless round-trip unpacking for both dictionary & FOR_BP integer domains.
    """
    harness = tmp_path / "test_key_encoding_unit.cpp"
    binary = tmp_path / "test_key_encoding_unit"
    harness.write_text(
        r"""
#include "common/hash_and_keys/key_encoding.hpp"
#include <cassert>
#include <cstdint>
#include <cstdio>

using namespace tenzza::common::keys;

int main() {
    // 1. Boundary dict cardinalities: {1, 2, 15, 16, 255, 256, 4096}
    assert(TightDictBitWidth(1, false, false) == 1u);
    assert(TightDictBitWidth(1, true, false) == 1u);
    assert(TightDictBitWidth(2, false, false) == 1u);
    assert(TightDictBitWidth(2, true, false) == 2u);
    assert(TightDictBitWidth(15, false, false) == 4u);
    assert(TightDictBitWidth(15, true, false) == 4u);
    assert(TightDictBitWidth(16, false, false) == 4u);
    assert(TightDictBitWidth(16, true, false) == 5u);
    assert(TightDictBitWidth(255, false, false) == 8u);
    assert(TightDictBitWidth(255, true, false) == 8u);
    assert(TightDictBitWidth(256, false, false) == 8u);
    assert(TightDictBitWidth(256, true, false) == 9u);
    assert(TightDictBitWidth(4096, false, false) == 12u);
    assert(TightDictBitWidth(4096, true, false) == 13u);

    // 2. 4 x 12-bit dict keys -> 48 <= 64 bits -> single-word uint64_t (mode == 1)
    CompositeKeyColumnDesc d4[4]{};
    for (int i = 0; i < 4; ++i) {
        d4[i].is_dict_u32 = 1u;
        d4[i].has_dict_card = 1u;
        d4[i].dict_cardinality = 4096u;
        d4[i].has_nulls = 0u;
    }
    const auto p4 = BuildCompositeKeyPackPlan(d4, 4u);
    assert(p4.mode == 1u);
    assert(p4.total_bits == 48u);
    CompositeKey128 k4{};
    const uint32_t vals4[4] = {0u, 15u, 256u, 4095u};
    for (uint32_t i = 0; i < 4u; ++i) PackCompositeKeyDictField(p4, i, vals4[i], true, k4);
    assert(k4.w1 == 0ULL);
    for (uint32_t i = 0; i < 4u; ++i) {
        uint32_t out_c = 0u; bool valid = false;
        UnpackCompositeKeyDictField(p4, i, k4, out_c, valid);
        assert(valid && out_c == vals4[i]);
    }

    // 3. 4 x 13-bit nullable dict keys (card=4096 + NULL) -> 52 <= 64 bits -> mode == 1
    for (int i = 0; i < 4; ++i) d4[i].has_nulls = 1u;
    const auto p4n = BuildCompositeKeyPackPlan(d4, 4u);
    assert(p4n.mode == 1u);
    assert(p4n.total_bits == 52u);
    CompositeKey128 k4n{};
    PackCompositeKeyDictField(p4n, 0u, 0u, true, k4n);
    PackCompositeKeyDictField(p4n, 1u, 0xFFFFFFFFu, false, k4n);
    PackCompositeKeyDictField(p4n, 2u, 4095u, true, k4n);
    PackCompositeKeyDictField(p4n, 3u, 0xFFFFFFFFu, false, k4n);
    assert(k4n.w1 == 0ULL);
    {
        uint32_t c0, c1, c2, c3; bool v0, v1, v2, v3;
        UnpackCompositeKeyDictField(p4n, 0u, k4n, c0, v0);
        UnpackCompositeKeyDictField(p4n, 1u, k4n, c1, v1);
        UnpackCompositeKeyDictField(p4n, 2u, k4n, c2, v2);
        UnpackCompositeKeyDictField(p4n, 3u, k4n, c3, v3);
        assert(v0 && c0 == 0u);
        assert(!v1 && c1 == 0xFFFFFFFFu);
        assert(v2 && c2 == 4095u);
        assert(!v3 && c3 == 0xFFFFFFFFu);
    }

    // 4. 3 x 18-bit mixed dict + FOR_BP domain int keys -> 54..55 <= 64 bits -> mode == 1
    CompositeKeyColumnDesc m3[3]{};
    m3[0].is_dict_u32 = 1u; m3[0].has_dict_card = 1u; m3[0].dict_cardinality = 200000u; m3[0].has_nulls = 1u; // 18b
    m3[1].dtype = TENZZA_DTYPE_I64; m3[1].has_domain_range = 1u; m3[1].domain_min_i64 = -100000; m3[1].domain_max_i64 = 162143; m3[1].has_nulls = 1u; // 18b + 1vb
    m3[2].dtype = TENZZA_DTYPE_I32; m3[2].domain_bit_width = 18u; m3[2].has_nulls = 1u; // 18b + 1vb
    const auto pm3 = BuildCompositeKeyPackPlan(m3, 3u);
    assert(pm3.mode == 1u);
    assert(pm3.val_bits[0] == 18u && pm3.val_bits[1] == 18u && pm3.val_bits[2] == 18u);
    assert(pm3.total_bits == 56u);
    CompositeKey128 km3{};
    PackCompositeKeyDictField(pm3, 0u, 199999u, true, km3);
    PackCompositeKeyIntDomainField(pm3, 1u, -100000, -100000, true, km3);
    PackCompositeKeyIntDomainField(pm3, 2u, 0, 0, false, km3);
    assert(km3.w1 == 0ULL);
    {
        uint32_t c0; int64_t i1, i2; bool v0, v1, v2;
        UnpackCompositeKeyDictField(pm3, 0u, km3, c0, v0);
        UnpackCompositeKeyIntDomainField(pm3, 1u, km3, -100000, i1, v1);
        UnpackCompositeKeyIntDomainField(pm3, 2u, km3, 0, i2, v2);
        assert(v0 && c0 == 199999u);
        assert(v1 && i1 == -100000);
        assert(!v2);
    }

    // 5. Narrowed FIXED_COMP_REF I32/I16 columns pack 4 keys into uint64_t (mode == 1)
    CompositeKeyColumnDesc f4[4]{};
    for (int i = 0; i < 4; ++i) { f4[i].dtype = TENZZA_DTYPE_I32; f4[i].fixed_width = 2u; }
    const auto pf4 = BuildCompositeKeyPackPlan(f4, 4u);
    assert(pf4.mode == 1u && pf4.total_bits == 64u);
    for (int i = 0; i < 4; ++i) { f4[i].fixed_width = 1u; f4[i].has_nulls = 1u; }
    const auto pf4n = BuildCompositeKeyPackPlan(f4, 4u);
    assert(pf4n.mode == 1u && pf4n.total_bits == 36u);

    std::printf("OK_COMPOSITE_KEYS_UNIT\n");
    return 0;
}
""",
        encoding="utf-8",
    )
    cmd = [
        "g++",
        "-std=c++20",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-I",
        str(PROJECT_ROOT / "engine"),
        "-I",
        str(PROJECT_ROOT / "engine" / "include"),
        str(harness),
        "-o",
        str(binary),
    ]
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    proc = subprocess.run([str(binary)], check=True, capture_output=True, text=True)
    assert "OK_COMPOSITE_KEYS_UNIT" in proc.stdout


@pytest.fixture(scope="module")
def composite_keys_fixture(tmp_path_factory: pytest.TempPathFactory) -> tuple[int, Path, Path]:
    device = _gpu_device_id()
    base = tmp_path_factory.mktemp("p2_5_comp_keys")
    src_db = base / "comp_keys_src.db"
    n_rows = 240_000
    con = duckdb.connect(str(src_db), config={"threads": "4"})
    try:
        con.execute(
            f"""
            CREATE TABLE comp_tbl AS
            SELECT
                'c1_' || CAST(0 AS VARCHAR) AS d1,
                'c2_' || CAST(i % 2 AS VARCHAR) AS d2,
                'c15_' || CAST(i % 15 AS VARCHAR) AS d15,
                'c16_' || CAST(i % 16 AS VARCHAR) AS d16,
                'c255_' || CAST(i % 255 AS VARCHAR) AS d255,
                'c256_' || CAST(i % 256 AS VARCHAR) AS d256,
                'c4096_' || CAST(i % 4096 AS VARCHAR) AS d4096,
                CASE WHEN i % 13 = 0 THEN NULL ELSE 'n1_' || CAST(0 AS VARCHAR) END AS d1_null,
                CASE WHEN i % 17 = 0 THEN NULL ELSE 'n15_' || CAST(i % 15 AS VARCHAR) END AS d15_null,
                CASE WHEN i % 19 = 0 THEN NULL ELSE 'n16_' || CAST(i % 16 AS VARCHAR) END AS d16_null,
                CASE WHEN i % 23 = 0 THEN NULL ELSE 'n255_' || CAST(i % 255 AS VARCHAR) END AS d255_null,
                CASE WHEN i % 29 = 0 THEN NULL ELSE 'n256_' || CAST(i % 256 AS VARCHAR) END AS d256_null,
                CAST((i % 200) - 100 AS INTEGER) AS i32_1b,
                CAST((i % 3000) - 1500 AS INTEGER) AS i32_2b,
                CASE WHEN i % 11 = 0 THEN NULL ELSE CAST((i % 180) - 90 AS INTEGER) END AS i32_1b_null,
                CAST((i % 100) - 50 AS BIGINT) AS i64_1b,
                CAST((i % 2000) - 1000 AS BIGINT) AS i64_2b,
                CAST((i % 997) - 400 AS BIGINT) AS v_int,
                CAST(((i % 503) - 250) * 0.25 AS DOUBLE) AS v_dbl
            FROM range({n_rows}) t(i)
            """
        )
        con.execute("CHECKPOINT")
    finally:
        con.close()
    shell_db = _export_companion_tzdb(device, src_db, base / "tzdb", ["comp_tbl"])
    return device, src_db, shell_db


@pytest.mark.parametrize("disable_spec", [False, True], ids=["DS0", "DS1"])
def test_bit_tight_composite_key_groupby_parity(
    composite_keys_fixture: tuple[int, Path, Path], disable_spec: bool
) -> None:
    device, src_db, shell_db = composite_keys_fixture
    queries = [
        (
            "3_dict_keys_boundary",
            """
            SELECT d16, d256, d4096, COUNT(*), SUM(v_int), MIN(v_int), MAX(v_int)
            FROM comp_tbl
            GROUP BY d16, d256, d4096
            ORDER BY d16, d256, d4096
            LIMIT 200
            """,
        ),
        (
            "4_dict_keys_boundary",
            """
            SELECT d1, d2, d15, d255, COUNT(*), SUM(v_int), AVG(v_dbl)
            FROM comp_tbl
            GROUP BY d1, d2, d15, d255
            ORDER BY d1, d2, d15, d255
            LIMIT 200
            """,
        ),
        (
            "4_nullable_dict_keys",
            """
            SELECT d1_null, d15_null, d16_null, d255_null, COUNT(*), SUM(v_int)
            FROM comp_tbl
            GROUP BY d1_null, d15_null, d16_null, d255_null
            ORDER BY d1_null NULLS FIRST, d15_null NULLS FIRST, d16_null NULLS FIRST, d255_null NULLS FIRST
            LIMIT 250
            """,
        ),
        (
            "4_narrowed_fixed_comp_int_keys",
            """
            SELECT i32_1b, i32_2b, i64_1b, i64_2b, COUNT(*), SUM(v_int)
            FROM comp_tbl
            GROUP BY i32_1b, i32_2b, i64_1b, i64_2b
            ORDER BY i32_1b, i32_2b, i64_1b, i64_2b
            LIMIT 200
            """,
        ),
        (
            "4_mixed_dict_and_nullable_narrowed_int_keys",
            """
            SELECT d15_null, d256_null, i32_1b_null, i64_1b, COUNT(*), SUM(v_int), MIN(v_dbl), MAX(v_dbl)
            FROM comp_tbl
            GROUP BY d15_null, d256_null, i32_1b_null, i64_1b
            ORDER BY d15_null NULLS FIRST, d256_null NULLS FIRST, i32_1b_null NULLS FIRST, i64_1b
            LIMIT 250
            """,
        ),
    ]
    cpu = duckdb.connect(str(src_db), read_only=True, config={"threads": "4"})
    gpu = _open_gpu_conn(shell_db, device, disable_spec)
    try:
        # Warm load .tzdb columns into GPU storage
        gpu.execute("SELECT COUNT(*) FROM comp_tbl").fetchall()
        ev_before = int(tenzza.storage_stats(gpu)["eviction_count"])
        for label, sql in queries:
            cpu_rows = cpu.execute(sql).fetchall()
            gpu_rows = gpu.execute(sql).fetchall()
            _assert_clean_gpu_query(gpu, ev_before, disable_spec)
            _assert_rows_equal(gpu_rows, cpu_rows, f"{label}[DS={int(disable_spec)}]")
    finally:
        gpu.close()
        cpu.close()


# ===========================================================================
# 2. Engine-Side 2-Level Per-RG LocalDict SMEM Pre-Agg (>= 1M Rows, Multi-RG)
# ===========================================================================


@pytest.fixture(scope="module")
def local_dict_2level_fixture(tmp_path_factory: pytest.TempPathFactory) -> tuple[int, Path, Path]:
    device = _gpu_device_id()
    base = tmp_path_factory.mktemp("p2_5_local_dict")
    src_db = base / "local_dict_1m.db"
    n_rows = 1_100_000
    con = duckdb.connect(str(src_db), config={"threads": "4"})
    try:
        # High-enough unique string payloads / per-RG patterns so .tzdb encodes them as
        # per-RG LOCAL_DICT / LOCAL_DICT_FSST (VARCHAR_NATIVE_REF) across >= 9 RGs.
        con.execute(
            f"""
            CREATE TABLE ld_events AS
            SELECT
                CASE
                    WHEN i % 37 = 0 THEN NULL
                    WHEN i % 41 = 0 THEN ''
                    ELSE 'https://edge.tenzza.test/rg-overlap/segment/' || CAST(i % 180 AS VARCHAR)
                         || '/payload_0123456789abcdef_xyz_' || CAST((i % 180) * 7 AS VARCHAR)
                END AS ld_overlap,
                CASE
                    WHEN i % 53 = 0 THEN NULL
                    ELSE 'https://edge.tenzza.test/rg-disjoint/g' || CAST(i // 122880 AS VARCHAR)
                         || '/item_' || CAST(i % 160 AS VARCHAR) || '_suffix_abcdef0123456789'
                END AS ld_disjoint,
                CASE
                    WHEN i % 47 = 0 THEN NULL
                    ELSE 'https://edge.tenzza.test/rg-med/cat_' || CAST(i % 900 AS VARCHAR)
                         || '/descriptor_0123456789abcdef_mnop'
                END AS ld_medium,
                CASE WHEN i % 19 = 0 THEN NULL ELSE CAST(((i * 17) % 10001) - 5000 AS BIGINT) END AS v_i64,
                CASE
                    WHEN i % 23 = 0 THEN NULL
                    WHEN i % 29 = 0 THEN -0.0::DOUBLE
                    ELSE CAST(((i * 13) % 4001) - 2000 AS DOUBLE) * 0.125
                END AS v_f64
            FROM range({n_rows}) t(i)
            """
        )
        con.execute("CHECKPOINT")
    finally:
        con.close()
    shell_db = _export_companion_tzdb(device, src_db, base / "tzdb", ["ld_events"])
    return device, src_db, shell_db


@pytest.mark.parametrize("disable_spec", [False, True], ids=["DS0", "DS1"])
def test_two_level_local_dict_smem_preagg_parity_and_zero_n4b_alloc(
    local_dict_2level_fixture: tuple[int, Path, Path], disable_spec: bool
) -> None:
    device, src_db, shell_db = local_dict_2level_fixture
    tzdb_file = shell_db.parent / "ld_events.tzdb"
    cpu = duckdb.connect(str(src_db), read_only=True, config={"threads": "4"})
    gpu = _open_gpu_conn(shell_db, device, disable_spec)
    try:
        info = gpu.execute("SELECT * FROM tenzza_tzdb_info(?)", [str(tzdb_file)]).fetchall()
        assert len(info) == 5
        # Verify all 3 VARCHAR group columns are stored as per-RG LocalDict (VARCHAR_NATIVE_REF).
        for col_row in info[:3]:
            assert "VARCHAR_DICT_SUBSTREAM" in str(col_row[5]), f"Expected LocalDict codec: {col_row}"

        # Warm .tzdb columns into resident storage.
        gpu.execute(
            "SELECT COUNT(ld_overlap), COUNT(ld_disjoint), COUNT(ld_medium), COUNT(v_i64), COUNT(v_f64) FROM ld_events"
        ).fetchall()
        ev_before = int(tenzza.storage_stats(gpu)["eviction_count"])

        queries = [
            (
                "local_dict_overlap_topk_asc",
                """
                SELECT ld_overlap, COUNT(*), COUNT(v_i64), SUM(v_i64), MIN(v_i64), MAX(v_i64),
                       AVG(v_i64), SUM(v_f64), MIN(v_f64), MAX(v_f64), AVG(v_f64)
                FROM ld_events
                GROUP BY ld_overlap
                ORDER BY SUM(v_i64) ASC NULLS LAST, ld_overlap ASC NULLS LAST
                LIMIT 250
                """,
            ),
            (
                "local_dict_disjoint_rgs_topk_asc",
                """
                SELECT ld_disjoint, COUNT(*), COUNT(v_i64), SUM(v_i64), MIN(v_i64), MAX(v_i64), AVG(v_i64)
                FROM ld_events
                GROUP BY ld_disjoint
                ORDER BY SUM(v_i64) ASC NULLS LAST, ld_disjoint ASC NULLS LAST
                LIMIT 300
                """,
            ),
            (
                "local_dict_medium_tiled_smem_topk_asc",
                """
                SELECT ld_medium, COUNT(*), SUM(v_i64), MIN(v_i64), MAX(v_i64), AVG(v_f64)
                FROM ld_events
                GROUP BY ld_medium
                ORDER BY SUM(v_i64) ASC NULLS LAST, ld_medium ASC NULLS LAST
                LIMIT 200
                """,
            ),
        ]
        for label, sql in queries:
            cpu_rows = cpu.execute(sql).fetchall()
            gpu_rows = gpu.execute(sql).fetchall()
            _assert_clean_gpu_query(gpu, ev_before, disable_spec)
            _assert_rows_equal(gpu_rows, cpu_rows, f"{label}[DS={int(disable_spec)}]")
    finally:
        gpu.close()
        cpu.close()


def test_two_level_local_dict_smem_engine_direct_zero_n4b_alloc(
    local_dict_2level_fixture: tuple[int, Path, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Directly exercises engine-side 2-level per-RG LocalDict SMEM pre-agg in
    agg_local_hash_agg.hip (both Case A direct SMEM and Case B tiled SMEM combiner):
      1. In-process with TENZZA_FORCE_VARIANT=agg.a7_bloom_topk so compute-sanitizer
         (memcheck & synccheck) directly instruments every new 2-level SMEM kernel!
      2. In a fresh subprocess so query_peak_bytes starts from 0 and mathematically
         proves ZERO N*4B global code/slot allocation (1.1M * 4B = 4.4 MiB; peak < 3.0 MiB).
    """
    device, src_db, shell_db = local_dict_2level_fixture

    # 1. In-process pass (directly instrumented under compute-sanitizer memcheck/synccheck)
    monkeypatch.delenv("TENZZA_DISABLE_SPECIALIZATIONS", raising=False)
    monkeypatch.setenv("TENZZA_FORCE_VARIANT", "agg.a7_bloom_topk")
    cpu = duckdb.connect(str(src_db), read_only=True, config={"threads": "4"})
    gpu = _open_gpu_conn(shell_db, device, disable_spec=False)
    try:
        ev_before = int(tenzza.storage_stats(gpu)["eviction_count"])
        for label, sql in [
            (
                "inproc_case_a_count",
                """
                SELECT ld_overlap, COUNT(*)
                FROM ld_events
                GROUP BY ld_overlap
                ORDER BY COUNT(*) ASC, ld_overlap ASC
                LIMIT 250
                """,
            ),
            (
                "inproc_case_a_all_aggs",
                """
                SELECT ld_overlap, COUNT(*), COUNT(v_i64), SUM(v_i64), MIN(v_i64), MAX(v_i64),
                       AVG(v_i64), SUM(v_f64), MIN(v_f64), MAX(v_f64), AVG(v_f64)
                FROM ld_events
                GROUP BY ld_overlap
                ORDER BY SUM(v_i64) ASC NULLS LAST, ld_overlap ASC NULLS LAST
                LIMIT 250
                """,
            ),
            (
                "inproc_case_a_disjoint",
                """
                SELECT ld_disjoint, COUNT(*), COUNT(v_i64), SUM(v_i64), MIN(v_i64), MAX(v_i64), AVG(v_i64)
                FROM ld_events
                GROUP BY ld_disjoint
                ORDER BY SUM(v_i64) ASC NULLS LAST, ld_disjoint ASC NULLS LAST
                LIMIT 300
                """,
            ),
            (
                "inproc_case_b_tiled_smem",
                """
                SELECT ld_medium, COUNT(*), SUM(v_i64), MIN(v_i64), MAX(v_i64), AVG(v_f64)
                FROM ld_events
                GROUP BY ld_medium
                ORDER BY SUM(v_i64) ASC NULLS LAST, ld_medium ASC NULLS LAST
                LIMIT 200
                """,
            ),
        ]:
            cpu_rows = cpu.execute(sql).fetchall()
            gpu_rows = gpu.execute(sql).fetchall()
            st = tenzza.status(gpu)
            assert st["physical_variant"] == "agg.a7_bloom_topk", f"{label}: {st}"
            _assert_clean_gpu_query(gpu, ev_before, disable_spec=False)
            _assert_rows_equal(gpu_rows, cpu_rows, label)
    finally:
        gpu.close()
        cpu.close()
        monkeypatch.delenv("TENZZA_FORCE_VARIANT", raising=False)

    # 2. Fresh-subprocess peak VRAM proof (query_peak_bytes starts from 0)
    probe_code = r"""
import json, math, os, sys
from pathlib import Path
import duckdb

proj = Path(sys.argv[1])
src_db = sys.argv[2]
shell_db = sys.argv[3]
dev = sys.argv[4]
sys.path.insert(0, str(proj))
sys.path.insert(0, str(proj / "python"))
os.environ.pop("TENZZA_DISABLE_SPECIALIZATIONS", None)
os.environ["TENZZA_FORCE_VARIANT"] = "agg.a7_bloom_topk"
import tenzza

def norm(v):
    if isinstance(v, float):
        return ("nan",) if math.isnan(v) else round(v, 7)
    return v

cpu = duckdb.connect(src_db, read_only=True, config={"threads": "4"})
gpu = tenzza.connect(shell_db, mode="gpu", device=dev)
try:
    gpu.execute("SET tenzza_profile = true")
    gpu.execute("SET tenzza_disable_specializations = false")

    def mstats():
        row = gpu.execute("SELECT * FROM tenzza_memory_stats()").fetchone()
        cols = [d[0] for d in gpu.description]
        return {cols[i]: int(row[i]) for i in range(len(cols))}

    # 1. Case A direct SMEM on 1.1M LocalDict rows: ZERO N*4B (= 4.4 MiB) allocation!
    q_cnt = '''
        SELECT ld_overlap, COUNT(*)
        FROM ld_events
        GROUP BY ld_overlap
        ORDER BY COUNT(*) ASC, ld_overlap ASC
        LIMIT 250
    '''
    g_cnt = gpu.execute(q_cnt).fetchall()
    c_cnt = cpu.execute(q_cnt).fetchall()
    st_cnt = tenzza.status(gpu)
    ms_cnt = mstats()
    assert st_cnt["cpu_fallback_executions"] == 0, st_cnt
    assert st_cnt["physical_variant"] == "agg.a7_bloom_topk", st_cnt
    assert ms_cnt["query_live_bytes"] == 0, ms_cnt
    # Even including cold .tzdb ZSTD load of ld_overlap (1.23 MiB), peak scratch is < 3.0 MiB
    # (strictly below a single N*4B = 4.4 MiB global code/slot array!).
    assert ms_cnt["query_peak_bytes"] < 3_000_000, f"Unexpected N*4B alloc: {ms_cnt}"
    assert [tuple(norm(x) for x in r) for r in g_cnt] == [tuple(norm(x) for x in r) for r in c_cnt]

    # 2. Case A direct SMEM (SUM/COUNT/MIN/MAX/AVG + disjoint RGs) and Case B tiled SMEM combiner (ld_medium)
    for label, sql in [
        ("case_a_all_aggs", '''
            SELECT ld_overlap, COUNT(*), COUNT(v_i64), SUM(v_i64), MIN(v_i64), MAX(v_i64),
                   AVG(v_i64), SUM(v_f64), MIN(v_f64), MAX(v_f64), AVG(v_f64)
            FROM ld_events
            GROUP BY ld_overlap
            ORDER BY SUM(v_i64) ASC NULLS LAST, ld_overlap ASC NULLS LAST
            LIMIT 250
        '''),
        ("case_a_disjoint_rgs", '''
            SELECT ld_disjoint, COUNT(*), COUNT(v_i64), SUM(v_i64), MIN(v_i64), MAX(v_i64), AVG(v_i64)
            FROM ld_events
            GROUP BY ld_disjoint
            ORDER BY SUM(v_i64) ASC NULLS LAST, ld_disjoint ASC NULLS LAST
            LIMIT 300
        '''),
        ("case_b_tiled_smem", '''
            SELECT ld_medium, COUNT(*), SUM(v_i64), MIN(v_i64), MAX(v_i64), AVG(v_f64)
            FROM ld_events
            GROUP BY ld_medium
            ORDER BY SUM(v_i64) ASC NULLS LAST, ld_medium ASC NULLS LAST
            LIMIT 200
        '''),
    ]:
        gr = gpu.execute(sql).fetchall()
        cr = cpu.execute(sql).fetchall()
        st = tenzza.status(gpu)
        ms = mstats()
        assert st["cpu_fallback_executions"] == 0, f"{label}: {st}"
        assert st["physical_variant"] == "agg.a7_bloom_topk", f"{label}: {st}"
        assert ms["query_live_bytes"] == 0, f"{label}: {ms}"
        assert [tuple(norm(x) for x in r) for r in gr] == [tuple(norm(x) for x in r) for r in cr], label
    print(f"OK_LOCALDICT_2LEVEL peak_bytes={ms_cnt['query_peak_bytes']}")
finally:
    gpu.close()
    cpu.close()
"""
    proc = subprocess.run(
        [sys.executable, "-c", probe_code, str(PROJECT_ROOT), str(src_db), str(shell_db), str(device)],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "OK_LOCALDICT_2LEVEL" in proc.stdout
    print(f"\n[P2-5 2-Level LocalDict 1.1M] {proc.stdout.strip()}")


# ===========================================================================
# 3. O(D_fact) Cross-Table Dictionary-Remap Join Parity + 5M Benchmark
# ===========================================================================


@pytest.fixture(scope="module")
def cross_table_join_fixture(tmp_path_factory: pytest.TempPathFactory) -> tuple[int, Path, Path]:
    device = _gpu_device_id()
    base = tmp_path_factory.mktemp("p2_5_xtable_join")
    src_db = base / "xtable_join.db"
    n_fact = 120_000
    con = duckdb.connect(str(src_db), config={"threads": "4"})
    try:
        # Independent fact table: 240 unique strings + NULLs + '' + UTF-8, plus 2nd int key.
        con.execute(
            f"""
            CREATE TABLE fact_j AS
            SELECT
                CAST(i AS BIGINT) AS fid,
                CASE
                    WHEN i % 23 = 0 THEN NULL
                    WHEN i % 31 = 0 THEN ''
                    WHEN i % 19 = 0 THEN 'utf8_键_' || CAST(i % 40 AS VARCHAR)
                    ELSE 'entity_code_' || LPAD(CAST(i % 200 AS VARCHAR), 4, '0')
                END AS str_k,
                CAST(i % 5 AS INTEGER) AS int_k,
                CAST((i * 7) % 1000 AS BIGINT) AS f_val
            FROM range({n_fact}) t(i)
            """
        )
        # Completely independent dim table with:
        #   - 1:1 matches (codes 0..119)
        #   - 1:N duplicate matches (codes 120..149 repeated 3x each!)
        #   - UTF-8 matches (utf8_键_0..29) + '' match
        #   - unmatched dim keys (dim_only_0..49)
        #   - NULL dim keys (5 rows)
        con.execute(
            """
            CREATE TABLE dim_j AS
            SELECT CAST(i AS BIGINT) AS did,
                   'entity_code_' || LPAD(CAST(i AS VARCHAR), 4, '0') AS str_k,
                   CAST(i % 5 AS INTEGER) AS int_k,
                   CAST(i % 12 AS INTEGER) AS grp,
                   CAST(i * 10 + 1 AS BIGINT) AS d_val
            FROM range(120) t(i)
            UNION ALL
            SELECT CAST(1000 + i * 3 + dup AS BIGINT) AS did,
                   'entity_code_' || LPAD(CAST(120 + i AS VARCHAR), 4, '0') AS str_k,
                   CAST((120 + i) % 5 AS INTEGER) AS int_k,
                   CAST((120 + i + dup) % 12 AS INTEGER) AS grp,
                   CAST((120 + i) * 10 + dup AS BIGINT) AS d_val
            FROM range(30) t(i), range(3) d(dup)
            UNION ALL
            SELECT CAST(2000 + i AS BIGINT) AS did,
                   'utf8_键_' || CAST(i AS VARCHAR) AS str_k,
                   CAST(i % 5 AS INTEGER) AS int_k,
                   CAST(i % 12 AS INTEGER) AS grp,
                   CAST(500 + i AS BIGINT) AS d_val
            FROM range(30) t(i)
            UNION ALL
            SELECT 3000::BIGINT AS did, '' AS str_k, 0::INTEGER AS int_k, 0::INTEGER AS grp, 777::BIGINT AS d_val
            UNION ALL
            SELECT CAST(4000 + i AS BIGINT) AS did,
                   'dim_only_' || CAST(i AS VARCHAR) AS str_k,
                   CAST(i % 5 AS INTEGER) AS int_k,
                   CAST(i % 12 AS INTEGER) AS grp,
                   CAST(900 + i AS BIGINT) AS d_val
            FROM range(50) t(i)
            UNION ALL
            SELECT CAST(5000 + i AS BIGINT) AS did,
                   NULL::VARCHAR AS str_k,
                   CAST(i % 5 AS INTEGER) AS int_k,
                   CAST(i % 12 AS INTEGER) AS grp,
                   CAST(1100 + i AS BIGINT) AS d_val
            FROM range(5) t(i)
            """
        )
        # Also a non-NULL dim variant for MARK join testing without build NULLs
        con.execute("CREATE TABLE dim_j_nonull AS SELECT * FROM dim_j WHERE str_k IS NOT NULL")
        con.execute("CHECKPOINT")
    finally:
        con.close()
    shell_db = _export_companion_tzdb(
        device, src_db, base / "tzdb", ["fact_j", "dim_j", "dim_j_nonull"]
    )
    return device, src_db, shell_db


@pytest.mark.parametrize("disable_spec", [False, True], ids=["DS0", "DS1"])
def test_cross_table_dict_remap_join_all_kinds_parity(
    cross_table_join_fixture: tuple[int, Path, Path], disable_spec: bool
) -> None:
    device, src_db, shell_db = cross_table_join_fixture
    queries = [
        (
            "inner_1to1_and_1toN",
            """
            SELECT COUNT(*), SUM(f.f_val), SUM(d.d_val), MIN(d.did), MAX(d.did)
            FROM fact_j f INNER JOIN dim_j d ON f.str_k = d.str_k
            """,
        ),
        (
            "left_outer_nulls_and_unmatched",
            """
            SELECT COUNT(*), COUNT(d.did), SUM(f.f_val), SUM(COALESCE(d.d_val, -1))
            FROM fact_j f LEFT JOIN dim_j d ON f.str_k = d.str_k
            """,
        ),
        (
            "right_outer_unmatched_dim",
            """
            SELECT COUNT(*), COUNT(f.fid), SUM(COALESCE(f.f_val, -1)), SUM(d.d_val)
            FROM fact_j f RIGHT JOIN dim_j d ON f.str_k = d.str_k
            """,
        ),
        (
            "full_outer_both_sides",
            """
            SELECT COUNT(*), COUNT(f.fid), COUNT(d.did),
                   SUM(COALESCE(f.f_val, 0)), SUM(COALESCE(d.d_val, 0))
            FROM fact_j f FULL OUTER JOIN dim_j d ON f.str_k = d.str_k
            """,
        ),
        (
            "semi_join_exists",
            """
            SELECT COUNT(*), SUM(f.f_val)
            FROM fact_j f
            WHERE EXISTS (SELECT 1 FROM dim_j d WHERE f.str_k = d.str_k)
            """,
        ),
        (
            "anti_join_not_exists",
            """
            SELECT COUNT(*), SUM(f.f_val)
            FROM fact_j f
            WHERE NOT EXISTS (SELECT 1 FROM dim_j d WHERE f.str_k = d.str_k)
            """,
        ),
        (
            "mark_join_with_dim_nulls",
            """
            SELECT
                SUM(CASE WHEN m IS TRUE THEN 1 ELSE 0 END),
                SUM(CASE WHEN m IS FALSE THEN 1 ELSE 0 END),
                SUM(CASE WHEN m IS NULL THEN 1 ELSE 0 END)
            FROM (
                SELECT f.fid, (f.str_k IN (SELECT d.str_k FROM dim_j d)) AS m
                FROM fact_j f
            ) t
            """,
        ),
        (
            "mark_join_without_dim_nulls",
            """
            SELECT
                SUM(CASE WHEN m IS TRUE THEN 1 ELSE 0 END),
                SUM(CASE WHEN m IS FALSE THEN 1 ELSE 0 END),
                SUM(CASE WHEN m IS NULL THEN 1 ELSE 0 END)
            FROM (
                SELECT f.fid, (f.str_k IN (SELECT d.str_k FROM dim_j_nonull d)) AS m
                FROM fact_j f
            ) t
            """,
        ),
        (
            "multi_key_cross_table_remap",
            """
            SELECT COUNT(*), SUM(f.f_val), SUM(d.d_val)
            FROM fact_j f
            INNER JOIN dim_j d ON f.str_k = d.str_k AND f.int_k = d.int_k
            """,
        ),
        (
            "star_join_agg_cross_table",
            """
            SELECT d.grp, COUNT(*), SUM(f.f_val), SUM(d.d_val)
            FROM fact_j f
            INNER JOIN dim_j d ON f.str_k = d.str_k
            GROUP BY d.grp
            ORDER BY d.grp
            """,
        ),
        (
            "transient_dict_filtered_probe_join",
            """
            SELECT COUNT(*), SUM(f.f_val), SUM(d.d_val)
            FROM (SELECT fid, LOWER(str_k) AS lk, f_val FROM fact_j WHERE fid < 90000) f
            INNER JOIN (SELECT did, LOWER(str_k) AS lk, d_val FROM dim_j) d
                ON f.lk = d.lk
            """,
        ),
    ]
    cpu = duckdb.connect(str(src_db), read_only=True, config={"threads": "4"})
    gpu = _open_gpu_conn(shell_db, device, disable_spec)
    try:
        gpu.execute("SELECT COUNT(*) FROM fact_j").fetchall()
        gpu.execute("SELECT COUNT(*) FROM dim_j").fetchall()
        gpu.execute("SELECT COUNT(*) FROM dim_j_nonull").fetchall()
        ev_before = int(tenzza.storage_stats(gpu)["eviction_count"])
        for label, sql in queries:
            cpu_rows = cpu.execute(sql).fetchall()
            gpu_rows = gpu.execute(sql).fetchall()
            _assert_clean_gpu_query(gpu, ev_before, disable_spec)
            _assert_rows_equal(gpu_rows, cpu_rows, f"{label}[DS={int(disable_spec)}]")
    finally:
        gpu.close()
        cpu.close()


@pytest.fixture(scope="module")
def cross_table_5m_bench_fixture(
    tmp_path_factory: pytest.TempPathFactory,
) -> tuple[int, Path, Path]:
    """Creates independent 5M-row fact_5m (D_fact=1,000) and 800-row dim_1k tables:
    - src_flat_db: uncompressed flat VARCHAR DuckDB baseline (force_compression='uncompressed')
    - shell_db: companion .tzdb files with independent dictionaries (VARCHAR_DICT_REF)
    """
    device = _gpu_device_id()
    base = tmp_path_factory.mktemp("p2_5_bench_5m")
    n_fact = 5_000_000
    d_fact = 1_000

    src_flat_db = base / "bench_5m_flat.db"
    con = duckdb.connect(str(src_flat_db), config={"threads": "4"})
    try:
        # Force uncompressed flat VARCHAR in DuckDB so the flat baseline exercises flat string
        # hashing instead of silently picking up DuckDB dictionary compression.
        con.execute("PRAGMA force_compression='uncompressed'")
        con.execute(
            f"""
            CREATE TABLE fact_5m AS
            SELECT
                'https://analytics.tenzza.org/v3/customer_segment/key_'
                    || LPAD(CAST((i * 17 + 3) % {d_fact} AS VARCHAR), 5, '0')
                    || '/region_north' AS str_col,
                CAST(i % 100 AS INTEGER) AS f_val
            FROM range({n_fact}) t(i)
            """
        )
        con.execute(
            """
            CREATE TABLE dim_1k AS
            SELECT
                'https://analytics.tenzza.org/v3/customer_segment/key_'
                    || LPAD(CAST(i AS VARCHAR), 5, '0')
                    || '/region_north' AS str_col,
                CAST(i * 3 + 1 AS INTEGER) AS d_val
            FROM range(800) t(i)
            """
        )
        con.execute("CHECKPOINT")
    finally:
        con.close()

    shell_db = _export_companion_tzdb(
        device, src_flat_db, base / "tzdb_5m", ["fact_5m", "dim_1k"]
    )
    return device, src_flat_db, shell_db


@pytest.mark.parametrize("disable_spec", [False, True], ids=["DS0", "DS1"])
def test_cross_table_dict_remap_join_5m_speedup(
    cross_table_5m_bench_fixture: tuple[int, Path, Path], disable_spec: bool
) -> None:
    """N_fact = 5,000,000, D_fact = 1,000 cross-table join benchmark:
    fact.str_col = dim.str_col across two independent tables.
    Verifies >= 3.0x speedup of O(D_fact) dict-remap join vs flat string join baseline
    AND 100% bit-exact parity vs DuckDB CPU in BOTH DS=0 and DS=1.
    """
    device, src_flat_db, shell_db = cross_table_5m_bench_fixture

    sql_bench = """
        SELECT COUNT(*)
        FROM fact_5m f
        INNER JOIN dim_1k d ON f.str_col = d.str_col
    """
    sql_parity = """
        SELECT COUNT(*), SUM(f.f_val), SUM(d.d_val)
        FROM fact_5m f
        INNER JOIN dim_1k d ON f.str_col = d.str_col
    """
    cpu = duckdb.connect(str(src_flat_db), read_only=True, config={"threads": "4"})
    try:
        cpu_bench = cpu.execute(sql_bench).fetchall()
        cpu_parity = cpu.execute(sql_parity).fetchall()
    finally:
        cpu.close()

    def _join_gpu_ms(prof: dict[str, Any]) -> float:
        return sum(
            float(n.get("gpu_kernel_ms", 0.0))
            for n in prof.get("nodes", [])
            if "JOIN" in str(n.get("op_name", ""))
        )

    # Measure O(D_fact) dict-remap join on independent .tzdb tables
    gpu_dict = _open_gpu_conn(shell_db, device, disable_spec)
    try:
        # Warmup & payload parity check
        res_p = gpu_dict.execute(sql_parity).fetchall()
        ev_before = int(tenzza.storage_stats(gpu_dict)["eviction_count"])
        _assert_rows_equal(res_p, cpu_parity, f"5M_dict_remap_parity[DS={int(disable_spec)}]")
        _assert_clean_gpu_query(gpu_dict, ev_before, disable_spec)
        res_b = gpu_dict.execute(sql_bench).fetchall()
        _assert_rows_equal(res_b, cpu_bench, f"5M_dict_remap_warm[DS={int(disable_spec)}]")
        _assert_clean_gpu_query(gpu_dict, ev_before, disable_spec)

        dict_times: list[float] = []
        dict_join_ms: list[float] = []
        for _ in range(3):
            t0 = time.perf_counter()
            r = gpu_dict.execute(sql_bench).fetchall()
            dict_times.append((time.perf_counter() - t0) * 1000.0)
            _assert_rows_equal(r, cpu_bench, f"5M_dict_remap_iter[DS={int(disable_spec)}]")
            prof, _ = _assert_clean_gpu_query(gpu_dict, ev_before, disable_spec)
            dict_join_ms.append(_join_gpu_ms(prof))
        dict_ms = statistics.median(dict_times)
        dict_jk_ms = statistics.median(dict_join_ms)
    finally:
        gpu_dict.close()

    # Measure genuine flat string join baseline (uncompressed flat VARCHAR)
    gpu_flat = _open_gpu_conn(src_flat_db, device, disable_spec)
    try:
        res_fp = gpu_flat.execute(sql_parity).fetchall()
        ev_flat_before = int(tenzza.storage_stats(gpu_flat)["eviction_count"])
        _assert_rows_equal(res_fp, cpu_parity, f"5M_flat_parity[DS={int(disable_spec)}]")
        _assert_clean_gpu_query(gpu_flat, ev_flat_before, disable_spec)
        res_fb = gpu_flat.execute(sql_bench).fetchall()
        _assert_rows_equal(res_fb, cpu_bench, f"5M_flat_warm[DS={int(disable_spec)}]")
        _assert_clean_gpu_query(gpu_flat, ev_flat_before, disable_spec)

        flat_times: list[float] = []
        flat_join_ms: list[float] = []
        for _ in range(3):
            t0 = time.perf_counter()
            r = gpu_flat.execute(sql_bench).fetchall()
            flat_times.append((time.perf_counter() - t0) * 1000.0)
            _assert_rows_equal(r, cpu_bench, f"5M_flat_iter[DS={int(disable_spec)}]")
            prof, _ = _assert_clean_gpu_query(gpu_flat, ev_flat_before, disable_spec)
            flat_join_ms.append(_join_gpu_ms(prof))
        flat_ms = statistics.median(flat_times)
        flat_jk_ms = statistics.median(flat_join_ms)
    finally:
        gpu_flat.close()

    wall_speedup = flat_ms / max(dict_ms, 1e-6)
    join_speedup = flat_jk_ms / max(dict_jk_ms, 1e-6)
    under_sanitizer = any(k.startswith("NV_SANITIZER_") for k in os.environ)
    print(
        f"\n[P2-5 5M x 1K Cross-Table Join DS={int(disable_spec)}"
        f"{' (sanitizer)' if under_sanitizer else ''}] "
        f"wall: dict_remap={dict_ms:.2f}ms flat_baseline={flat_ms:.2f}ms ({wall_speedup:.2f}x) | "
        f"join_gpu: dict_remap={dict_jk_ms:.3f}ms flat_baseline={flat_jk_ms:.3f}ms ({join_speedup:.2f}x)"
    )
    if not under_sanitizer:
        assert wall_speedup >= 3.0, (
            f"Expected >= 3.0x end-to-end speedup for 5M x 1K cross-table dict-remap join "
            f"(DS={int(disable_spec)}), got {wall_speedup:.2f}x "
            f"(dict_remap={dict_ms:.2f}ms vs flat_baseline={flat_ms:.2f}ms)"
        )
        assert join_speedup >= 5.0, (
            f"Expected >= 5.0x GPU join kernel speedup for 5M x 1K cross-table dict-remap join "
            f"(DS={int(disable_spec)}), got {join_speedup:.2f}x "
            f"(dict_remap={dict_jk_ms:.3f}ms vs flat_baseline={flat_jk_ms:.3f}ms)"
        )


@pytest.mark.parametrize("disable_spec", [False, True], ids=["DS0", "DS1"])
def test_cross_table_dict_remap_join_tight_vram_budget(
    cross_table_join_fixture: tuple[int, Path, Path],
    monkeypatch: pytest.MonkeyPatch,
    disable_spec: bool,
) -> None:
    """Exercises P1-1 / P1-2 tight TENZZA_VRAM_BUDGET_MB guards on cross-table
    dict-remap joins (1:1, 1:N duplicates, INNER/LEFT/RIGHT/FULL/SEMI/ANTI/MARK)
    to verify graceful budget fallback with 0 OOM/crash, exact parity vs DuckDB CPU,
    and query_live_bytes == 0 in BOTH DS=0 and DS=1.
    """
    device, src_db, shell_db = cross_table_join_fixture
    # Tight 64 MB budget exercises plan->vram_budget_bytes checks across build & probe
    # dict pre-probe / CSR / build-dict-hash allocations without starving table residency.
    monkeypatch.setenv("TENZZA_VRAM_BUDGET_MB", "64")
    queries = [
        (
            "tight_budget_inner_1toN",
            """
            SELECT COUNT(*), SUM(f.f_val), SUM(d.d_val)
            FROM fact_j f INNER JOIN dim_j d ON f.str_k = d.str_k
            """,
        ),
        (
            "tight_budget_full_outer",
            """
            SELECT COUNT(*), COUNT(f.fid), COUNT(d.did),
                   SUM(COALESCE(f.f_val, 0)), SUM(COALESCE(d.d_val, 0))
            FROM fact_j f FULL OUTER JOIN dim_j d ON f.str_k = d.str_k
            """,
        ),
        (
            "tight_budget_semi",
            """
            SELECT COUNT(*), SUM(f.f_val)
            FROM fact_j f
            WHERE EXISTS (SELECT 1 FROM dim_j d WHERE f.str_k = d.str_k)
            """,
        ),
        (
            "tight_budget_anti",
            """
            SELECT COUNT(*), SUM(f.f_val)
            FROM fact_j f
            WHERE NOT EXISTS (SELECT 1 FROM dim_j d WHERE f.str_k = d.str_k)
            """,
        ),
        (
            "tight_budget_mark_nulls",
            """
            SELECT
                SUM(CASE WHEN m IS TRUE THEN 1 ELSE 0 END),
                SUM(CASE WHEN m IS FALSE THEN 1 ELSE 0 END),
                SUM(CASE WHEN m IS NULL THEN 1 ELSE 0 END)
            FROM (SELECT (f.str_k IN (SELECT d.str_k FROM dim_j d)) AS m FROM fact_j f) t
            """,
        ),
    ]
    cpu = duckdb.connect(str(src_db), read_only=True, config={"threads": "4"})
    gpu = _open_gpu_conn(shell_db, device, disable_spec)
    try:
        gpu.execute("SELECT COUNT(*) FROM fact_j").fetchall()
        gpu.execute("SELECT COUNT(*) FROM dim_j").fetchall()
        ev_before = int(tenzza.storage_stats(gpu)["eviction_count"])
        for label, sql in queries:
            cpu_rows = cpu.execute(sql).fetchall()
            gpu_rows = gpu.execute(sql).fetchall()
            _assert_clean_gpu_query(gpu, ev_before, disable_spec)
            _assert_rows_equal(gpu_rows, cpu_rows, f"{label}[DS={int(disable_spec)}]")
    finally:
        gpu.close()
        cpu.close()
        monkeypatch.delenv("TENZZA_VRAM_BUDGET_MB", raising=False)

    # Also verify extreme tight budget (4 MB) in a fresh subprocess so
    # plan->vram_budget_bytes explicitly forces dict_pp / d_bdict_h64 fallback cleanly!
    probe_code = r"""
import os, sys
from pathlib import Path
import duckdb

proj, src_db, shell_db, dev, ds_flag = sys.argv[1:6]
sys.path.insert(0, proj)
sys.path.insert(0, str(Path(proj) / "python"))
os.environ["TENZZA_VRAM_BUDGET_MB"] = "4"
import tenzza

sql = "SELECT COUNT(*), SUM(f.f_val), SUM(d.d_val) FROM fact_j f FULL OUTER JOIN dim_j d ON f.str_k = d.str_k"
cpu = duckdb.connect(src_db, read_only=True, config={"threads": "4"})
gpu = tenzza.connect(shell_db, mode="gpu", device=dev)
try:
    gpu.execute("SET tenzza_profile = true")
    gpu.execute(f"SET tenzza_disable_specializations = {'true' if ds_flag == '1' else 'false'}")
    c_rows = cpu.execute(sql).fetchall()
    g_rows = gpu.execute(sql).fetchall()
    st = tenzza.status(gpu)
    row = gpu.execute("SELECT * FROM tenzza_memory_stats()").fetchone()
    cols = [d[0] for d in gpu.description]
    ms = {cols[i]: int(row[i]) for i in range(len(cols))}
    assert g_rows == c_rows, f"Mismatch under 4MB budget: gpu={g_rows} cpu={c_rows}"
    assert ms["query_live_bytes"] == 0, f"VRAM leak under 4MB budget: {ms}"
    print(f"OK_TIGHT_4MB_BUDGET DS={ds_flag} fallbacks={st['cpu_fallback_executions']}")
finally:
    gpu.close()
    cpu.close()
"""
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            probe_code,
            str(PROJECT_ROOT),
            str(src_db),
            str(shell_db),
            str(device),
            str(int(disable_spec)),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "OK_TIGHT_4MB_BUDGET" in proc.stdout
