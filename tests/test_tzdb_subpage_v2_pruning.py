# SPDX-License-Identifier: Apache-2.0
"""End-to-end verification of Phase 4 Slice P4-6 (AC-10.1):
- `.tzdb` Sub-Page v2 reset points (`DELTA_FOR_BP`, ZigZag `BYTE_SPLIT`, `RLE`, Ref codecs)
- Compact post-footer `TZDB_SEC_SUBPAGE_STATS` (`<= +2%` file size overhead across outer codecs)
- `>= 3x` reduction in filter-column bytes read on selective range/boundary RGs via `GpuScheduler`
- `GpuScheduler` (`scan_agg_wave` & `sip_probe_wave`) `bloom64`, opt-in `SkipIndex`, `IN_SET`,
  and `NE` pruning with exact DuckDB 1.3.0 parity (NULLs, negatives, empty & boundary matches)
- 100% backward compatibility reading legacy `TZDB0001` `.tzdb` files without `TZDB_SEC_SUBPAGE_STATS`.
"""

from __future__ import annotations

import os
import re
import struct
import sys
from pathlib import Path

import duckdb
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(PROJECT_ROOT), str(PROJECT_ROOT / "python")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import tenzza  # noqa: E402

TZDB_MAGIC_BYTES = b"TZDB0001"
TZDB_FOOTER_FLAG_SUBPAGE_INDEX = 16
TZDB_FOOTER_FLAG_SUBPAGE_STATS = 32
TZDB_EXT_SEC_MAGIC = 0x53585A54  # "TZXS"
TZDB_SEC_SUBPAGE_STATS = 1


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


def _read_proc_io_bytes() -> tuple[int, int]:
    """Returns (read_bytes, rchar) from Linux /proc/self/io.
    Under O_DIRECT + io_uring, actual disk I/O bytes are accounted in `read_bytes`;
    under buffered pread fallback, they are accounted in `rchar`."""
    read_bytes = 0
    rchar = 0
    with open("/proc/self/io", "r", encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("read_bytes:"):
                read_bytes = int(line.split(":", 1)[1].strip())
            elif line.startswith("rchar:"):
                rchar = int(line.split(":", 1)[1].strip())
    return read_bytes, rchar


def _measure_io_delta(before: tuple[int, int], after: tuple[int, int]) -> int:
    d_read = after[0] - before[0]
    d_rchar = after[1] - before[1]
    return d_read if d_read > 0 else d_rchar


def _align_up_8(v: int) -> int:
    return (v + 7) & ~7


def _inspect_tzdb_v2_ext_section(tzdb_path: Path) -> tuple[bool, bool, int]:
    """Returns (has_subpage_index, has_subpage_stats_ext, ext_entry_count)."""
    data = tzdb_path.read_bytes()
    assert data[:8] == TZDB_MAGIC_BYTES
    (
        _ver,
        sb_flags,
        num_cols,
        _num_stripes,
        _total_rows,
        footer_off,
        footer_cb,
        footer_ub,
        footer_codec,
        _num_chunks,
    ) = struct.unpack_from("<IIIIQQQQII", data, 8)
    assert sb_flags == 0
    if footer_codec == 0:
        f_flags = struct.unpack_from("<I", data, footer_off + 20)[0]
    else:
        # Compact footers (< 64 KiB) are uncompressed; for larger ones inspect ext section directly.
        f_flags = TZDB_FOOTER_FLAG_SUBPAGE_INDEX
    has_sp_idx = bool(f_flags & TZDB_FOOTER_FLAG_SUBPAGE_INDEX)
    ext_off = _align_up_8(footer_off + footer_cb)
    if ext_off + 32 <= len(data):
        magic, ver, sec_id, entry_cnt, pay_bytes, _eflags, _crc = struct.unpack_from(
            "<IIIIIIQ", data, ext_off
        )
        if magic == TZDB_EXT_SEC_MAGIC and ver == 1 and sec_id == TZDB_SEC_SUBPAGE_STATS:
            assert entry_cnt == num_cols
            assert pay_bytes == num_cols * 40
            if footer_codec == 0:
                assert bool(f_flags & TZDB_FOOTER_FLAG_SUBPAGE_STATS)
            return has_sp_idx, True, int(entry_cnt)
    if footer_codec == 0:
        assert not bool(f_flags & TZDB_FOOTER_FLAG_SUBPAGE_STATS)
    return has_sp_idx, False, 0


def _create_shell_db_from_ref(ref_db: Path, shell_db: Path, tables: list[str]) -> None:
    ref = duckdb.connect(str(ref_db), read_only=True, config={"threads": "4"})
    sh = duckdb.connect(str(shell_db), config={"threads": "4"})
    try:
        for t in tables:
            cols = ref.execute(f"DESCRIBE {t}").fetchall()
            col_defs = ", ".join(
                f'"{c[0]}" {c[1]}' + (" NOT NULL" if c[2] == "NO" else "") for c in cols
            )
            sh.execute(f"CREATE TABLE {t} ({col_defs})")
        sh.execute("CHECKPOINT")
    finally:
        sh.close()
        ref.close()


def _assert_rows_equal(got: list[tuple], exp: list[tuple], label: str) -> None:
    assert len(got) == len(exp), f"{label}: row count mismatch got={len(got)} exp={len(exp)}"
    def _norm(row: tuple) -> tuple:
        out = []
        for v in row:
            if v is None:
                out.append((0, 0))
            elif isinstance(v, float) and v != v:
                out.append((2, 0))
            else:
                out.append((1, v))
        return tuple(out)
    assert sorted(_norm(r) for r in got) == sorted(_norm(r) for r in exp), (
        f"{label}: got={got[:5]} exp={exp[:5]}"
    )


def test_subpage_v2_filter_byte_reduction_and_size_overhead(tmp_path: Path) -> None:
    """Verifies:
    1. `<= +2%` `.tzdb` file size overhead with `TZDB_SEC_SUBPAGE_STATS` + v2 reset points
       across `none`, `lz4`, and `zstd` outer codecs.
    2. `>= 3x` reduction in filter-column bytes read on selective range & RG-boundary queries
       (measured via OS `/proc/self/io` `rchar` AND `tenzza.scheduler_stats`).
    3. Exact DuckDB 1.3.0 parity on `DELTA_FOR_BP`, ZigZag `BYTE_SPLIT`, `RLE`, and payload
       sub-page queries in `GpuScheduler`.
    """
    gpu_device = _detect_gpu_device()
    if gpu_device is None:
        pytest.skip("GPU device unavailable")

    n_rows = 491_520  # 4 full RGs (64 sub-pages of 7,680 rows each)
    ref_db = tmp_path / "v2_range_ref.duckdb"
    con_init = duckdb.connect(str(ref_db), config={"threads": "4"})
    try:
        con_init.execute(
            f"""
            CREATE TABLE facts_v2 AS
            SELECT
                CAST((i // 7680) * 1000000000 + (hash(i) & 536870911::UBIGINT) AS BIGINT) AS k_range,
                CAST(1000000 + i * 5 + (i % 7) AS BIGINT) AS k_delta,
                CAST(500000 + (i // 16) * 3 - (i % 16) * 2 AS BIGINT) AS k_zz,
                CAST(i // 4000 AS INTEGER) AS k_rle,
                CAST(1000000 + i * 5 + (i % 7) + (i % 5) AS BIGINT) AS k_ref,
                CASE WHEN i % 19 = 0 THEN NULL
                     ELSE CAST(((hash(i + 7) & 1048575::UBIGINT)::BIGINT) - 524288 AS BIGINT)
                END AS pay_i64,
                CAST(i % 16 AS INTEGER) AS grp
            FROM range({n_rows}) t(i);
            CHECKPOINT;
            """
        )
    finally:
        con_init.close()

    # 1. Verify <= +2% size overhead and TZDB_SEC_SUBPAGE_STATS presence across outer codecs.
    size_lines: list[str] = []
    wcon = tenzza.connect(str(ref_db), mode="auto", device="cpu", cpu_threads=4)
    try:
        for codec in ("none", "lz4", "zstd"):
            v2_tz = tmp_path / f"v2_{codec}.tzdb"
            leg_tz = tmp_path / f"leg_{codec}.tzdb"
            wcon.execute(
                f"COPY (SELECT * FROM facts_v2) TO '{v2_tz}' "
                f"(FORMAT TENZZA, CODEC '{codec}', SUBPAGE_INDEX true)"
            )
            wcon.execute(
                f"COPY (SELECT * FROM facts_v2) TO '{leg_tz}' "
                f"(FORMAT TENZZA, CODEC '{codec}', SUBPAGE_INDEX false)"
            )
            sz_v2 = v2_tz.stat().st_size
            sz_leg = leg_tz.stat().st_size
            delta_pct = (sz_v2 - sz_leg) * 100.0 / sz_leg
            size_lines.append(f"{codec}: leg={sz_leg}B v2={sz_v2}B delta={delta_pct:+.3f}%")
            assert sz_v2 * 100 <= sz_leg * 102, (
                f"[{codec}] v2 size overhead > +2%: leg={sz_leg}, v2={sz_v2} ({delta_pct:+.3f}%)"
            )
            has_idx_v2, has_ext_v2, n_ent = _inspect_tzdb_v2_ext_section(v2_tz)
            has_idx_leg, has_ext_leg, _ = _inspect_tzdb_v2_ext_section(leg_tz)
            assert has_idx_v2 and has_ext_v2 and n_ent == 7
            assert (not has_idx_leg) and (not has_ext_leg)
    finally:
        wcon.close()

    # 2. Measure actual filter-column bytes read (v2 vs legacy) on selective range & boundary RGs.
    shell_v2 = tmp_path / "v2_lz4.duckdb"
    shell_leg = tmp_path / "leg_lz4.duckdb"
    _create_shell_db_from_ref(ref_db, shell_v2, ["facts_v2"])
    _create_shell_db_from_ref(ref_db, shell_leg, ["facts_v2"])

    ref_con = duckdb.connect(str(ref_db), read_only=True, config={"threads": "4"})
    v2_con = tenzza.connect(
        str(shell_v2), mode="auto", device=gpu_device, scheduler="gpu", read_only=True, cpu_threads=4
    )
    leg_con = tenzza.connect(
        str(shell_leg), mode="auto", device=gpu_device, scheduler="gpu", read_only=True, cpu_threads=4
    )
    try:
        # Warm up both handles (and index cache) with a selective GPU query so open/footer
        # metadata reads don't distort steady-state per-query filter-column byte measurement.
        q_warm = "SELECT COUNT(*) FROM facts_v2 WHERE k_range BETWEEN 0 AND 1000000"
        exp_warm = ref_con.execute(q_warm).fetchall()
        assert v2_con.execute(q_warm).fetchall() == exp_warm
        assert leg_con.execute(q_warm).fetchall() == exp_warm

        # Selective single-sub-page range inside RG 0 (sub-page 10 of 16; RG 0 ZoneMap matches!).
        q_range = (
            "SELECT COUNT(*) FROM facts_v2 "
            "WHERE k_range BETWEEN 10000000000 AND 10536870911"
        )
        exp_range = ref_con.execute(q_range).fetchall()

        r0 = _read_proc_io_bytes()
        got_v2_range = v2_con.execute(q_range).fetchall()
        bytes_v2_range = _measure_io_delta(r0, _read_proc_io_bytes())
        st_v2_range = tenzza.scheduler_stats(v2_con)

        r1 = _read_proc_io_bytes()
        got_leg_range = leg_con.execute(q_range).fetchall()
        bytes_leg_range = _measure_io_delta(r1, _read_proc_io_bytes())
        st_leg_range = tenzza.scheduler_stats(leg_con)

        assert got_v2_range == exp_range and got_leg_range == exp_range
        assert st_v2_range.active_scheduler == "gpu" and st_v2_range.gpu_fallback_to_cpu_count == 0, st_v2_range
        assert st_leg_range.active_scheduler == "gpu" and st_leg_range.gpu_fallback_to_cpu_count == 0, st_leg_range
        ratio_range = bytes_leg_range / max(1, bytes_v2_range)
        assert ratio_range >= 3.0, (
            f"Expected >= 3x filter-column byte reduction on selective range query: "
            f"v2={bytes_v2_range}B leg={bytes_leg_range}B ratio={ratio_range:.2f}x"
        )
        assert st_v2_range.subpages_skipped >= 63, f"Expected >= 63 skipped sub-pages, got {st_v2_range}"
        assert st_v2_range.subpages_read == 1, f"Expected exactly 1 surviving filter sub-page read, got {st_v2_range}"

        # Boundary range crossing RG 0 sub-page 15 and RG 1 sub-page 0 (2 of 32 sub-pages across 2 RGs).
        q_boundary = (
            "SELECT COUNT(*), COUNT(pay_i64), SUM(pay_i64), MIN(pay_i64), MAX(pay_i64) "
            "FROM facts_v2 WHERE k_range BETWEEN 15000000000 AND 16536870911"
        )
        exp_bnd = ref_con.execute(q_boundary).fetchall()
        r2 = _read_proc_io_bytes()
        got_v2_bnd = v2_con.execute(q_boundary).fetchall()
        bytes_v2_bnd = _measure_io_delta(r2, _read_proc_io_bytes())
        st_v2_bnd = tenzza.scheduler_stats(v2_con)

        r3 = _read_proc_io_bytes()
        got_leg_bnd = leg_con.execute(q_boundary).fetchall()
        bytes_leg_bnd = _measure_io_delta(r3, _read_proc_io_bytes())
        assert got_v2_bnd == exp_bnd and got_leg_bnd == exp_bnd
        ratio_bnd = bytes_leg_bnd / max(1, bytes_v2_bnd)
        assert ratio_bnd >= 3.0, (
            f"Expected >= 3x filter+payload byte reduction on boundary query: "
            f"v2={bytes_v2_bnd}B leg={bytes_leg_bnd}B ratio={ratio_bnd:.2f}x"
        )
        assert st_v2_bnd.subpages_skipped >= 62
        assert st_v2_bnd.subpages_read == 2

        # Verify GPU v2 reset-point decode on DELTA_FOR_BP, ZigZag BYTE_SPLIT, and RLE columns!
        v2_codec_queries = [
            ("delta_filter_agg",
             "SELECT grp, COUNT(*), SUM(k_delta), MIN(k_delta), MAX(k_delta) "
             "FROM facts_v2 WHERE k_delta BETWEEN 1500000 AND 1520000 GROUP BY grp"),
            ("zz_bs_filter_agg",
             "SELECT grp, COUNT(*), SUM(k_zz), MIN(k_zz), MAX(k_zz) "
             "FROM facts_v2 WHERE k_zz BETWEEN 515000 AND 518000 GROUP BY grp"),
            ("rle_filter_agg",
             "SELECT grp, COUNT(*), SUM(pay_i64) FROM facts_v2 WHERE k_rle IN (10, 45, 90) GROUP BY grp"),
            ("delta_payload_selective",
             "SELECT COUNT(*), SUM(k_delta), SUM(k_zz), SUM(k_rle) "
             "FROM facts_v2 WHERE k_range BETWEEN 20000000000 AND 20536870911"),
        ]
        for label, sql in v2_codec_queries:
            exp = ref_con.execute(sql).fetchall()
            got = v2_con.execute(sql).fetchall()
            _assert_rows_equal(got, exp, label)
            st = tenzza.scheduler_stats(v2_con)
            assert st.active_scheduler == "gpu" and st.gpu_fallback_to_cpu_count == 0, (label, st)

        print(
            f"\n[P4-6 METRICS] range_ratio={ratio_range:.2f}x (v2={bytes_v2_range}B vs leg={bytes_leg_range}B) | "
            f"boundary_ratio={ratio_bnd:.2f}x (v2={bytes_v2_bnd}B vs leg={bytes_leg_bnd}B) | "
            + " | ".join(size_lines)
        )
    finally:
        v2_con.close()
        leg_con.close()
        ref_con.close()


def test_gpu_scheduler_bloom64_skipindex_inset_ne_pruning(tmp_path: Path) -> None:
    """Verifies `bloom64`, opt-in `SkipIndex`, exact `IN_SET`, and `NE` pruning in
    `GpuScheduler` (`scan_agg_wave` & `sip_probe_wave`) with exact DuckDB 1.3.0 parity."""
    gpu_device = _detect_gpu_device()
    if gpu_device is None:
        pytest.skip("GPU device unavailable")

    n_rows = 491_520  # 4 full RGs (64 sub-pages)
    ref_db = tmp_path / "pruning_ref.duckdb"
    shell_db = tmp_path / "pruning_shell.duckdb"
    tzdb_path = tmp_path / "pruning_shell.tzdb"

    dim_sql = """
        CREATE TABLE dim_keys AS
        SELECT CAST(i AS BIGINT) AS dk, CAST(i * 10 AS BIGINT) AS dpay
        FROM range(0, 4000, 10) t(i);
    """

    con_init = duckdb.connect(str(ref_db), config={"threads": "4"})
    try:
        con_init.execute(
            f"""
            CREATE TABLE prune_t AS
            SELECT
                CAST(i % 5000 AS BIGINT) AS jk,
                CAST((i // 122880) * 100000 + (i % 10) * 100 AS BIGINT) AS sparse_id,
                CAST((i % 2000) * 2 AS BIGINT) AS dense_skip_id,
                CASE
                    WHEN i < 122880 THEN 10::INTEGER
                    WHEN i < 245760 THEN 20::INTEGER
                    WHEN i < 368640 THEN (CASE WHEN i % 100 = 0 THEN NULL ELSE 10::INTEGER END)
                    ELSE CAST((i % 3) * 10 + 10 AS INTEGER)
                END AS const_rg_col,
                CASE
                    WHEN i % 17 = 0 THEN NULL
                    ELSE CAST(-500000 + (i // 122880) * 100000 + (i % 50) * 10 AS BIGINT)
                END AS neg_col,
                CAST((hash(i + 13) & 4294967295::UBIGINT)::BIGINT - 2147483648 AS BIGINT) AS val
            FROM range({n_rows}) t(i);
            {dim_sql}
            CHECKPOINT;
            """
        )
    finally:
        con_init.close()

    _create_shell_db_from_ref(ref_db, shell_db, ["prune_t"])
    sh_dim = duckdb.connect(str(shell_db), config={"threads": "4"})
    try:
        sh_dim.execute(dim_sql)
        sh_dim.execute("CHECKPOINT")
    finally:
        sh_dim.close()

    # Write with SKIP_INDEX true + SUBPAGE_INDEX true to test both bloom64 & opt-in SkipIndex!
    wcon = tenzza.connect(str(ref_db), mode="auto", device="cpu", cpu_threads=4)
    try:
        wcon.execute(
            f"COPY (SELECT * FROM prune_t) TO '{tzdb_path}' "
            f"(FORMAT TENZZA, CODEC 'lz4', SKIP_INDEX true, SUBPAGE_INDEX true)"
        )
    finally:
        wcon.close()

    ref_con = duckdb.connect(str(ref_db), read_only=True, config={"threads": "4"})
    gpu_con = tenzza.connect(
        str(shell_db), mode="auto", device=gpu_device, scheduler="gpu", read_only=True, cpu_threads=4
    )
    try:
        # (name, sql, min_skipped_subpages, expect_zero_read)
        scan_cases = [
            # 1. bloom64 EQ miss inside [min, max] = [0, 900] of RG 0 -> all 64 sub-pages pruned!
            ("bloom64_eq_miss",
             "SELECT COUNT(*), SUM(val) FROM prune_t WHERE sparse_id = 55", 64, True),
            # 2. bloom64 EQ hit -> matches RG 0 only (prunes RG 1..3 = 48 sub-pages!)
            ("bloom64_eq_hit",
             "SELECT COUNT(*), SUM(val) FROM prune_t WHERE sparse_id = 300", 48, False),
            # 3. bloom64 IN_SET all-miss inside [min, max] -> all 64 sub-pages pruned!
            ("bloom64_inset_miss",
             "SELECT COUNT(*), SUM(val) FROM prune_t WHERE sparse_id IN (55, 155, 100055)", 64, True),
            # 4. opt-in SkipIndex EQ miss (2000 distinct even values saturate bloom64, 1001 is odd!)
            ("skipindex_eq_miss",
             "SELECT COUNT(*), SUM(val) FROM prune_t WHERE dense_skip_id = 1001", 64, True),
            # 5. opt-in SkipIndex IN_SET all-miss (all odd values inside [0, 3998]!)
            ("skipindex_inset_miss",
             "SELECT COUNT(*), SUM(val) FROM prune_t WHERE dense_skip_id IN (101, 501, 1001, 3997)",
             64, True),
            # 6. opt-in SkipIndex EQ hit (must NOT false-negative!)
            ("skipindex_eq_hit",
             "SELECT COUNT(*), SUM(val) FROM prune_t WHERE dense_skip_id = 1000", 0, False),
            # 7. NE constant-RG pruning: const_rg_col <> 10 prunes RG 0 (all-10, 0 nulls -> >=16 skipped!)
            ("ne_prune_rg0",
             "SELECT COUNT(*), SUM(val) FROM prune_t WHERE const_rg_col <> 10", 16, False),
            # 8. NE constant-RG pruning: const_rg_col <> 20 prunes RG 1 (all-20, 0 nulls -> >=16 skipped!)
            ("ne_prune_rg1",
             "SELECT COUNT(*), SUM(val) FROM prune_t WHERE const_rg_col <> 20", 16, False),
            # 9. IN_SET negative values: empty miss across all 4 RGs -> 64 skipped!
            ("inset_neg_miss",
             "SELECT COUNT(*), SUM(val) FROM prune_t WHERE neg_col IN (-499995, -399995, -299995)",
             64, True),
            # 10. IN_SET negative boundary & multi-RG selective hit (RG 0 & RG 2 only -> >=32 skipped!)
            ("inset_neg_hit_rg0_rg2",
             "SELECT COUNT(*), SUM(val), MIN(neg_col), MAX(neg_col) "
             "FROM prune_t WHERE neg_col IN (-500000, -299510)", 32, False),
        ]
        for label, sql, min_skip, expect_zero_read in scan_cases:
            exp = ref_con.execute(sql).fetchall()
            got = gpu_con.execute(sql).fetchall()
            _assert_rows_equal(got, exp, label)
            st = tenzza.scheduler_stats(gpu_con)
            assert st.active_scheduler == "gpu" and st.gpu_fallback_to_cpu_count == 0, (label, st)
            assert st.subpages_skipped >= min_skip, (
                f"{label}: expected subpages_skipped >= {min_skip}, got {st}"
            )
            if expect_zero_read:
                assert st.subpages_read == 0, f"{label}: expected subpages_read == 0, got {st}"

        # 11. SIP probe wave pruning: bloom64, SkipIndex, IN_SET, and NE on probe side!
        sip_cases = [
            ("sip_bloom64_miss",
             "SELECT COUNT(*), SUM(p.val), SUM(d.dpay) "
             "FROM prune_t p JOIN dim_keys d ON p.jk = d.dk WHERE p.sparse_id = 55", 64),
            ("sip_skipindex_miss",
             "SELECT COUNT(*), SUM(p.val), SUM(d.dpay) "
             "FROM prune_t p JOIN dim_keys d ON p.jk = d.dk WHERE p.dense_skip_id = 1001", 64),
            ("sip_inset_neg_hit",
             "SELECT COUNT(*), SUM(p.val), SUM(d.dpay) "
             "FROM prune_t p JOIN dim_keys d ON p.jk = d.dk WHERE p.neg_col IN (-500000, -299510)",
             32),
            ("sip_ne_const_prune",
             "SELECT COUNT(*), SUM(p.val), SUM(d.dpay) "
             "FROM prune_t p JOIN dim_keys d ON p.jk = d.dk WHERE p.const_rg_col <> 10", 16),
        ]
        for label, sql, min_skip in sip_cases:
            exp = ref_con.execute(sql).fetchall()
            got = gpu_con.execute(sql).fetchall()
            _assert_rows_equal(got, exp, label)
            st = tenzza.scheduler_stats(gpu_con)
            assert st.active_scheduler == "gpu" and st.gpu_fallback_to_cpu_count == 0, (label, st)
            assert st.subpages_skipped >= min_skip, (
                f"{label}: expected subpages_skipped >= {min_skip}, got {st}"
            )
    finally:
        gpu_con.close()
        ref_con.close()


def test_legacy_tzdb0001_backward_compat_gpu_scheduler(tmp_path: Path) -> None:
    """Verifies 100% backward compatibility reading legacy `TZDB0001` `.tzdb` files
    (written with `SUBPAGE_INDEX false`, zero `TZDB_SEC_SUBPAGE_STATS`) through both
    `tenzza_scan_tzdb` and `GpuScheduler` (`scheduler='gpu'`), including NULLs, floats/NaN/-0.0."""
    gpu_device = _detect_gpu_device()
    if gpu_device is None:
        pytest.skip("GPU device unavailable")

    n_rows = 260_000  # 2 full RGs + 14,240-row tail RG
    ref_db = tmp_path / "legacy_ref.duckdb"
    shell_db = tmp_path / "legacy_shell.duckdb"
    tzdb_path = tmp_path / "legacy_shell.tzdb"

    con_init = duckdb.connect(str(ref_db), config={"threads": "4"})
    try:
        con_init.execute(
            f"""
            CREATE TABLE leg_t AS
            SELECT
                CAST(i AS BIGINT) AS id,
                CASE WHEN i % 23 = 0 THEN NULL ELSE CAST(i % 32 AS INTEGER) END AS grp,
                CASE
                    WHEN i % 31 = 0 THEN NULL
                    WHEN i % 71 = 0 THEN CAST('-0.0' AS DOUBLE)
                    WHEN i % 97 = 0 THEN CAST('NaN' AS DOUBLE)
                    ELSE CAST((i % 200) - 100 AS DOUBLE) / 4.0
                END AS val_f64,
                CAST((i % 50) * 10 - 250 AS BIGINT) AS val_i64
            FROM range({n_rows}) t(i);
            CHECKPOINT;
            """
        )
    finally:
        con_init.close()

    _create_shell_db_from_ref(ref_db, shell_db, ["leg_t"])

    wcon = tenzza.connect(str(ref_db), mode="auto", device="cpu", cpu_threads=4)
    try:
        wcon.execute(
            f"COPY (SELECT * FROM leg_t) TO '{tzdb_path}' "
            f"(FORMAT TENZZA, CODEC 'zstd', SUBPAGE_INDEX false)"
        )
    finally:
        wcon.close()

    has_idx, has_ext, _ = _inspect_tzdb_v2_ext_section(tzdb_path)
    assert (not has_idx) and (not has_ext)

    ref_con = duckdb.connect(str(ref_db), read_only=True, config={"threads": "4"})
    gpu_con = tenzza.connect(
        str(shell_db), mode="auto", device=gpu_device, scheduler="gpu", read_only=True, cpu_threads=4
    )
    try:
        # 1. Direct tenzza_scan_tzdb parity on legacy TZDB0001.
        scan_sql = "SELECT COUNT(*), COUNT(grp), SUM(val_i64), MIN(val_f64), MAX(val_f64) FROM {src}"
        _assert_rows_equal(
            gpu_con.execute(scan_sql.format(src=f"tenzza_scan_tzdb('{tzdb_path}')")).fetchall(),
            ref_con.execute(scan_sql.format(src="leg_t")).fetchall(),
            "legacy_scan_tzdb",
        )

        # 2. GpuScheduler parity on legacy TZDB0001 (range, IN_SET, NE, IS NULL, float NaN/-0.0).
        queries = [
            ("leg_range", "SELECT COUNT(*), SUM(val_i64) FROM leg_t WHERE id BETWEEN 50000 AND 150000"),
            ("leg_inset", "SELECT grp, COUNT(*), SUM(val_i64) FROM leg_t WHERE val_i64 IN (-250, 0, 240) GROUP BY grp"),
            ("leg_ne", "SELECT COUNT(*), SUM(val_i64) FROM leg_t WHERE grp <> 5"),
            ("leg_isnull", "SELECT COUNT(*), SUM(id) FROM leg_t WHERE grp IS NULL"),
            ("leg_float_gt", "SELECT COUNT(*), SUM(val_i64) FROM leg_t WHERE val_f64 > 20.0"),
        ]
        for label, sql in queries:
            exp = ref_con.execute(sql).fetchall()
            got = gpu_con.execute(sql).fetchall()
            _assert_rows_equal(got, exp, label)
            st = tenzza.scheduler_stats(gpu_con)
            assert st.active_scheduler == "gpu" and st.gpu_fallback_to_cpu_count == 0, (label, st)
    finally:
        gpu_con.close()
        ref_con.close()


def test_r1_regressions_varchar_ref_mask_truncated_ext_and_zero_bloom64(tmp_path: Path) -> None:
    """R1 review regression suite:
    1. VARCHAR_REF_MASK with zone_map.null_count >= sp_rows (SP 0 having 0 NULLs, SP 1..15 partial
       NULLs): on-disk TZDB_SEC_SUBPAGE_STATS for SP 0 has ALL_NULL==0, ALL_VALID==1, HAS_MIN_MAX==1,
       and SQL queries over s1 return exact DuckDB 1.3.0 parity (zero false prunes).
    2. Truncated post-footer TZDB_SEC_SUBPAGE_STATS (raw[:ext_off + 16]) fails closed with
       "tzdb truncated TZDB_SEC_SUBPAGE_STATS section".
    3. Unpopulated bloom64 == 0ULL on a non-empty chunk never causes false pruning in GpuScheduler.
    """
    gpu_device = _detect_gpu_device()
    if gpu_device is None:
        pytest.skip("GPU device unavailable")

    # --- 1. VARCHAR_REF_MASK with SP 0 = 0 NULLs and RG-wide null_count > 7,680 ---
    n_rows = 122_880
    ref_vref = tmp_path / "vref_ref.duckdb"
    tz_vref = tmp_path / "vref.tzdb"
    con_init = duckdb.connect(str(ref_vref), config={"threads": "4"})
    try:
        con_init.execute(
            f"""
            CREATE TABLE vref_t AS
            SELECT
                'https://example.org/item/' || CAST(i % 2000 AS VARCHAR) AS s0,
                CASE
                    WHEN i < 7680 THEN 'https://example.org/item/' || CAST(i % 2000 AS VARCHAR)
                    WHEN (i % 5) = 0 THEN NULL
                    ELSE 'https://example.org/item/' || CAST(i % 2000 AS VARCHAR)
                END AS s1
            FROM range({n_rows}) t(i);
            CHECKPOINT;
            """
        )
    finally:
        con_init.close()

    wcon = tenzza.connect(str(ref_vref), mode="auto", device="cpu", cpu_threads=4)
    try:
        wcon.execute(
            f"COPY (SELECT * FROM vref_t) TO '{tz_vref}' "
            f"(FORMAT TENZZA, CODEC 'none', SUBPAGE_INDEX true)"
        )
        info = wcon.execute("SELECT * FROM tenzza_tzdb_info(?)", [str(tz_vref)]).fetchall()
        s1_info = [r for r in info if r[0] == "s1"]
        assert s1_info and "VARCHAR_REF_MASK" in str(s1_info[0][5]), f"Expected VARCHAR_REF_MASK, got {info}"

        # Parse on-disk TZDB_SEC_SUBPAGE_STATS for col 1 (s1) SP 0 (uncompressed under CODEC 'none').
        raw = tz_vref.read_bytes()
        footer_off, footer_cb = struct.unpack_from("<QQ", raw, 32)
        ext_off = _align_up_8(footer_off + footer_cb)
        magic, ver, sec_id, entry_cnt, pay_bytes, _ef, _crc = struct.unpack_from("<IIIIIIQ", raw, ext_off)
        assert magic == TZDB_EXT_SEC_MAGIC and ver == 1 and sec_id == TZDB_SEC_SUBPAGE_STATS and entry_cnt == 2
        # Col 1 TzdbSubPageStatsColDirEntry (40 bytes at ext_off + 32 + 40)
        s_off, s_cb, s_ub, _r_off, _r_cb, _r_ub, _nrgs, s_codec, s_flags, _res = struct.unpack_from(
            "<QIIQIIIBBH", raw, ext_off + 32 + 40
        )
        assert s_codec == 0 and (s_flags & 1) != 0 and s_cb == 16 * 24 and s_ub == 16 * 24
        sp0_min, sp0_max, sp0_nulls, sp0_flags = struct.unpack_from("<QQII", raw, s_off)
        assert sp0_nulls == 0, f"Expected SP 0 null_count == 0, got {sp0_nulls}"
        assert (sp0_flags & 32) == 0, f"SP 0 falsely marked ALL_NULL: flags=0x{sp0_flags:x}"
        assert (sp0_flags & 64) != 0, f"SP 0 missing ALL_VALID: flags=0x{sp0_flags:x}"
        assert (sp0_flags & 1) != 0 and (sp0_flags & 8) != 0, (
            f"SP 0 missing HAS_MIN_MAX | VARCHAR_PREFIX8: flags=0x{sp0_flags:x}"
        )
        assert sp0_min <= sp0_max

        # Verify SQL parity on s1 (exact match, NULL, NOT NULL, range) via tenzza_scan_tzdb!
        for sql_tpl in (
            "SELECT COUNT(*) FROM {src} WHERE s1 = 'https://example.org/item/42'",
            "SELECT COUNT(*) FROM {src} WHERE s1 IS NULL",
            "SELECT COUNT(*) FROM {src} WHERE s1 IS NOT NULL",
            "SELECT COUNT(*) FROM {src} WHERE s1 >= 'https://example.org/item/1990'",
        ):
            got = wcon.execute(sql_tpl.format(src=f"tenzza_scan_tzdb('{tz_vref}')")).fetchall()
            exp = wcon.execute(sql_tpl.format(src="vref_t")).fetchall()
            assert got == exp, f"vref parity mismatch for {sql_tpl}: got={got} exp={exp}"

        # --- 2. Truncated post-footer TZDB_SEC_SUBPAGE_STATS must fail closed ---
        trunc_tz = tmp_path / "vref_trunc.tzdb"
        trunc_tz.write_bytes(raw[: ext_off + 16])
        with pytest.raises(Exception, match="tzdb truncated TZDB_SEC_SUBPAGE_STATS section"):
            wcon.execute("SELECT * FROM tenzza_tzdb_info(?)", [str(trunc_tz)]).fetchall()
    finally:
        wcon.close()

    # --- 3. Unpopulated bloom64 == 0ULL on non-empty chunk must NEVER falsely prune ---
    b_ref = tmp_path / "bloom0_ref.duckdb"
    b_shell = tmp_path / "bloom0_shell.duckdb"
    b_tz = tmp_path / "bloom0_shell.tzdb"
    con_b = duckdb.connect(str(b_ref), config={"threads": "4"})
    try:
        con_b.execute(
            """
            CREATE TABLE b0_t AS
            SELECT
                CAST((i % 100) * 7 AS BIGINT) AS k,
                CAST(i % 1000 AS BIGINT) AS v
            FROM range(122880) t(i);
            CHECKPOINT;
            """
        )
    finally:
        con_b.close()
    _create_shell_db_from_ref(b_ref, b_shell, ["b0_t"])

    wb = tenzza.connect(str(b_ref), mode="auto", device="cpu", cpu_threads=4)
    try:
        wb.execute(
            f"COPY (SELECT * FROM b0_t) TO '{b_tz}' "
            f"(FORMAT TENZZA, CODEC 'none', SUBPAGE_INDEX true)"
        )
    finally:
        wb.close()

    # Zero out zone_map.bloom64 (offset 120 in 136B TzdbChunkDesc) for col 0 on disk!
    buf = bytearray(b_tz.read_bytes())
    num_cols, num_stripes = struct.unpack_from("<II", buf, 16)
    f_off, _f_cb, _f_ub, f_codec = struct.unpack_from("<QQQI", buf, 32)
    assert num_cols == 2 and f_codec == 0
    col0_entry_off = f_off + 32 + num_cols * 136 + num_stripes * 40
    chunks_off, chunks_cb, chunks_ub = struct.unpack_from("<QII", buf, col0_entry_off)
    chunks_codec = buf[col0_entry_off + 44]
    assert chunks_codec == 0 and chunks_cb == 136 and chunks_ub == 136
    old_bloom64 = struct.unpack_from("<Q", buf, chunks_off + 120)[0]
    assert old_bloom64 != 0
    struct.pack_into("<Q", buf, chunks_off + 120, 0)
    b_tz.write_bytes(bytes(buf))

    ref_bc = duckdb.connect(str(b_ref), read_only=True, config={"threads": "4"})
    gpu_bc = tenzza.connect(
        str(b_shell), mode="auto", device=gpu_device, scheduler="gpu", read_only=True, cpu_threads=4
    )
    try:
        for sql in (
            "SELECT COUNT(*), SUM(v) FROM b0_t WHERE k = 42",
            "SELECT COUNT(*), SUM(v) FROM b0_t WHERE k IN (42, 84)",
        ):
            exp = ref_bc.execute(sql).fetchall()
            got = gpu_bc.execute(sql).fetchall()
            assert got == exp and got[0][0] > 0, f"bloom64==0 falsely pruned {sql}: got={got} exp={exp}"
            st = tenzza.scheduler_stats(gpu_bc)
            assert st.active_scheduler == "gpu" and st.gpu_fallback_to_cpu_count == 0, st
    finally:
        gpu_bc.close()
        ref_bc.close()
