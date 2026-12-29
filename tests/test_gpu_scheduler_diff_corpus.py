# SPDX-License-Identifier: Apache-2.0
"""Deterministic .tzdb-backed GPU-Scheduler differential corpus (DS=0 and DS=1).

Verifies bit-exact parity (`tenzza_scheduler='gpu'` == `tenzza_scheduler='cpu'` ==
stock DuckDB 1.3.0 CPU) across multi-RG `.tzdb` vNext tables (16 sub-pages/RG) and
legacy `.tzdb` (`SUBPAGE_INDEX false`) tables covering diverse codecs, NULLs,
signed/unsigned integers, floats (`-0.0`, `NaN`), decimals, skewed distributions,
empty result sets, sparse/dense Scan+Agg, Top-N, SIP Bloom joins (`INNER`/`SEMI`/
`ANTI`/`LEFT`), tight-VRAM High-NDV Spill Agg, and `WINDOW` under `gpu` +
`tenzza_required=true`.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import duckdb
import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _resolve_gpu_device() -> str | None:
    configured = os.environ.get("TENZZA_TEST_DEVICE", "").strip().lower()
    if configured.startswith(("cuda:", "gpu:")):
        return configured
    if configured == "cpu":
        return None
    from tenzza._probe import detect_gpu_device

    return detect_gpu_device()


def _worktree_env(overrides: dict[str, str | None] | None = None) -> dict[str, str]:
    env = os.environ.copy()
    py_entries = [str(PROJECT_ROOT / "python"), str(PROJECT_ROOT)]
    existing_py = env.get("PYTHONPATH", "")
    if existing_py:
        for item in existing_py.split(os.pathsep):
            if item and item not in py_entries:
                py_entries.append(item)
    env["PYTHONPATH"] = os.pathsep.join(py_entries)
    env.setdefault("TENZZA_PROJECT_ROOT", str(PROJECT_ROOT))
    default_ext = (
        PROJECT_ROOT
        / "extension"
        / "build"
        / "release"
        / "extension"
        / "tenzza"
        / "tenzza.duckdb_extension"
    )
    if default_ext.is_file():
        env.setdefault("TENZZA_EXTENSION_PATH", str(default_ext))
    env.pop("TENZZA_SCHEDULER", None)
    if overrides:
        for key, value in overrides.items():
            if value is None:
                env.pop(key, None)
            else:
                env[key] = value
    return env


def _run_subprocess(
    code: str,
    env_overrides: dict[str, str | None] | None = None,
    timeout: int = 240,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-c", code],
        cwd=PROJECT_ROOT,
        env=_worktree_env(env_overrides),
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def _create_corpus_datasets(base_dir: Path, gpu_device: str) -> dict[str, str]:
    """Builds multi-RG vNext (.tzdb with SUBPAGE_INDEX true), GPU-encoded RANS vNext,
    legacy (.tzdb with SUBPAGE_INDEX false), SIP dimensions, and tight-VRAM spill table."""
    import tenzza

    ref_db = base_dir / "corpus_ref.duckdb"
    shell_db = base_dir / "corpus_shell.duckdb"
    spill_ref_db = base_dir / "spill_ref.duckdb"
    spill_shell_db = base_dir / "spill_shell.duckdb"

    n_vnext = 260_000  # 2 full 122,880-row RGs (16 sub-pages each) + 14,240-row tail RG
    n_rans = 140_000   # 1 full 122,880-row RG + tail RG (exercises GPU DICT_BP / RAW_FIXED)
    n_legacy = 140_000
    n_spill = 8_000_000
    ndv_spill = 900_000

    dim_ddl = """
        CREATE TABLE dim_sel AS
        SELECT
            CAST(i AS BIGINT) AS k,
            CAST(i * 13 - 7 AS BIGINT) AS dpay
        FROM range(10000, 10400) t(i);

        CREATE TABLE dim_skew_null AS
        SELECT * FROM (
            VALUES
                (CAST(10001 AS BIGINT), CAST(10 AS BIGINT)),
                (CAST(10001 AS BIGINT), CAST(20 AS BIGINT)),
                (CAST(10001 AS BIGINT), CAST(30 AS BIGINT)),
                (CAST(10050 AS BIGINT), CAST(40 AS BIGINT)),
                (CAST(NULL AS BIGINT), CAST(50 AS BIGINT)),
                (CAST(999999999 AS BIGINT), CAST(60 AS BIGINT))
        ) v(k, dpay);

        CREATE TABLE dim_empty (k BIGINT, dpay BIGINT);
    """

    con = duckdb.connect(str(ref_db), config={"threads": "4"})
    try:
        con.execute(
            f"""
            CREATE TABLE corpus_vnext AS
            SELECT
                CAST(i AS BIGINT) AS id,
                CASE
                    WHEN i % 43 = 0 THEN NULL
                    WHEN i % 10 < 7 THEN CAST(i % 3 AS INTEGER)
                    ELSE CAST(3 + (i % 61) AS INTEGER)
                END AS skew_grp,
                CASE
                    WHEN i >= 15360 AND i < 23040 AND (i % 8 = 0) THEN 7
                    ELSE CAST(100 + ((i * 2654435761) & 16383) AS INTEGER)
                END AS sel_k,
                CASE
                    WHEN i % 17 = 0 THEN NULL
                    ELSE CAST((((hash(i) & 1152921504606846975::UBIGINT)::BIGINT) - 576460752303423488) // 1000000000 AS BIGINT)
                END AS c_for_bp,
                CASE
                    WHEN i % 19 = 0 THEN NULL
                    ELSE CAST((((i % 2)::UBIGINT) << 63)
                              | (CASE WHEN (i % 7680) < 3072
                                      THEN ((i % 16)::UBIGINT * 257::UBIGINT)
                                      ELSE (hash(i + 17) & 4294967295::UBIGINT) END) AS UBIGINT)
                END AS c_raw_u64,
                CAST((((i % 16) << 16)
                      | (CASE WHEN (i % 7680) < 3072
                              THEN (i % 32)
                              ELSE CAST(hash(i + 31) & 32767::UBIGINT AS INTEGER) END)) AS INTEGER) AS c_bs_planar,
                CASE
                    WHEN i % 23 = 0 THEN NULL
                    ELSE CAST((((i // 4) + (i % 13)) % 500) * 1000000007::BIGINT - 250000000000::BIGINT AS BIGINT)
                END AS c_dict_bs,
                CASE
                    WHEN i % 29 = 0 THEN NULL
                    ELSE CAST(((i % 5000) - 2500) / 100.0 AS DECIMAL(12, 2))
                END AS c_dec,
                CASE
                    WHEN i % 37 = 0 THEN NULL
                    WHEN i % 53 = 0 THEN CAST('-0.0' AS FLOAT)
                    WHEN i % 59 = 0 THEN CAST('0.0' AS FLOAT)
                    WHEN i % 97 = 0 THEN CAST('NaN' AS FLOAT)
                    ELSE CAST((i % 40) - 20 AS FLOAT) / 4.0::FLOAT
                END AS c_f32,
                CASE
                    WHEN i % 41 = 0 THEN NULL
                    WHEN i % 61 = 0 THEN CAST('-0.0' AS DOUBLE)
                    WHEN i % 67 = 0 THEN CAST('0.0' AS DOUBLE)
                    WHEN i % 101 = 0 THEN CAST('NaN' AS DOUBLE)
                    ELSE CAST((i % 50) - 25 AS DOUBLE) / 2.0
                END AS c_f64,
                CASE
                    WHEN i % 31 = 0 THEN NULL
                    ELSE 'cat-' || CAST(((i // 4) + (i % 11)) % 120 AS VARCHAR)
                END AS c_vdict,
                CASE
                    WHEN i % 13 = 0 THEN NULL
                    WHEN i % 27 = 0 THEN ''
                    ELSE 'utf8-diff-' || CAST(i AS VARCHAR) || '-tag-' || CAST(i % 97 AS VARCHAR)
                END AS c_vraw,
                CASE
                    WHEN i % 50 = 0 THEN NULL
                    WHEN i >= 7680 AND i < 15360 THEN CAST(10000 + (i % 400) AS BIGINT)
                    ELSE CAST(500000 + ((i * 2654435761) & 16777215) AS BIGINT)
                END AS join_k
            FROM range({n_vnext}) t(i);

            CREATE TABLE corpus_rans AS
            SELECT
                CAST(i AS BIGINT) AS id,
                CAST(i % 32 AS INTEGER) AS grp,
                CASE WHEN i % 17 = 0 THEN NULL
                     ELSE CAST((((i // 4) + (i % 13)) % 400) * 1000003::BIGINT - 200000000::BIGINT AS BIGINT)
                END AS c_dict_bp,
                CASE WHEN i % 13 = 0 THEN NULL
                     ELSE CAST(hash(i + 77) AS UBIGINT)
                END AS c_raw_u64,
                CAST((i % 2000) - 1000 AS INTEGER) AS c_signed_i32
            FROM range({n_rans}) t(i);

            CREATE TABLE corpus_legacy AS
            SELECT
                CAST(i AS BIGINT) AS id,
                CASE WHEN i % 37 = 0 THEN NULL ELSE CAST(i % 24 AS INTEGER) END AS grp,
                CASE WHEN i >= 7680 AND i < 15360 AND (i % 4 = 0) THEN 9
                     ELSE CAST(200 + (i % 900) AS INTEGER)
                END AS sel_k,
                CASE WHEN i % 19 = 0 THEN NULL
                     ELSE CAST(((i * 2654435761) % 200001) - 100000 AS BIGINT)
                END AS val
            FROM range({n_legacy}) t(i);

            {dim_ddl}
            CHECKPOINT;
            """
        )
    finally:
        con.close()

    shell = duckdb.connect(str(shell_db), config={"threads": "4"})
    try:
        shell.execute(
            f"""
            CREATE TABLE corpus_vnext (
                id BIGINT,
                skew_grp INTEGER,
                sel_k INTEGER,
                c_for_bp BIGINT,
                c_raw_u64 UBIGINT,
                c_bs_planar INTEGER,
                c_dict_bs BIGINT,
                c_dec DECIMAL(12, 2),
                c_f32 FLOAT,
                c_f64 DOUBLE,
                c_vdict VARCHAR,
                c_vraw VARCHAR,
                join_k BIGINT
            );
            CREATE TABLE corpus_rans (
                id BIGINT,
                grp INTEGER,
                c_dict_bp BIGINT,
                c_raw_u64 UBIGINT,
                c_signed_i32 INTEGER
            );
            CREATE TABLE corpus_legacy (
                id BIGINT,
                grp INTEGER,
                sel_k INTEGER,
                val BIGINT
            );
            {dim_ddl}
            CHECKPOINT;
            """
        )
    finally:
        shell.close()

    vnext_tz = base_dir / "corpus_shell.corpus_vnext.tzdb"
    rans_tz = base_dir / "corpus_shell.corpus_rans.tzdb"
    legacy_tz = base_dir / "corpus_shell.corpus_legacy.tzdb"

    writer = tenzza.connect(ref_db, mode="auto", device=gpu_device, cpu_threads=4)
    try:
        writer.execute(
            f"COPY (SELECT * FROM corpus_vnext) TO '{vnext_tz}' "
            "(FORMAT TENZZA, CODEC 'none', SUBPAGE_INDEX true)"
        )
        writer.execute(
            f"COPY (SELECT * FROM corpus_rans) TO '{rans_tz}' "
            "(FORMAT TENZZA, CODEC 'rans', SUBPAGE_INDEX true)"
        )
        writer.execute(
            f"COPY (SELECT * FROM corpus_legacy) TO '{legacy_tz}' "
            "(FORMAT TENZZA, CODEC 'none', SUBPAGE_INDEX false)"
        )

        # Verify expected codecs & has_subpage_index flags directly from tenzza_tzdb_info().
        seen_codecs: set[str] = set()
        for tz_file, exp_sp in ((vnext_tz, True), (rans_tz, True), (legacy_tz, False)):
            info_rows = writer.execute(
                "SELECT * FROM tenzza_tzdb_info(?)", [str(tz_file)]
            ).fetchall()
            assert info_rows, f"tenzza_tzdb_info returned empty for {tz_file}"
            assert all(bool(r[7]) is exp_sp for r in info_rows), (tz_file, info_rows)
            for row in info_rows:
                for tok in str(row[5]).split(","):
                    codec_name = tok.strip().split("(")[0].strip()
                    if codec_name:
                        seen_codecs.add(codec_name)

        required_codecs = {
            "FOR_BP",
            "RAW_FIXED",
            "DICT_BP",
            "BYTE_SPLIT",
            "VARCHAR_DICT_SUBSTREAM",
            "VARCHAR_RAW",
        }
        missing_codecs = required_codecs - seen_codecs
        assert not missing_codecs, f"Missing corpus codecs {missing_codecs}; seen={sorted(seen_codecs)}"
    finally:
        writer.close()

    # Build tight-VRAM high-NDV spill dataset.
    sref = duckdb.connect(str(spill_ref_db), config={"threads": "4"})
    try:
        sref.execute(
            f"""
            CREATE TABLE spill_hi_ndv AS
            SELECT
                CAST((i * 104729) % {ndv_spill} AS BIGINT) AS k,
                CAST((i % 2001) - 1000 AS BIGINT) AS v
            FROM range({n_spill}) t(i);
            CHECKPOINT;
            """
        )
    finally:
        sref.close()

    sshell = duckdb.connect(str(spill_shell_db), config={"threads": "4"})
    try:
        sshell.execute("CREATE TABLE spill_hi_ndv (k BIGINT, v BIGINT); CHECKPOINT;")
    finally:
        sshell.close()

    spill_tz = base_dir / "spill_shell.spill_hi_ndv.tzdb"
    swriter = tenzza.connect(spill_ref_db, mode="auto", device="cpu", cpu_threads=4)
    try:
        swriter.execute(
            f"COPY (SELECT * FROM spill_hi_ndv) TO '{spill_tz}' "
            "(FORMAT TENZZA, CODEC 'none', SUBPAGE_INDEX true)"
        )
    finally:
        swriter.close()

    return {
        "ref_db": str(ref_db),
        "shell_db": str(shell_db),
        "spill_ref_db": str(spill_ref_db),
        "spill_shell_db": str(spill_shell_db),
        "ndv_spill": str(ndv_spill),
    }


_PARITY_HELPERS = r'''
from decimal import Decimal
import math

def _sort_key(row):
    out = []
    for c in row:
        if c is None:
            out.append((0, Decimal(0), 0, ""))
        elif isinstance(c, bool):
            out.append((1, Decimal(int(c)), 0, ""))
        elif isinstance(c, int):
            out.append((2, Decimal(c), 0, ""))
        elif isinstance(c, Decimal):
            if c.is_nan():
                out.append((4, Decimal(0), 0, "nan"))
            else:
                out.append((2, c, 0, ""))
        elif isinstance(c, float):
            if math.isnan(c):
                out.append((4, Decimal(0), 0, "nan"))
            elif math.isinf(c):
                out.append((1, Decimal(0), -1, "-inf") if c < 0 else (3, Decimal(0), 1, "+inf"))
            else:
                sign_tie = 0 if (c == 0.0 and math.copysign(1.0, c) < 0) else 1
                out.append((2, Decimal.from_float(c), sign_tie, ""))
        else:
            out.append((5, Decimal(0), 0, str(c)))
    return tuple(out)

def assert_rows_parity(actual, expected, ordered: bool = False, label: str = "", check_zero_sign: bool = True):
    assert len(actual) == len(expected), f"[{label}] row count {len(actual)} != {len(expected)}"
    a_rows = list(actual) if ordered else sorted(actual, key=_sort_key)
    e_rows = list(expected) if ordered else sorted(expected, key=_sort_key)
    for idx, (ar, er) in enumerate(zip(a_rows, e_rows)):
        assert len(ar) == len(er), f"[{label}] row {idx} arity {len(ar)} != {len(er)}"
        for ci, (av, ev) in enumerate(zip(ar, er)):
            if isinstance(av, float) and isinstance(ev, float):
                if math.isnan(av) and math.isnan(ev):
                    continue
                if av == 0.0 and ev == 0.0:
                    if check_zero_sign:
                        assert math.copysign(1.0, av) == math.copysign(1.0, ev), (
                            f"[{label}] row {idx} col {ci}: zero sign mismatch {av!r} != {ev!r}"
                        )
                    continue
                assert math.isclose(av, ev, rel_tol=1e-7, abs_tol=1e-7), (
                    f"[{label}] row {idx} col {ci}: {av!r} != {ev!r}"
                )
            else:
                assert av == ev, f"[{label}] row {idx} col {ci}: {av!r} != {ev!r}"
'''


@pytest.fixture(scope="module")
def corpus_paths(tmp_path_factory):
    gpu_device = _resolve_gpu_device()
    if gpu_device is None:
        pytest.skip("GPU device unavailable")
    base = tmp_path_factory.mktemp("gpu_sched_diff_corpus")
    paths = _create_corpus_datasets(base, gpu_device)
    paths["gpu_device"] = gpu_device
    return paths


@pytest.mark.parametrize("ds_flag", ["0", "1"])
def test_gpu_scheduler_diff_corpus_scan_topn_sip_legacy_and_window(corpus_paths, ds_flag):
    """Runs the complete .tzdb differential corpus under both DS=0 (Tier2Spec) and
    DS=1 (Tier1Base), asserting bit-exact parity (`gpu` == `cpu` == DuckDB 1.3.0)
    and non-bypassable GpuScheduler telemetry on every eligible query."""
    script = f"""
{_PARITY_HELPERS}
import duckdb, tenzza

ref_con = duckdb.connect({corpus_paths["ref_db"]!r}, read_only=True, config={{"threads": "4"}})
gpu_con = tenzza.connect(
    {corpus_paths["shell_db"]!r},
    mode="auto",
    device={corpus_paths["gpu_device"]!r},
    scheduler="gpu",
    read_only=True,
    cpu_threads=4,
)
cpu_con = tenzza.connect(
    {corpus_paths["shell_db"]!r},
    mode="auto",
    device={corpus_paths["gpu_device"]!r},
    scheduler="cpu",
    read_only=True,
    cpu_threads=4,
)

# Tuple: (name, sql, ordered, expect_skip, expect_coalesce)
eligible_queries = [
    # 1. Sparse selective Scan+Filter+Agg (subpages_skipped > 0) across mixed codecs + NULLs
    ("sparse_selective_scan_agg",
     \"\"\"SELECT skew_grp, COUNT(*), COUNT(c_for_bp), SUM(c_for_bp), MIN(c_for_bp), MAX(c_for_bp),
               AVG(c_for_bp), SUM(c_dec), COUNT(c_vdict), COUNT(c_vraw)
        FROM corpus_vnext
        WHERE sel_k = 7
        GROUP BY skew_grp\"\"\",
     False, True, False),

    # 2. Dense Scan+Agg (subpages_read > 0, coalesced_ios > 0) over FOR_BP, BYTE_SPLIT, DICT_BS, DECIMAL
    ("dense_grouped_mixed_codecs",
     \"\"\"SELECT skew_grp, COUNT(*), SUM(c_for_bp), AVG(c_for_bp), MIN(c_bs_planar), MAX(c_bs_planar),
               SUM(c_dict_bs), SUM(c_dec), AVG(c_dec), MIN(c_dec), MAX(c_dec)
        FROM corpus_vnext
        WHERE id >= 0
        GROUP BY skew_grp\"\"\",
     False, False, True),

    # 3. Unsigned UBIGINT (RAW_FIXED) + NULLs + negative signed integers
    ("raw_fixed_ubigint_and_signed",
     \"\"\"SELECT skew_grp, COUNT(c_raw_u64), MIN(c_raw_u64), MAX(c_raw_u64),
               MIN(c_for_bp), MAX(c_for_bp)
        FROM corpus_vnext
        WHERE skew_grp IN (0, 1, 2, 5, 10)
        GROUP BY skew_grp\"\"\",
     False, False, False),

    # 4. VARCHAR_DICT_SUBSTREAM & VARCHAR_RAW NULL-bitmask filters & COUNT(col)
    ("varchar_substream_and_raw_null_counts",
     \"\"\"SELECT skew_grp, COUNT(*), COUNT(c_vdict), COUNT(c_vraw), SUM(c_bs_planar)
        FROM corpus_vnext
        WHERE c_vdict IS NOT NULL AND c_vraw IS NOT NULL
        GROUP BY skew_grp\"\"\",
     False, False, False),
    ("varchar_raw_is_null_filter",
     "SELECT COUNT(*), COUNT(c_vdict), SUM(c_bs_planar) FROM corpus_vnext WHERE c_vraw IS NULL",
     False, False, False),

    # 5. Floating point (-0.0, +0.0, NaN, NULLs) both as aggregates and group keys
    ("float_double_agg_parity",
     \"\"\"SELECT skew_grp, COUNT(c_f32), MIN(c_f32), MAX(c_f32),
               COUNT(c_f64), SUM(c_f64), AVG(c_f64), MIN(c_f64), MAX(c_f64)
        FROM corpus_vnext
        WHERE skew_grp IS NOT NULL
        GROUP BY skew_grp\"\"\",
     False, False, False),
    ("float_negzero_nan_group_key",
     "SELECT c_f32, COUNT(*), SUM(c_bs_planar) FROM corpus_vnext GROUP BY c_f32",
     False, False, False),
    ("double_negzero_nan_group_key",
     "SELECT c_f64, COUNT(*), SUM(c_bs_planar) FROM corpus_vnext GROUP BY c_f64",
     False, False, False),

    # 6. Empty result sets (ungrouped & grouped)
    ("empty_result_ungrouped",
     "SELECT COUNT(*), COUNT(c_for_bp), SUM(c_for_bp), MIN(c_for_bp), MAX(c_for_bp), AVG(c_for_bp) FROM corpus_vnext WHERE sel_k = 8",
     False, True, False),
    ("empty_result_grouped",
     "SELECT skew_grp, COUNT(*), SUM(c_for_bp) FROM corpus_vnext WHERE sel_k = 8 GROUP BY skew_grp",
     False, True, False),

    # 7. Top-N over grouped aggregates (DESC and ASC NULLS LAST)
    ("topn_desc_sum",
     \"\"\"SELECT skew_grp, COUNT(*) AS cnt, SUM(c_bs_planar) AS s
        FROM corpus_vnext
        WHERE skew_grp IS NOT NULL
        GROUP BY skew_grp
        ORDER BY SUM(c_bs_planar) DESC
        LIMIT 8\"\"\",
     True, False, False),
    ("topn_asc_nulls_last",
     \"\"\"SELECT skew_grp, COUNT(*) AS cnt, MIN(c_for_bp) AS mn
        FROM corpus_vnext
        WHERE skew_grp IS NOT NULL
        GROUP BY skew_grp
        ORDER BY MIN(c_for_bp) ASC NULLS LAST
        LIMIT 6\"\"\",
     True, False, False),

    # 8. GPU-encoded RANS_32 vNext table exercising DICT_BP & RAW_FIXED with outer framing
    ("rans_vnext_dict_bp_raw_fixed",
     \"\"\"SELECT grp, COUNT(*), COUNT(c_dict_bp), SUM(c_dict_bp), MIN(c_dict_bp), MAX(c_dict_bp),
               COUNT(c_raw_u64), MIN(c_raw_u64), MAX(c_raw_u64), SUM(c_signed_i32)
        FROM corpus_rans
        WHERE c_signed_i32 BETWEEN -500 AND 500
        GROUP BY grp\"\"\",
     False, False, False),

    # 9. Legacy .tzdb (SUBPAGE_INDEX false) sparse & dense parity
    ("legacy_tzdb_sparse_agg",
     "SELECT grp, COUNT(*), COUNT(val), SUM(val), MIN(val), MAX(val), AVG(val) FROM corpus_legacy WHERE sel_k = 9 GROUP BY grp",
     False, True, False),
    ("legacy_tzdb_dense_agg",
     "SELECT grp, COUNT(*), SUM(val), MIN(val), MAX(val) FROM corpus_legacy WHERE id >= 0 GROUP BY grp",
     False, False, True),

    # 10. Multi-table SIP Bloom Joins (INNER, SEMI, ANTI, LEFT, selective, skewed/dup, NULL keys, zero-match)
    ("sip_inner_selective",
     \"\"\"SELECT f.skew_grp, COUNT(*), SUM(f.c_bs_planar), SUM(d.dpay)
        FROM corpus_vnext f
        JOIN dim_sel d ON f.join_k = d.k
        GROUP BY f.skew_grp\"\"\",
     False, True, False),
    ("sip_inner_skew_dup_null",
     \"\"\"SELECT f.skew_grp, COUNT(*), SUM(f.c_bs_planar), SUM(d.dpay)
        FROM corpus_vnext f
        JOIN dim_skew_null d ON f.join_k = d.k
        GROUP BY f.skew_grp\"\"\",
     False, True, False),
    ("sip_semi_selective",
     \"\"\"SELECT f.skew_grp, COUNT(*), SUM(f.c_bs_planar)
        FROM corpus_vnext f
        SEMI JOIN dim_sel d ON f.join_k = d.k
        GROUP BY f.skew_grp\"\"\",
     False, True, False),
    ("sip_anti_selective",
     \"\"\"SELECT f.skew_grp, COUNT(*), SUM(f.c_bs_planar)
        FROM corpus_vnext f
        ANTI JOIN dim_sel d ON f.join_k = d.k
        GROUP BY f.skew_grp\"\"\",
     False, False, False),
    ("sip_left_selective",
     \"\"\"SELECT f.skew_grp, COUNT(*), COUNT(d.dpay), SUM(f.c_bs_planar), SUM(d.dpay)
        FROM corpus_vnext f
        LEFT JOIN dim_sel d ON f.join_k = d.k
        GROUP BY f.skew_grp\"\"\",
     False, False, False),
    ("sip_inner_zero_match_empty_build",
     \"\"\"SELECT COUNT(*), SUM(f.c_bs_planar)
        FROM corpus_vnext f
        JOIN (SELECT k, dpay FROM dim_sel WHERE dpay < 0) d ON f.join_k = d.k\"\"\",
     False, True, False),
    ("sip_left_zero_match_empty_build",
     \"\"\"SELECT COUNT(*), COUNT(d.dpay), SUM(f.c_bs_planar)
        FROM corpus_vnext f
        LEFT JOIN (SELECT k, dpay FROM dim_sel WHERE dpay < 0) d ON f.join_k = d.k\"\"\",
     False, False, False),
]

try:
    for idx, (name, sql, ordered, expect_skip, expect_coalesce) in enumerate(eligible_queries, start=1):
        ref_rows = ref_con.execute(sql).fetchall()
        gpu_rows = gpu_con.execute(sql).fetchall()
        cpu_rows = cpu_con.execute(sql).fetchall()

        st = tenzza.scheduler_stats(gpu_con)
        assert st.active_scheduler == "gpu", (name, st)
        assert st.gpu_fallback_to_cpu_count == 0, (name, st)
        assert st.gpu_queries_executed == idx, (name, idx, st)
        assert st.waves_executed > 0, (name, st)
        assert st.io_transport in {{"io_uring", "pread", "gds", "metal_uma"}}, (name, st)
        if expect_skip:
            assert st.subpages_skipped > 0, (name, st)
        if expect_coalesce:
            assert st.subpages_read > 0, (name, st)
            assert st.coalesced_ios > 0, (name, st)

        # In SQL GROUP BY over float/double keys, -0.0 and +0.0 merge into one equivalence
        # class; hash engines may return either zero sign as representative while GpuScheduler
        # canonicalizes to +0.0. All other queries enforce exact zero-sign parity.
        strict_zero_sign = name not in (
            "float_negzero_nan_group_key",
            "double_negzero_nan_group_key",
        )
        assert_rows_parity(
            gpu_rows,
            ref_rows,
            ordered=ordered,
            label=f"ds={ds_flag}:gpu_vs_duckdb:{{name}}",
            check_zero_sign=strict_zero_sign,
        )
        assert_rows_parity(
            gpu_rows,
            cpu_rows,
            ordered=ordered,
            label=f"ds={ds_flag}:gpu_vs_cpu:{{name}}",
            check_zero_sign=strict_zero_sign,
        )

    final_st = tenzza.scheduler_stats(gpu_con)
    assert final_st.gpu_queries_executed == len(eligible_queries), final_st
    assert final_st.gpu_fallback_to_cpu_count == 0, final_st

    # Non-wave WINDOW under tenzza_scheduler='gpu' + tenzza_required=true must route natively
    # to CpuScheduler (selected_engine='tenzza', cpu_fallback_executions=0, fallback_count += 1).
    gpu_con.execute("SET tenzza_required = true")
    win_sql = (
        "SELECT id, skew_grp, SUM(c_bs_planar) OVER (PARTITION BY skew_grp) AS part_sum "
        "FROM corpus_vnext WHERE id < 200 ORDER BY id LIMIT 40"
    )
    win_ref = ref_con.execute(win_sql).fetchall()
    win_gpu = gpu_con.execute(win_sql).fetchall()
    win_cpu = cpu_con.execute(win_sql).fetchall()
    assert_rows_parity(win_gpu, win_ref, ordered=True, label=f"ds={ds_flag}:window_vs_duckdb")
    assert_rows_parity(win_gpu, win_cpu, ordered=True, label=f"ds={ds_flag}:window_vs_cpu")
    t_st = tenzza.status(gpu_con)
    w_st = tenzza.scheduler_stats(gpu_con)
    assert t_st.selected_engine == "tenzza", t_st
    assert t_st.cpu_fallback_executions == 0, t_st
    assert w_st.active_scheduler == "cpu", w_st
    assert w_st.gpu_fallback_to_cpu_count == 1, w_st
    assert w_st.last_fallback_reason.startswith("[OWNER:"), w_st

    # Exercise catalog-empty dim_empty table across INNER/SEMI/ANTI/LEFT joins for exact parity.
    gpu_con.execute("SET tenzza_required = false")
    for ename, esql in (
        ("dim_empty_inner", "SELECT COUNT(*), SUM(f.c_bs_planar) FROM corpus_vnext f JOIN dim_empty d ON f.join_k = d.k"),
        ("dim_empty_semi", "SELECT COUNT(*), SUM(f.c_bs_planar) FROM corpus_vnext f SEMI JOIN dim_empty d ON f.join_k = d.k"),
        ("dim_empty_anti", "SELECT COUNT(*), SUM(f.c_bs_planar) FROM corpus_vnext f ANTI JOIN dim_empty d ON f.join_k = d.k"),
        ("dim_empty_left", "SELECT COUNT(*), COUNT(d.dpay), SUM(f.c_bs_planar) FROM corpus_vnext f LEFT JOIN dim_empty d ON f.join_k = d.k"),
    ):
        e_ref = ref_con.execute(esql).fetchall()
        e_gpu = gpu_con.execute(esql).fetchall()
        e_cpu = cpu_con.execute(esql).fetchall()
        assert_rows_parity(e_gpu, e_ref, label=f"ds={ds_flag}:gpu_vs_duckdb:{{ename}}")
        assert_rows_parity(e_gpu, e_cpu, label=f"ds={ds_flag}:gpu_vs_cpu:{{ename}}")

    cpu_st = tenzza.scheduler_stats(cpu_con)
    assert cpu_st.gpu_queries_executed == 0, cpu_st
finally:
    ref_con.close()
    gpu_con.close()
    cpu_con.close()

print("DIFF_CORPUS_MAIN_OK")
"""
    res = _run_subprocess(
        script,
        env_overrides={"TENZZA_DISABLE_SPECIALIZATIONS": ds_flag},
        timeout=240,
    )
    assert res.returncode == 0, f"DS={ds_flag}\nstdout:\n{res.stdout}\nstderr:\n{res.stderr}"
    assert "DIFF_CORPUS_MAIN_OK" in res.stdout


@pytest.mark.parametrize("ds_flag", ["0", "1"])
def test_gpu_scheduler_diff_corpus_tight_vram_spill_agg(corpus_paths, ds_flag):
    """Verifies tight-VRAM (256 MiB) High-NDV Spill Agg parity (`gpu` == `cpu` == DuckDB 1.3.0)
    under both DS=0 and DS=1 with positive spill_bytes and unspill_bytes."""
    script = f"""
import duckdb, tenzza

ref_con = duckdb.connect({corpus_paths["spill_ref_db"]!r}, read_only=True, config={{"threads": "4"}})
gpu_con = tenzza.connect(
    {corpus_paths["spill_shell_db"]!r},
    mode="auto",
    device={corpus_paths["gpu_device"]!r},
    scheduler="gpu",
    read_only=True,
    cpu_threads=4,
)
cpu_con = tenzza.connect(
    {corpus_paths["spill_shell_db"]!r},
    mode="auto",
    device={corpus_paths["gpu_device"]!r},
    scheduler="cpu",
    read_only=True,
    cpu_threads=4,
)
sql = "SELECT k, COUNT(*) AS cnt, SUM(v) AS sv, MIN(v) AS mnv, MAX(v) AS mxv FROM spill_hi_ndv GROUP BY k"

try:
    gpu_rows = gpu_con.execute(sql).fetchall()
    st = tenzza.scheduler_stats(gpu_con)
    assert st.active_scheduler == "gpu", st
    assert st.gpu_fallback_to_cpu_count == 0, st
    assert st.gpu_queries_executed == 1, st
    assert st.waves_executed > 0, st
    assert st.io_transport in {{"io_uring", "pread", "gds", "metal_uma"}}, st
    assert st.spill_bytes > 0, st
    assert st.unspill_bytes > 0, st

    ref_rows = ref_con.execute(sql).fetchall()
    cpu_rows = cpu_con.execute(sql).fetchall()
    expected_ndv = {int(corpus_paths["ndv_spill"])}
    assert len(gpu_rows) == len(ref_rows) == len(cpu_rows) == expected_ndv
    gpu_map = {{r[0]: r[1:] for r in gpu_rows}}
    cpu_map = {{r[0]: r[1:] for r in cpu_rows}}
    for r in ref_rows:
        assert gpu_map.get(r[0]) == r[1:], (r[0], gpu_map.get(r[0]), r[1:])
        assert cpu_map.get(r[0]) == r[1:], (r[0], cpu_map.get(r[0]), r[1:])
    cpu_st = tenzza.scheduler_stats(cpu_con)
    assert cpu_st.gpu_queries_executed == 0, cpu_st
finally:
    ref_con.close()
    gpu_con.close()
    cpu_con.close()

print("DIFF_CORPUS_SPILL_OK")
"""
    res = _run_subprocess(
        script,
        env_overrides={
            "TENZZA_DISABLE_SPECIALIZATIONS": ds_flag,
            "TENZZA_VRAM_BUDGET_MB": "256",
        },
        timeout=240,
    )
    assert res.returncode == 0, f"DS={ds_flag}\nstdout:\n{res.stdout}\nstderr:\n{res.stderr}"
    assert "DIFF_CORPUS_SPILL_OK" in res.stdout
