# SPDX-License-Identifier: Apache-2.0
"""GPU parity and stress tests for Layer 1B compressed-domain weighted pre-reduction."""

from __future__ import annotations

import math
import os
from pathlib import Path
import subprocess
import sys

import duckdb
import pytest
import tenzza
from tenzza._probe import detect_gpu_device


def _require_gpu() -> str:
    device = os.getenv("TENZZA_TEST_DEVICE") or detect_gpu_device()
    if not device or device == "cpu":
        pytest.skip("GPU required")
    return device


def _read_mem_stats(con: duckdb.DuckDBPyConnection) -> dict[str, int]:
    cur = con.execute("SELECT * FROM tenzza_memory_stats()")
    cols = [d[0] for d in cur.description]
    rows = cur.fetchall()
    assert len(rows) == 1
    return {k: int(v) for k, v in zip(cols, rows[0]) if isinstance(v, (int, float))}


def _assert_bit_exact_cell(actual, expected, ctx: str) -> None:
    if expected is None:
        assert actual is None, f"{ctx}: expected None, got {actual!r}"
        return
    if isinstance(expected, float):
        assert isinstance(actual, float), f"{ctx}: expected float, got {actual!r}"
        if math.isnan(expected):
            assert math.isnan(actual), f"{ctx}: expected NaN, got {actual!r}"
            return
        assert actual == expected and actual.hex() == expected.hex(), (
            f"{ctx}: {actual!r} ({actual.hex()}) != {expected!r} ({expected.hex()})"
        )
        return
    assert actual == expected, f"{ctx}: {actual!r} != {expected!r}"


def _assert_rows_bit_exact(actual, expected, ctx: str) -> None:
    assert len(actual) == len(expected), f"{ctx}: len {len(actual)} != {len(expected)}"
    for ri, (ar, er) in enumerate(zip(actual, expected)):
        assert len(ar) == len(er), f"{ctx}[row {ri}]: col count mismatch"
        for ci, (a, e) in enumerate(zip(ar, er)):
            _assert_bit_exact_cell(a, e, f"{ctx}[row {ri}, col {ci}]")


def _assert_gpu_clean(con: duckdb.DuckDBPyConnection, ev_before: int, ctx: str) -> None:
    st = tenzza.status(con)
    assert st["selected_engine"] == "tenzza", (ctx, st)
    assert int(st["cpu_fallback_executions"]) == 0, (ctx, st)
    assert st["physical_variant"] != "agg.a3_compressed_preagg", (ctx, st)
    sstats = tenzza.storage_stats(con)
    assert int(sstats.get("eviction_count", 0)) == ev_before, (ctx, sstats)
    mstats = _read_mem_stats(con)
    assert int(mstats["query_live_bytes"]) == 0, (ctx, mstats)


def _build_tzdb(tmp_path: Path, device: str, name: str, select_sql: str, rg_size: int = 16384):
    src = tmp_path / f"{name}_src.db"
    shell = tmp_path / f"{name}.db"
    with duckdb.connect(str(src), config={"threads": 2}) as cpu:
        cpu.execute(f"CREATE TABLE {name} AS {select_sql}")
        cpu.execute("CHECKPOINT")
    with duckdb.connect(str(shell), config={"threads": 2}) as db:
        db.execute(f"CREATE TABLE {name}(s VARCHAR)")
        db.execute("CHECKPOINT")
    with tenzza.connect(str(src), mode="auto", device=device, cpu_threads=2) as writer:
        writer.execute(
            f"COPY {name} TO '{shell.with_suffix('.tzdb')}' (FORMAT tenzza, RG_SIZE {rg_size})"
        )
    return src, shell


@pytest.mark.parametrize("disabled", [0, 1])
def test_q28_shape_single_dict_having_count_gt_100k(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, disabled: int
) -> None:
    """1 local-dict value repeated 500,000 times must survive HAVING COUNT(*) > 100000."""
    device = _require_gpu()
    src, shell = _build_tzdb(
        tmp_path,
        device,
        "one_heavy",
        "SELECT 'https://www.example.org/path/page.html' AS s FROM range(500000) t(i)",
    )
    sql = (
        "SELECT REGEXP_REPLACE(s, '^https?://(?:www\\.)?([^/]+)/.*$', '\\1') AS k, "
        "AVG(STRLEN(s)) AS avg_l, COUNT(*) AS c, MIN(s) AS mn "
        "FROM one_heavy WHERE s <> '' "
        "GROUP BY k HAVING COUNT(*) > 100000 ORDER BY avg_l DESC LIMIT 10"
    )
    with duckdb.connect(str(src), config={"threads": 2}) as cpu:
        expected = cpu.execute(sql).fetchall()
    assert len(expected) == 1 and expected[0][2] == 500000

    monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", str(disabled))
    with tenzza.connect(
        str(shell), device=device, mode="gpu", require_native=True, read_only=True, cpu_threads=2
    ) as gpu:
        gpu.execute(f"SET tenzza_disable_specializations={disabled}")
        ev0 = int(tenzza.storage_stats(gpu).get("eviction_count", 0))
        actual = gpu.execute(sql).fetchall()
        _assert_rows_bit_exact(actual, expected, f"q28_shape_ds={disabled}")
        _assert_gpu_clean(gpu, ev0, f"q28_shape_ds={disabled}")


@pytest.mark.parametrize("disabled", [0, 1])
def test_weighted_agg_core_parity_filters_decimals_intervals_and_declines(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, disabled: int
) -> None:
    """Comprehensive Layer 1B parity across VARCHAR_NATIVE_REF, VARCHAR_DICT_REF, and TRANSIENT."""
    device = _require_gpu()
    # 196,608 rows (12 RGs of 16,384): exercises double-rounding 196608*(2^53+1),
    # all-false grouped FILTER, NULLs, DECIMAL(4,2)/(18,4)/(28,6), INTERVAL, extended ops, declines.
    src, shell = _build_tzdb(
        tmp_path,
        device,
        "wdom",
        """
        SELECT CASE
            WHEN i % 32 = 0 THEN NULL
            WHEN i % 32 = 1 THEN ''
            WHEN i % 32 < 10 THEN 'A:9007199254740992'
            WHEN i % 32 < 18 THEN 'A:9007199254740994'
            WHEN i % 32 < 24 THEN 'B:12.34'
            WHEN i % 32 < 28 THEN 'B:56.78'
            ELSE 'C:' || CAST((i % 13) + 1 AS VARCHAR)
        END AS s
        FROM range(196608) t(i)
        """,
    )
    queries = [
        # Grouped FILTER where entire group 'A' and NULL have p = FALSE -> COUNT* / COUNT(e) = 0 (BIGINT), SUM = NULL.
        (
            "grouped_all_false_filter",
            "SELECT SUBSTRING(s, 1, 1) AS k, "
            "COUNT(*) FILTER (WHERE STARTS_WITH(s, 'B:')) AS cf_star, "
            "COUNT(s) FILTER (WHERE STARTS_WITH(s, 'B:')) AS cf_expr, "
            "SUM(STRLEN(s)) FILTER (WHERE STARTS_WITH(s, 'B:')) AS sf_len, "
            "AVG(STRLEN(s)) FILTER (WHERE STARTS_WITH(s, 'B:')) AS af_len, "
            "MIN(s) FILTER (WHERE STARTS_WITH(s, 'B:')) AS mn_f, "
            "MAX(s) FILTER (WHERE STARTS_WITH(s, 'B:')) AS mx_f "
            "FROM wdom GROUP BY 1 ORDER BY 1 NULLS FIRST",
        ),
        # Bit-exact FinalizeMorselAvg across SMALLINT, INTEGER, BIGINT, UBIGINT, DECIMAL(4,2)/(18,4)/(28,6)
        # + double-rounding witness (2^53 + 1).
        (
            "exact_avg_types_and_double_rounding",
            "SELECT SUBSTRING(s, 1, 1) AS k, "
            "AVG(TRY_CAST(SUBSTRING(s, 3) AS BIGINT)) AS a_i64, "
            "AVG(TRY_CAST(SUBSTRING(s, 3) AS SMALLINT)) AS a_i16, "
            "AVG(TRY_CAST(SUBSTRING(s, 3) AS INTEGER)) AS a_i32, "
            "AVG(TRY_CAST(SUBSTRING(s, 3) AS UBIGINT)) AS a_u64, "
            "AVG(TRY_CAST(SUBSTRING(s, 3) AS DECIMAL(4, 2))) AS a_d4, "
            "AVG(TRY_CAST(SUBSTRING(s, 3) AS DECIMAL(18, 4))) AS a_d18, "
            "AVG(TRY_CAST(SUBSTRING(s, 3) AS DECIMAL(28, 6))) AS a_d28, "
            "SUM(TRY_CAST(SUBSTRING(s, 3) AS DECIMAL(28, 6))) AS s_d28 "
            "FROM wdom GROUP BY 1 ORDER BY 1 NULLS FIRST",
        ),
        # Extended ops + COUNT(DISTINCT) + MIN/MAX(INTERVAL) + FILTER.
        (
            "extended_and_distinct_and_interval",
            "SELECT SUBSTRING(s, 1, 1) AS k, "
            "COUNT(DISTINCT s) AS cd_s, "
            "COUNT(DISTINCT LOWER(s)) FILTER (WHERE s <> '') AS cd_flt, "
            "BIT_AND(STRLEN(s)) AS ba_len, "
            "BIT_OR(STRLEN(s)) AS bo_len, "
            "BIT_AND(STRLEN(s)) FILTER (WHERE STARTS_WITH(s, 'C:')) AS ba_flt, "
            "MIN(CASE WHEN s = '' THEN INTERVAL '1 month' ELSE INTERVAL '30 days' END) AS mn_iv, "
            "MAX(CASE WHEN s = '' THEN INTERVAL '2 days' ELSE INTERVAL '1 day' END) AS mx_iv "
            "FROM wdom GROUP BY 1 ORDER BY 1 NULLS FIRST",
        ),
        # ANY_VALUE deterministic group witness (1 unique non-null value in filtered subset).
        (
            "any_value_with_filter",
            "SELECT SUBSTRING(s, 1, 1) AS k, "
            "ANY_VALUE(s) FILTER (WHERE s = 'B:12.34') AS av_exact, "
            "ANY_VALUE(UPPER(s)) FILTER (WHERE s = 'A:9007199254740992') AS av_a "
            "FROM wdom GROUP BY 1 ORDER BY 1 NULLS FIRST",
        ),
        # Ungrouped empty-after-filter -> exact 1-row (0, 0, 0, NULL, NULL, NULL, NULL, NULL, NULL, NULL).
        (
            "ungrouped_empty_after_filter",
            "SELECT COUNT(*), COUNT(s), COUNT(DISTINCT s), SUM(STRLEN(s)), AVG(STRLEN(s)), "
            "MIN(s), MAX(s), ANY_VALUE(s), BIT_AND(STRLEN(s)), BIT_OR(STRLEN(s)) "
            "FROM wdom WHERE s = 'does_not_exist'",
        ),
        # VARCHAR_DICT_TRANSIENT input (CTE / subquery producing transient dict before agg).
        (
            "transient_dict_input",
            "WITH d AS (SELECT LOWER(s) AS ls FROM wdom WHERE s IS NOT NULL) "
            "SELECT SUBSTRING(ls, 1, 1) AS k, COUNT(*) AS c, SUM(STRLEN(ls)) AS sl, "
            "AVG(STRLEN(ls)) AS al, BIT_OR(STRLEN(ls)) AS bo "
            "FROM d GROUP BY 1 ORDER BY 1",
        ),
        # Clean declines: FLOAT, DOUBLE, HUGEINT, DECIMAL(30,2), GROUPING SETS, ORDER BY aggs.
        (
            "decline_float_double_hugeint_dec30",
            "SELECT SUBSTRING(s, 1, 1) AS k, "
            "SUM(CAST(STRLEN(s) AS FLOAT)) AS sf32, "
            "AVG(CAST(STRLEN(s) AS DOUBLE)) AS af64, "
            "SUM(CAST(STRLEN(s) AS HUGEINT)) AS sh128, "
            "SUM(CAST(STRLEN(s) AS DECIMAL(30, 2))) AS sd30 "
            "FROM wdom GROUP BY 1 ORDER BY 1 NULLS FIRST",
        ),
        (
            "decline_grouping_sets",
            "SELECT SUBSTRING(s, 1, 1) AS k, COUNT(*) AS c, SUM(STRLEN(s)) AS sl "
            "FROM wdom GROUP BY GROUPING SETS ((1), ()) ORDER BY 1 NULLS FIRST, 2",
        ),
        (
            "decline_ordered_agg",
            "SELECT SUBSTRING(s, 1, 1) AS k, STRING_AGG(s, ',' ORDER BY s) FILTER (WHERE s = 'B:12.34') "
            "FROM wdom WHERE s = 'B:12.34' GROUP BY 1",
        ),
    ]

    with duckdb.connect(str(src), config={"threads": 2}) as cpu:
        expected = [(name, cpu.execute(sql).fetchall()) for name, sql in queries]

    # Verify grouped all-false FILTER returns exact 0 (not None) for COUNT*/COUNT(e), None for SUM/AVG.
    flt_rows = dict((r[0], r[1:]) for r in expected[0][1])
    assert flt_rows["A"] == (0, 0, None, None, None, None)
    assert flt_rows[None] == (0, 0, None, None, None, None)
    assert expected[4][1] == [(0, 0, 0, None, None, None, None, None, None, None)]

    monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", str(disabled))
    # Run over both TZDB (VARCHAR_NATIVE_REF) and resident DuckDB table (VARCHAR_DICT_REF).
    for backend, db_path in (("tzdb", shell), ("resident", src)):
        with tenzza.connect(
            str(db_path), device=device, mode="gpu", require_native=True, read_only=True, cpu_threads=2
        ) as gpu:
            gpu.execute(f"SET tenzza_disable_specializations={disabled}")
            ev0 = int(tenzza.storage_stats(gpu).get("eviction_count", 0))
            for (name, sql), (_, exp_rows) in zip(queries, expected):
                ctx = f"{backend}:ds={disabled}:{name}"
                actual = gpu.execute(sql).fetchall()
                _assert_rows_bit_exact(actual, exp_rows, ctx)
                _assert_gpu_clean(gpu, ev0, ctx)

            if disabled == 0 and backend == "tzdb":
                # Forced retired agg.a3_compressed_preagg must still fail closed.
                monkeypatch.setenv("TENZZA_FORCE_VARIANT", "agg.a3_compressed_preagg")
                try:
                    with pytest.raises(duckdb.NotImplementedException, match="INELIGIBLE_FORCED_VARIANT"):
                        gpu.execute(queries[0][1]).fetchall()
                finally:
                    monkeypatch.delenv("TENZZA_FORCE_VARIANT", raising=False)


def test_post_prepare_active_row_reduction_decline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """When filtered active_rows < 2 * plan.out_rows, Layer 1B declines cleanly to standard agg."""
    device = _require_gpu()
    # 16 RGs * 16384 = 262,144 rows: 1,000 unique values per RG repeated ~16x overall,
    # filtered down to ~1,200 surviving rows across all 16 RGs so out_rows > active_rows / 2.
    src, shell = _build_tzdb(
        tmp_path,
        device,
        "sparse_filt",
        "SELECT CASE WHEN (i % 16384) < 80 THEN 'rare_' || CAST(i % 16384 AS VARCHAR) || '_' || CAST(i // 16384 AS VARCHAR) "
        "ELSE 'common_' || CAST(i % 16 AS VARCHAR) END AS s FROM range(262144) t(i)",
    )
    sql = (
        "SELECT SUBSTRING(s, 1, 6) AS k, COUNT(*) AS c, SUM(STRLEN(s)) AS sl, AVG(STRLEN(s)) AS al "
        "FROM sparse_filt WHERE STARTS_WITH(s, 'rare_') GROUP BY 1 ORDER BY 1"
    )
    with duckdb.connect(str(src), config={"threads": 2}) as cpu:
        expected = cpu.execute(sql).fetchall()
    monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", "0")
    with tenzza.connect(
        str(shell), device=device, mode="gpu", require_native=True, read_only=True, cpu_threads=2
    ) as gpu:
        gpu.execute("SET tenzza_disable_specializations=0")
        ev0 = int(tenzza.storage_stats(gpu).get("eviction_count", 0))
        actual = gpu.execute(sql).fetchall()
        _assert_rows_bit_exact(actual, expected, "post_prepare_decline")
        _assert_gpu_clean(gpu, ev0, "post_prepare_decline")


def test_forced_streaming_chunks_and_tight_budget_extended_filter_witness(tmp_path: Path) -> None:
    """Subprocess tight-budget checks exercising:
    1. Multi-chunk streaming local_dict_weights (_pad[0] == 1) on decomposable aggs (~82 MiB dict).
    2. Non-vacuous ExtendedOrGroupingSets (ANY_VALUE/BIT_AND/BIT_OR) + FILTER under tight VRAM budget
       where full flat materialization of 2M x 256B strings (~512 MiB) would exceed budget.
    """
    device = _require_gpu()
    # Dataset 1: 80 RGs * 16,384 = 1,310,720 rows; 4,096 distinct ~250B strings/RG -> ~82 MiB dedup bytes (> 64 MiB chunk cap under 768 MiB budget).
    stream_src, stream_shell = _build_tzdb(
        tmp_path,
        device,
        "stream_dict",
        "SELECT 'g' || CAST(i % 19 AS VARCHAR) || ':' || REPEAT('x', 240) || LPAD(CAST((i % 4096) AS VARCHAR), 4, '0') AS s "
        "FROM range(1310720) t(i)",
    )
    # Dataset 2: 128 RGs * 16,384 = 2,097,152 rows; 8 distinct ~260B strings (~545 MiB flat, ~2 KiB dedup).
    ext_src, ext_shell = _build_tzdb(
        tmp_path,
        device,
        "ext_witness",
        "SELECT 'k' || CAST(i % 8 AS VARCHAR) || ':' || REPEAT('z', 256) || CAST(i % 8 AS VARCHAR) AS s "
        "FROM range(2097152) t(i)",
    )

    stream_sql = (
        "SELECT SUBSTRING(s, 1, 3) AS k, COUNT(*) AS c, SUM(STRLEN(s)) AS sl, "
        "AVG(STRLEN(s)) AS al, MIN(s) AS mn, MAX(s) AS mx "
        "FROM stream_dict GROUP BY 1 ORDER BY 1"
    )
    ext_sqls = [
        (
            "ext_any_bit",
            "SELECT SUBSTRING(s, 1, 2) AS k, ANY_VALUE(s) AS av, "
            "BIT_AND(STRLEN(s)) AS ba, BIT_OR(STRLEN(s)) AS bo, COUNT(*) AS c "
            "FROM ext_witness GROUP BY 1 ORDER BY 1",
        ),
        (
            "filter_count_sum",
            "SELECT SUBSTRING(s, 1, 2) AS k, "
            "COUNT(*) FILTER (WHERE STARTS_WITH(s, 'k0:') OR STARTS_WITH(s, 'k1:')) AS cf, "
            "SUM(STRLEN(s)) FILTER (WHERE STARTS_WITH(s, 'k0:') OR STARTS_WITH(s, 'k1:')) AS sf "
            "FROM ext_witness GROUP BY 1 ORDER BY 1",
        ),
    ]

    with duckdb.connect(str(stream_src), config={"threads": 2}) as cpu:
        exp_stream = cpu.execute(stream_sql).fetchall()
    with duckdb.connect(str(ext_src), config={"threads": 2}) as cpu:
        exp_ext = [cpu.execute(sql).fetchall() for _, sql in ext_sqls]

    helper_script = tmp_path / "run_tight_budget.py"
    helper_script.write_text(
        """
import json, os, sys
import tenzza

mode = sys.argv[1]
db_path = sys.argv[2]
sqls = json.loads(sys.argv[3])
device = sys.argv[4]

with tenzza.connect(db_path, device=device, mode="gpu", require_native=True, read_only=True, cpu_threads=2) as gpu:
    gpu.execute("SET tenzza_disable_specializations=0")
    ev0 = int(tenzza.storage_stats(gpu).get("eviction_count", 0))
    out = []
    for sql in sqls:
        rows = gpu.execute(sql).fetchall()
        st = tenzza.status(gpu)
        assert st["selected_engine"] == "tenzza", st
        assert int(st["cpu_fallback_executions"]) == 0, st
        assert st["physical_variant"] != "agg.a3_compressed_preagg", st
        cur = gpu.execute("SELECT * FROM tenzza_memory_stats()")
        cols = [d[0] for d in cur.description]
        mstats = dict(zip(cols, cur.fetchall()[0]))
        assert int(mstats["query_live_bytes"]) == 0, mstats
        out.append(rows)
    ev1 = int(tenzza.storage_stats(gpu).get("eviction_count", 0))
    assert ev1 == ev0, (mode, ev0, ev1)
    print(json.dumps(out))
""",
        encoding="utf-8",
    )

    import json

    for mode, budget_mb, db_path, sql_list, expected_list in (
        ("streaming_multi_chunk", "768", stream_shell, [stream_sql], [exp_stream]),
        ("ext_tight_budget", "512", ext_shell, [s for _, s in ext_sqls], exp_ext),
    ):
        env = os.environ.copy()
        env["TENZZA_VRAM_BUDGET_MB"] = budget_mb
        env["TENZZA_DISABLE_SPECIALIZATIONS"] = "0"
        proc = subprocess.run(
            [sys.executable, str(helper_script), mode, str(db_path), json.dumps(sql_list), device],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"{mode} failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        actual_list = json.loads(proc.stdout.strip().splitlines()[-1])
        for act_rows, exp_rows in zip(actual_list, expected_list):
            act_tuples = [tuple(r) for r in act_rows]
            _assert_rows_bit_exact(act_tuples, exp_rows, mode)
