# SPDX-License-Identifier: Apache-2.0
# Floating quantile selection tests are licensed under LicenseRef-MITNAR-1.0.
"""R7 bit-exact signed-zero (-0.0 vs +0.0) closure regression suite.

Verifies GPU vs live DuckDB 1.3.0 CPU (`config={"threads": "2"}`) in BOTH
default GPU mode and `TENZZA_DISABLE_SPECIALIZATIONS=1` using exact
`math.copysign(1.0, v)` checks across all 7 R7 root-cause fixes:
  1. Zero-expansion calendar-RANGE / dynamic ROWS / EXCLUDE / cumulative
     SUM(DISTINCT) / AVG(DISTINCT) window F64 prefix sums.
  2. Deterministic first-seen tie semantics for window MIN/MAX across full
     partition, running UNBOUNDED PRECEDING, bounded small & RMQ sliding ROWS,
     general segment-tree RANGE/GROUPS/EXCLUDE/FILTER, and hash-partition
     unordered OVER () / OVER (PARTITION BY ...) on 250+ row tie runs.
  3. ENTROPY and SUM/AVG(DISTINCT) canonical equality (-0.0 == +0.0) and
     finalized +0.0 sign across both sort (< 16384) and L2 (>= 16384) paths.
  4. A7 grouped agg Top-K ORDER BY MIN(d)/MAX(d), k LIMIT N tie-breaking
     between -0.0 and +0.0 groups on DOUBLE and FLOAT.
  5. AOT lift ABS(-0.0) / ABS(-0.0::FLOAT) and -0.0::FLOAT constant loading.
  6. Multi-point QUANTILE_CONT(x, [...]) on FLOAT and DOUBLE across all--0.0
     and mixed zero inputs.
  7. Zero-materialization join->agg SUM/AVG canonicalization on DOUBLE/FLOAT.
"""

from __future__ import annotations

import datetime
from decimal import Decimal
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
    reason="R7 signed-zero bit-exact closure suite requires a CUDA or ROCm/HIP GPU",
)


def _assert_zero_fallbacks(status: dict[str, Any], ctx: str) -> None:
    assert status.get("selected_engine") == "tenzza", (
        f"{ctx}: expected selected_engine='tenzza', got status={status!r}"
    )
    assert status.get("support_code") == "SUPPORTED", (
        f"{ctx}: expected support_code='SUPPORTED', got status={status!r}"
    )
    assert status.get("cpu_fallback_executions", 0) == 0, (
        f"{ctx}: unexpected CPU fallback, status={status!r}"
    )


def _fmt_val(v: Any) -> str:
    if isinstance(v, float) and v == 0.0:
        return "-0.0" if math.copysign(1.0, v) < 0.0 else "+0.0"
    if isinstance(v, list):
        return "[" + ", ".join(_fmt_val(x) for x in v) + "]"
    return repr(v)


def _values_equal_bit_exact_zero(av: Any, ev: Any) -> bool:
    if av is None or ev is None:
        return av is None and ev is None
    if isinstance(av, list) and isinstance(ev, list):
        return len(av) == len(ev) and all(
            _values_equal_bit_exact_zero(x, y) for x, y in zip(av, ev)
        )
    if isinstance(av, float) and isinstance(ev, float):
        if math.isnan(av) and math.isnan(ev):
            return True
        if math.isinf(av) and math.isinf(ev):
            return (av > 0) == (ev > 0)
        if av == 0.0 and ev == 0.0:
            return math.copysign(1.0, av) == math.copysign(1.0, ev)
        return math.isclose(av, ev, rel_tol=1e-9, abs_tol=1e-9)
    if isinstance(av, Decimal) and isinstance(ev, Decimal):
        return av == ev
    if isinstance(av, (datetime.date, datetime.datetime)) and isinstance(
        ev, (datetime.date, datetime.datetime)
    ):
        return type(av) is type(ev) and av == ev
    return av == ev


def _assert_rows_equal(
    actual: list[tuple[Any, ...]],
    expected: list[tuple[Any, ...]],
    ctx: str,
) -> None:
    assert len(actual) == len(expected), (
        f"{ctx}: row count mismatch {len(actual)} != {len(expected)}\n"
        f"actual={actual[:10]!r}\nexpected={expected[:10]!r}"
    )
    for r_idx, (ar, er) in enumerate(zip(actual, expected)):
        assert len(ar) == len(er), f"{ctx}: row {r_idx} arity mismatch {len(ar)} != {len(er)}"
        for c_idx, (av, ev) in enumerate(zip(ar, er)):
            assert _values_equal_bit_exact_zero(av, ev), (
                f"{ctx}: mismatch at row {r_idx} col {c_idx}: "
                f"actual={_fmt_val(av)} ({type(av).__name__}) vs "
                f"expected={_fmt_val(ev)} ({type(ev).__name__})"
            )


def _run_parity_matrix(
    db_path: Path,
    queries: list[tuple[str, str]],
    monkeypatch: pytest.MonkeyPatch,
    *,
    require_native: bool = True,
) -> dict[str, list[tuple[Any, ...]]]:
    device = _GPU_DEVICE
    assert device is not None
    oracle = duckdb.connect(str(db_path), read_only=True, config={"threads": "2"})
    try:
        expected = {name: oracle.execute(sql).fetchall() for name, sql in queries}
    finally:
        oracle.close()

    for disable_spec in ("0", "1"):
        if disable_spec == "1":
            monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", "1")
        else:
            monkeypatch.delenv("TENZZA_DISABLE_SPECIALIZATIONS", raising=False)
        con = tenzza.connect(
            str(db_path),
            mode="gpu" if require_native else "auto",
            device=device,
            require_native=require_native,
            read_only=True,
        )
        try:
            for name, sql in queries:
                actual = con.execute(sql).fetchall()
                ctx = f"disable_spec={disable_spec}/{name}"
                if require_native:
                    _assert_zero_fallbacks(tenzza.status(con), ctx)
                _assert_rows_equal(actual, expected[name], ctx)
        finally:
            con.close()
    return expected


def _build_r7_db(db_path: Path) -> None:
    con = duckdb.connect(str(db_path), config={"threads": "2"})
    try:
        # Force uncompressed segments + ensure mixed -0.0/+0.0 columns contain
        # at least one non-zero value so DuckDB CHECKPOINT never collapses
        # mixed zeros via Constant/RLE (-0.0 == +0.0).
        con.execute("PRAGMA force_compression = 'uncompressed';")
        con.execute(
            """
            -- 1. Zero-expansion calendar-RANGE, dynamic ROWS, EXCLUDE, cumulative DISTINCT
            CREATE TABLE r7_cal_win AS
            SELECT
                i::INTEGER AS id,
                (i % 3)::INTEGER AS grp,
                (DATE '2024-01-01' + ((i // 3) * 15)::INTEGER) AS dt,
                CAST('-0.0' AS DOUBLE) AS d_neg0,
                CASE
                    WHEN i = 89 THEN 4.0::DOUBLE
                    WHEN i % 5 = 0 THEN NULL::DOUBLE
                    WHEN i % 2 = 0 THEN CAST('-0.0' AS DOUBLE)
                    ELSE CAST('0.0' AS DOUBLE)
                END AS d_mix,
                CASE
                    WHEN i % 3 = 0 THEN CAST('-0.0' AS DOUBLE)
                    WHEN i % 3 = 1 THEN CAST('0.0' AS DOUBLE)
                    ELSE 2.0::DOUBLE
                END AS d_dist,
                CAST('-0.0' AS FLOAT) AS f_neg0,
                CASE
                    WHEN i = 89 THEN 4.0::FLOAT
                    WHEN i % 2 = 0 THEN CAST('-0.0' AS FLOAT)
                    ELSE CAST('0.0' AS FLOAT)
                END AS f_mix,
                (1 + (i % 4))::BIGINT AS off_lo,
                (i % 3)::BIGINT AS off_hi
            FROM range(0, 90) t(i);

            -- 2a. Window MIN/MAX deterministic first-seen ties (260 rows per pattern!)
            --     pat=0: [+0.0, -0.0, -0.0, ...] (260 rows -> MIN=+0.0, MAX=+0.0)
            --     pat=1: [-0.0, +0.0, +0.0, ...] (260 rows -> MIN=-0.0, MAX=-0.0)
            --     pat=2: all -0.0                (260 rows -> MIN=-0.0, MAX=-0.0)
            --     pat=3: all +0.0                (260 rows -> MIN=+0.0, MAX=+0.0)
            --     pat=4: [-1.0, +0.0, -0.0, ...] (260 rows -> MIN=-1.0, MAX=+0.0)
            --     pat=5: [+1.0, -0.0, +0.0, ...] (260 rows -> MIN=-0.0, MAX=+1.0)
            CREATE TABLE r7_win_ties AS
            SELECT
                (p * 260 + s)::INTEGER AS id,
                p::INTEGER AS pat,
                s::INTEGER AS seq,
                (s // 4)::INTEGER AS peer_ord,
                CASE
                    WHEN p = 0 THEN CASE WHEN s = 0 THEN CAST('0.0' AS DOUBLE) ELSE CAST('-0.0' AS DOUBLE) END
                    WHEN p = 1 THEN CASE WHEN s = 0 THEN CAST('-0.0' AS DOUBLE) ELSE CAST('0.0' AS DOUBLE) END
                    WHEN p = 2 THEN CAST('-0.0' AS DOUBLE)
                    WHEN p = 3 THEN CAST('0.0' AS DOUBLE)
                    WHEN p = 4 THEN CASE WHEN s = 0 THEN (-1.0)::DOUBLE WHEN s = 1 THEN CAST('0.0' AS DOUBLE) ELSE CAST('-0.0' AS DOUBLE) END
                    ELSE CASE WHEN s = 0 THEN (1.0)::DOUBLE WHEN s = 1 THEN CAST('-0.0' AS DOUBLE) ELSE CAST('0.0' AS DOUBLE) END
                END AS d,
                CASE
                    WHEN p = 0 THEN CASE WHEN s = 0 THEN CAST('0.0' AS FLOAT) ELSE CAST('-0.0' AS FLOAT) END
                    WHEN p = 1 THEN CASE WHEN s = 0 THEN CAST('-0.0' AS FLOAT) ELSE CAST('0.0' AS FLOAT) END
                    WHEN p = 2 THEN CAST('-0.0' AS FLOAT)
                    WHEN p = 3 THEN CAST('0.0' AS FLOAT)
                    WHEN p = 4 THEN CASE WHEN s = 0 THEN (-1.0)::FLOAT WHEN s = 1 THEN CAST('0.0' AS FLOAT) ELSE CAST('-0.0' AS FLOAT) END
                    ELSE CASE WHEN s = 0 THEN (1.0)::FLOAT WHEN s = 1 THEN CAST('-0.0' AS FLOAT) ELSE CAST('0.0' AS FLOAT) END
                END AS f
            FROM range(0, 6) tp(p), range(0, 260) ts(s);

            -- 2b. Global OVER () hash fast-path tables (+0.0 first vs -0.0 first, 300 rows)
            --     Trailing sentinel (+1.0 for MIN, -1.0 for MAX) keeps segments Uncompressed
            --     while preserving 299 mixed zeros where row 0 determines the winning sign.
            CREATE TABLE r7_win_global_pos_first AS
            SELECT
                i::INTEGER AS id,
                CASE WHEN i = 0 THEN CAST('0.0' AS DOUBLE) WHEN i = 299 THEN (1.0)::DOUBLE ELSE CAST('-0.0' AS DOUBLE) END AS d_min,
                CASE WHEN i = 0 THEN CAST('0.0' AS DOUBLE) WHEN i = 299 THEN (-1.0)::DOUBLE ELSE CAST('-0.0' AS DOUBLE) END AS d_max,
                CASE WHEN i = 0 THEN CAST('0.0' AS FLOAT) WHEN i = 299 THEN (1.0)::FLOAT ELSE CAST('-0.0' AS FLOAT) END AS f_min,
                CASE WHEN i = 0 THEN CAST('0.0' AS FLOAT) WHEN i = 299 THEN (-1.0)::FLOAT ELSE CAST('-0.0' AS FLOAT) END AS f_max
            FROM range(0, 300) t(i);

            CREATE TABLE r7_win_global_neg_first AS
            SELECT
                i::INTEGER AS id,
                CASE WHEN i = 0 THEN CAST('-0.0' AS DOUBLE) WHEN i = 299 THEN (1.0)::DOUBLE ELSE CAST('0.0' AS DOUBLE) END AS d_min,
                CASE WHEN i = 0 THEN CAST('-0.0' AS DOUBLE) WHEN i = 299 THEN (-1.0)::DOUBLE ELSE CAST('0.0' AS DOUBLE) END AS d_max,
                CASE WHEN i = 0 THEN CAST('-0.0' AS FLOAT) WHEN i = 299 THEN (1.0)::FLOAT ELSE CAST('0.0' AS FLOAT) END AS f_min,
                CASE WHEN i = 0 THEN CAST('-0.0' AS FLOAT) WHEN i = 299 THEN (-1.0)::FLOAT ELSE CAST('0.0' AS FLOAT) END AS f_max,
                CAST('-0.0' AS DOUBLE) AS d_all_neg,
                CAST('-0.0' AS FLOAT) AS f_all_neg
            FROM range(0, 300) t(i);

            -- 2c. Large partitioned table (n = 6000 >= 4096 -> hash-partition Case B)
            CREATE TABLE r7_win_hash_large AS
            SELECT
                i::INTEGER AS id,
                (i % 6)::INTEGER AS pat,
                CASE
                    WHEN (i % 6) = 0 THEN CASE WHEN i < 6 THEN CAST('0.0' AS DOUBLE) ELSE CAST('-0.0' AS DOUBLE) END
                    WHEN (i % 6) = 1 THEN CASE WHEN i < 6 THEN CAST('-0.0' AS DOUBLE) ELSE CAST('0.0' AS DOUBLE) END
                    WHEN (i % 6) = 2 THEN CAST('-0.0' AS DOUBLE)
                    WHEN (i % 6) = 3 THEN CAST('0.0' AS DOUBLE)
                    WHEN (i % 6) = 4 THEN CASE WHEN i < 6 THEN (-1.0)::DOUBLE WHEN i < 12 THEN CAST('0.0' AS DOUBLE) ELSE CAST('-0.0' AS DOUBLE) END
                    ELSE CASE WHEN i < 6 THEN (1.0)::DOUBLE WHEN i < 12 THEN CAST('-0.0' AS DOUBLE) ELSE CAST('0.0' AS DOUBLE) END
                END AS d,
                CASE
                    WHEN (i % 6) = 0 THEN CASE WHEN i < 6 THEN CAST('0.0' AS FLOAT) ELSE CAST('-0.0' AS FLOAT) END
                    WHEN (i % 6) = 1 THEN CASE WHEN i < 6 THEN CAST('-0.0' AS FLOAT) ELSE CAST('0.0' AS FLOAT) END
                    WHEN (i % 6) = 2 THEN CAST('-0.0' AS FLOAT)
                    WHEN (i % 6) = 3 THEN CAST('0.0' AS FLOAT)
                    WHEN (i % 6) = 4 THEN CASE WHEN i < 6 THEN (-1.0)::FLOAT WHEN i < 12 THEN CAST('0.0' AS FLOAT) ELSE CAST('-0.0' AS FLOAT) END
                    ELSE CASE WHEN i < 6 THEN (1.0)::FLOAT WHEN i < 12 THEN CAST('-0.0' AS FLOAT) ELSE CAST('0.0' AS FLOAT) END
                END AS f
            FROM range(0, 6000) t(i);

            -- 3. ENTROPY & SUM/AVG(DISTINCT): small (<16384 -> sort) and large (>=16384 -> L2)
            --    Sentinel row grp=99 with 1.0 keeps d_mix/f_mix Uncompressed so grp<99 holds
            --    genuine alternating -0.0 and +0.0 values on disk.
            CREATE TABLE r7_ent_small (
                grp INTEGER NOT NULL,
                d_mix DOUBLE NOT NULL,
                d_mix2 DOUBLE NOT NULL,
                d_neg0 DOUBLE NOT NULL,
                f_mix FLOAT NOT NULL,
                f_mix2 FLOAT NOT NULL,
                f_neg0 FLOAT NOT NULL
            );
            INSERT INTO r7_ent_small
            SELECT
                (i % 4)::INTEGER AS grp,
                CASE WHEN i % 2 = 0 THEN CAST('-0.0' AS DOUBLE) ELSE CAST('0.0' AS DOUBLE) END AS d_mix,
                CASE WHEN i % 3 = 0 THEN CAST('-0.0' AS DOUBLE) WHEN i % 3 = 1 THEN CAST('0.0' AS DOUBLE) ELSE 2.0::DOUBLE END AS d_mix2,
                CAST('-0.0' AS DOUBLE) AS d_neg0,
                CASE WHEN i % 2 = 0 THEN CAST('-0.0' AS FLOAT) ELSE CAST('0.0' AS FLOAT) END AS f_mix,
                CASE WHEN i % 3 = 0 THEN CAST('-0.0' AS FLOAT) WHEN i % 3 = 1 THEN CAST('0.0' AS FLOAT) ELSE 2.0::FLOAT END AS f_mix2,
                CAST('-0.0' AS FLOAT) AS f_neg0
            FROM range(0, 120) t(i);
            INSERT INTO r7_ent_small VALUES
                (99, 1.0::DOUBLE, 1.0::DOUBLE, CAST('-0.0' AS DOUBLE), 1.0::FLOAT, 1.0::FLOAT, CAST('-0.0' AS FLOAT));

            CREATE TABLE r7_ent_large AS
            SELECT
                (i % 8)::INTEGER AS grp,
                CASE WHEN i % 2 = 0 THEN CAST('-0.0' AS DOUBLE) ELSE CAST('0.0' AS DOUBLE) END AS d_mix,
                CASE WHEN i % 3 = 0 THEN CAST('-0.0' AS DOUBLE) WHEN i % 3 = 1 THEN CAST('0.0' AS DOUBLE) ELSE 2.0::DOUBLE END AS d_mix2,
                CAST('-0.0' AS DOUBLE) AS d_neg0,
                CASE WHEN i % 2 = 0 THEN CAST('-0.0' AS FLOAT) ELSE CAST('0.0' AS FLOAT) END AS f_mix,
                CASE WHEN i % 3 = 0 THEN CAST('-0.0' AS FLOAT) WHEN i % 3 = 1 THEN CAST('0.0' AS FLOAT) ELSE 2.0::FLOAT END AS f_mix2,
                CAST('-0.0' AS FLOAT) AS f_neg0
            FROM range(0, 20000) t(i)
            UNION ALL
            SELECT 99::INTEGER, 1.0::DOUBLE, 1.0::DOUBLE, CAST('-0.0' AS DOUBLE), 1.0::FLOAT, 1.0::FLOAT, CAST('-0.0' AS FLOAT);

            -- 4. A7 grouped agg Top-K ORDER BY MIN(d)/MAX(d), k LIMIT 5
            --    k=0..63 alternate +0.0 (even) / -0.0 (odd) and MUST defer to k!
            --    k=64 sentinel (+10.0 for ASC, -10.0 for DESC) keeps storage Uncompressed
            --    and sorts strictly after all zero groups without needing a WHERE filter.
            CREATE TABLE r7_topk_ties AS
            SELECT
                (i % 65)::INTEGER AS k,
                CASE
                    WHEN (i % 65) = 64 THEN (10.0)::DOUBLE
                    WHEN (i % 65) % 2 = 0 THEN CAST('0.0' AS DOUBLE)
                    ELSE CAST('-0.0' AS DOUBLE)
                END AS d_asc,
                CASE
                    WHEN (i % 65) = 64 THEN (-10.0)::DOUBLE
                    WHEN (i % 65) % 2 = 0 THEN CAST('0.0' AS DOUBLE)
                    ELSE CAST('-0.0' AS DOUBLE)
                END AS d_desc,
                CASE
                    WHEN (i % 65) = 64 THEN (10.0)::FLOAT
                    WHEN (i % 65) % 2 = 0 THEN CAST('0.0' AS FLOAT)
                    ELSE CAST('-0.0' AS FLOAT)
                END AS f_asc,
                CASE
                    WHEN (i % 65) = 64 THEN (-10.0)::FLOAT
                    WHEN (i % 65) % 2 = 0 THEN CAST('0.0' AS FLOAT)
                    ELSE CAST('-0.0' AS FLOAT)
                END AS f_desc
            FROM range(0, 4160) t(i);

            -- 6. Multi-point QUANTILE_CONT on FLOAT & DOUBLE (even, odd, interior -0.0, pure +0.0)
            CREATE TABLE r7_multi_q (
                grp INTEGER NOT NULL,
                d DOUBLE NOT NULL,
                f FLOAT NOT NULL
            );
            INSERT INTO r7_multi_q VALUES
                -- grp 0: even count (4) of all -0.0
                (0, CAST('-0.0' AS DOUBLE), CAST('-0.0' AS FLOAT)),
                (0, CAST('-0.0' AS DOUBLE), CAST('-0.0' AS FLOAT)),
                (0, CAST('-0.0' AS DOUBLE), CAST('-0.0' AS FLOAT)),
                (0, CAST('-0.0' AS DOUBLE), CAST('-0.0' AS FLOAT)),
                -- grp 1: odd count (3) of all -0.0
                (1, CAST('-0.0' AS DOUBLE), CAST('-0.0' AS FLOAT)),
                (1, CAST('-0.0' AS DOUBLE), CAST('-0.0' AS FLOAT)),
                (1, CAST('-0.0' AS DOUBLE), CAST('-0.0' AS FLOAT)),
                -- grp 2: interior -0.0 pair bounded by -1.0 and +1.0 (keeps table Uncompressed)
                (2, (-1.0)::DOUBLE, (-1.0)::FLOAT),
                (2, CAST('-0.0' AS DOUBLE), CAST('-0.0' AS FLOAT)),
                (2, CAST('-0.0' AS DOUBLE), CAST('-0.0' AS FLOAT)),
                (2, (1.0)::DOUBLE, (1.0)::FLOAT),
                -- grp 3: all +0.0
                (3, CAST('0.0' AS DOUBLE), CAST('0.0' AS FLOAT)),
                (3, CAST('0.0' AS DOUBLE), CAST('0.0' AS FLOAT)),
                (3, CAST('0.0' AS DOUBLE), CAST('0.0' AS FLOAT)),
                (3, CAST('0.0' AS DOUBLE), CAST('0.0' AS FLOAT));

            -- 7. Zero-mat join->agg SUM/AVG on all -0.0 and mixed zero
            --    Unmatched sentinel probe row (k=999, 1.0) keeps pd_mix/pf_mix Uncompressed.
            CREATE TABLE r7_j_probe AS
            SELECT
                (i % 32)::INTEGER AS k,
                CAST('-0.0' AS DOUBLE) AS pd_neg0,
                CASE WHEN i % 2 = 0 THEN CAST('-0.0' AS DOUBLE) ELSE CAST('0.0' AS DOUBLE) END AS pd_mix,
                CAST('-0.0' AS FLOAT) AS pf_neg0,
                CASE WHEN i % 2 = 0 THEN CAST('-0.0' AS FLOAT) ELSE CAST('0.0' AS FLOAT) END AS pf_mix
            FROM range(0, 512) t(i)
            UNION ALL
            SELECT 999::INTEGER, CAST('-0.0' AS DOUBLE), 1.0::DOUBLE, CAST('-0.0' AS FLOAT), 1.0::FLOAT;

            CREATE TABLE r7_j_build AS
            SELECT
                i::INTEGER AS k,
                (i % 4)::INTEGER AS grp,
                CAST('-0.0' AS DOUBLE) AS bd_neg0,
                CAST('-0.0' AS FLOAT) AS bf_neg0
            FROM range(0, 32) t(i);
            CHECKPOINT;
            """
        )
        # 5. AOT lift table created with default compression so Constant/RLE lift is also exercised
        con.execute("PRAGMA force_compression = 'auto';")
        con.execute(
            """
            CREATE TABLE r7_aot_lift AS
            SELECT
                i::INTEGER AS id,
                CAST('-0.0' AS DOUBLE) AS d_neg0,
                CAST('-0.0' AS FLOAT) AS f_neg0,
                CASE WHEN i % 3 = 0 THEN NULL::FLOAT ELSE (1.0)::FLOAT END AS f_nullable,
                (1.0)::FLOAT AS f_one,
                (i % 2 = 0) AS flag
            FROM range(0, 1024) t(i);
            CHECKPOINT;
            """
        )
    finally:
        con.close()


def test_r7_rank1_zero_expansion_window_prefix_sum_and_distinct(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "r7_rank1.duckdb"
    _build_r7_db(db_path)

    queries = [
        (
            "calendar_range_sum_avg_neg0_and_mix",
            """
            SELECT id,
                   SUM(d_neg0) OVER (PARTITION BY grp ORDER BY dt RANGE BETWEEN INTERVAL '1 month' PRECEDING AND CURRENT ROW),
                   AVG(d_neg0) OVER (PARTITION BY grp ORDER BY dt RANGE BETWEEN INTERVAL '1 month' PRECEDING AND CURRENT ROW),
                   SUM(d_mix) OVER (PARTITION BY grp ORDER BY dt RANGE BETWEEN INTERVAL '1 month' PRECEDING AND CURRENT ROW),
                   AVG(d_mix) OVER (PARTITION BY grp ORDER BY dt RANGE BETWEEN INTERVAL '1 month' PRECEDING AND CURRENT ROW),
                   SUM(f_neg0) OVER (PARTITION BY grp ORDER BY dt RANGE BETWEEN INTERVAL '1 month' PRECEDING AND CURRENT ROW),
                   AVG(f_neg0) OVER (PARTITION BY grp ORDER BY dt RANGE BETWEEN INTERVAL '1 month' PRECEDING AND CURRENT ROW),
                   FIRST_VALUE(d_neg0) OVER (PARTITION BY grp ORDER BY dt RANGE BETWEEN INTERVAL '1 month' PRECEDING AND CURRENT ROW),
                   LAST_VALUE(f_neg0) OVER (PARTITION BY grp ORDER BY dt RANGE BETWEEN INTERVAL '1 month' PRECEDING AND CURRENT ROW)
            FROM r7_cal_win
            ORDER BY id
            """,
        ),
        (
            "dynamic_range_sum_avg_neg0_and_mix",
            """
            SELECT id,
                   SUM(d_neg0) OVER (PARTITION BY grp ORDER BY id RANGE BETWEEN off_lo PRECEDING AND off_hi FOLLOWING),
                   AVG(d_neg0) OVER (PARTITION BY grp ORDER BY id RANGE BETWEEN off_lo PRECEDING AND off_hi FOLLOWING),
                   SUM(d_mix) OVER (PARTITION BY grp ORDER BY id RANGE BETWEEN off_lo PRECEDING AND off_hi FOLLOWING),
                   AVG(d_mix) OVER (PARTITION BY grp ORDER BY id RANGE BETWEEN off_lo PRECEDING AND off_hi FOLLOWING)
            FROM r7_cal_win
            ORDER BY id
            """,
        ),
        (
            "calendar_range_exclude_sum_avg",
            """
            SELECT id,
                   SUM(d_neg0) OVER (PARTITION BY grp ORDER BY dt RANGE BETWEEN INTERVAL '1 month' PRECEDING AND INTERVAL '1 month' FOLLOWING EXCLUDE CURRENT ROW),
                   AVG(d_neg0) OVER (PARTITION BY grp ORDER BY dt RANGE BETWEEN INTERVAL '1 month' PRECEDING AND INTERVAL '1 month' FOLLOWING EXCLUDE CURRENT ROW),
                   SUM(d_neg0) OVER (PARTITION BY grp ORDER BY dt RANGE BETWEEN INTERVAL '1 month' PRECEDING AND INTERVAL '1 month' FOLLOWING EXCLUDE GROUP),
                   AVG(d_mix) OVER (PARTITION BY grp ORDER BY dt RANGE BETWEEN INTERVAL '1 month' PRECEDING AND INTERVAL '1 month' FOLLOWING EXCLUDE TIES)
            FROM r7_cal_win
            ORDER BY id
            """,
        ),
        (
            "calendar_range_cumulative_sum_avg_distinct",
            """
            SELECT id,
                   COUNT(DISTINCT d_mix) OVER (PARTITION BY grp ORDER BY dt RANGE BETWEEN UNBOUNDED PRECEDING AND INTERVAL '1 month' FOLLOWING),
                   SUM(DISTINCT d_neg0) OVER (PARTITION BY grp ORDER BY dt RANGE BETWEEN UNBOUNDED PRECEDING AND INTERVAL '1 month' FOLLOWING),
                   AVG(DISTINCT d_neg0) OVER (PARTITION BY grp ORDER BY dt RANGE BETWEEN UNBOUNDED PRECEDING AND INTERVAL '1 month' FOLLOWING),
                   SUM(DISTINCT d_dist) OVER (PARTITION BY grp ORDER BY dt RANGE BETWEEN UNBOUNDED PRECEDING AND INTERVAL '1 month' FOLLOWING),
                   AVG(DISTINCT d_dist) OVER (PARTITION BY grp ORDER BY dt RANGE BETWEEN UNBOUNDED PRECEDING AND INTERVAL '1 month' FOLLOWING)
            FROM r7_cal_win
            ORDER BY id
            """,
        ),
    ]
    _run_parity_matrix(db_path, queries, monkeypatch, require_native=True)


def test_r7_rank2_window_minmax_first_seen_ties(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "r7_rank2.duckdb"
    _build_r7_db(db_path)

    queries = [
        (
            "win_full_partition_and_running_ties_260rows",
            """
            SELECT id,
                   MIN(d) OVER (PARTITION BY pat ORDER BY seq ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING),
                   MAX(d) OVER (PARTITION BY pat ORDER BY seq ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING),
                   MIN(d) OVER (PARTITION BY pat ORDER BY seq ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW),
                   MAX(d) OVER (PARTITION BY pat ORDER BY seq ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW),
                   MIN(d) OVER (PARTITION BY pat ORDER BY peer_ord RANGE BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW),
                   MAX(d) OVER (PARTITION BY pat ORDER BY peer_ord RANGE BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW),
                   MIN(f) OVER (PARTITION BY pat ORDER BY seq ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW),
                   MAX(f) OVER (PARTITION BY pat ORDER BY seq ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW)
            FROM r7_win_ties
            ORDER BY id
            """,
        ),
        (
            "win_bounded_small_and_groups_exclude_filter_ties",
            """
            SELECT id,
                   MIN(d) OVER (PARTITION BY pat ORDER BY seq ROWS BETWEEN 3 PRECEDING AND CURRENT ROW),
                   MAX(d) OVER (PARTITION BY pat ORDER BY seq ROWS BETWEEN 3 PRECEDING AND CURRENT ROW),
                   MIN(f) OVER (PARTITION BY pat ORDER BY seq ROWS BETWEEN 3 PRECEDING AND CURRENT ROW),
                   MAX(f) OVER (PARTITION BY pat ORDER BY seq ROWS BETWEEN 3 PRECEDING AND CURRENT ROW),
                   MIN(d) OVER (PARTITION BY pat ORDER BY peer_ord GROUPS BETWEEN 2 PRECEDING AND 2 FOLLOWING EXCLUDE CURRENT ROW),
                   MAX(d) OVER (PARTITION BY pat ORDER BY peer_ord GROUPS BETWEEN 2 PRECEDING AND 2 FOLLOWING EXCLUDE CURRENT ROW),
                   MIN(d) FILTER (WHERE seq >= 0) OVER (PARTITION BY pat ORDER BY seq ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW),
                   MAX(d) FILTER (WHERE seq >= 0) OVER (PARTITION BY pat ORDER BY seq ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW)
            FROM r7_win_ties
            ORDER BY id
            """,
        ),
        (
            "win_hash_global_over_pos_first",
            """
            SELECT id,
                   MIN(d_min) OVER (), MAX(d_max) OVER (),
                   MIN(f_min) OVER (), MAX(f_max) OVER ()
            FROM r7_win_global_pos_first
            ORDER BY id
            """,
        ),
        (
            "win_hash_global_over_neg_first",
            """
            SELECT id,
                   MIN(d_min) OVER (), MAX(d_max) OVER (),
                   MIN(f_min) OVER (), MAX(f_max) OVER (),
                   MIN(d_all_neg) OVER (), MAX(d_all_neg) OVER (),
                   MIN(f_all_neg) OVER (), MAX(f_all_neg) OVER ()
            FROM r7_win_global_neg_first
            ORDER BY id
            """,
        ),
        (
            "win_hash_partition_large_6000rows",
            """
            SELECT id,
                   MIN(d) OVER (PARTITION BY pat),
                   MAX(d) OVER (PARTITION BY pat),
                   MIN(f) OVER (PARTITION BY pat),
                   MAX(f) OVER (PARTITION BY pat)
            FROM r7_win_hash_large
            ORDER BY id
            LIMIT 48
            """,
        ),
    ]
    expected = _run_parity_matrix(db_path, queries, monkeypatch, require_native=True)

    # Explicit sanity check on oracle first-seen sign semantics (verifies DB wasn't collapsed!).
    full_rows = expected["win_full_partition_and_running_ties_260rows"]
    assert math.copysign(1.0, full_rows[0][1]) > 0.0      # pat=0 [+0.0, -0.0, ...] -> MIN=+0.0
    assert math.copysign(1.0, full_rows[260][1]) < 0.0    # pat=1 [-0.0, +0.0, ...] -> MIN=-0.0
    assert math.copysign(1.0, full_rows[520][1]) < 0.0    # pat=2 all -0.0          -> MIN=-0.0
    assert math.copysign(1.0, full_rows[1040][2]) > 0.0   # pat=4 [-1, +0.0, -0.0]  -> MAX=+0.0
    assert math.copysign(1.0, full_rows[1300][1]) < 0.0   # pat=5 [+1, -0.0, +0.0]  -> MIN=-0.0
    pos_first_row0 = expected["win_hash_global_over_pos_first"][0]
    assert math.copysign(1.0, pos_first_row0[1]) > 0.0
    assert math.copysign(1.0, pos_first_row0[2]) > 0.0
    neg_first_row0 = expected["win_hash_global_over_neg_first"][0]
    assert math.copysign(1.0, neg_first_row0[1]) < 0.0
    assert math.copysign(1.0, neg_first_row0[2]) < 0.0
    hash_rows = expected["win_hash_partition_large_6000rows"]
    assert math.copysign(1.0, hash_rows[0][1]) > 0.0      # pat=0 -> +0.0
    assert math.copysign(1.0, hash_rows[1][1]) < 0.0      # pat=1 -> -0.0
    assert math.copysign(1.0, hash_rows[2][1]) < 0.0      # pat=2 -> -0.0

    # Large sliding windows (>64 rows -> GPU RMQ & General SegmentTree):
    # Match DuckDB 1.3.0 WindowSegmentTree (TREE_FANOUT = 16, EvaluateUpperLevels
    # before EvaluateLeaves) bit-for-bit on EVERY SINGLE ROW in BOTH modes!
    sliding_queries = [
        (
            "rmq_sliding_rows_100",
            """
            SELECT id,
                   MIN(d) OVER (PARTITION BY pat ORDER BY seq ROWS BETWEEN 100 PRECEDING AND 100 FOLLOWING),
                   MAX(d) OVER (PARTITION BY pat ORDER BY seq ROWS BETWEEN 100 PRECEDING AND 100 FOLLOWING),
                   MIN(f) OVER (PARTITION BY pat ORDER BY seq ROWS BETWEEN 100 PRECEDING AND 100 FOLLOWING),
                   MAX(f) OVER (PARTITION BY pat ORDER BY seq ROWS BETWEEN 100 PRECEDING AND 100 FOLLOWING)
            FROM r7_win_ties
            ORDER BY id
            """,
        ),
        (
            "segtree_sliding_range_80",
            """
            SELECT id,
                   MIN(d) OVER (PARTITION BY pat ORDER BY seq RANGE BETWEEN 80 PRECEDING AND 80 FOLLOWING),
                   MAX(d) OVER (PARTITION BY pat ORDER BY seq RANGE BETWEEN 80 PRECEDING AND 80 FOLLOWING),
                   MIN(f) OVER (PARTITION BY pat ORDER BY seq RANGE BETWEEN 80 PRECEDING AND 80 FOLLOWING),
                   MAX(f) OVER (PARTITION BY pat ORDER BY seq RANGE BETWEEN 80 PRECEDING AND 80 FOLLOWING)
            FROM r7_win_ties
            ORDER BY id
            """,
        ),
    ]
    oracle = duckdb.connect(str(db_path), read_only=True, config={"threads": "2"})
    try:
        base_rows = oracle.execute("SELECT id, pat, seq, d, f FROM r7_win_ties ORDER BY id").fetchall()
        cpu_sliding = {lbl: oracle.execute(sql).fetchall() for lbl, sql in sliding_queries}
    finally:
        oracle.close()

    # Sanity check: pat=4 ([-1.0, +0.0, -0.0, ...]) at seq=101 (frame [1..201]) visits
    # internal 16-blocks [16..192) (-0.0) before left leaf fringe [1..16) (+0.0) in DuckDB 1.3.0.
    pat4_s101 = cpu_sliding["rmq_sliding_rows_100"][4 * 260 + 101]
    assert pat4_s101[2] == 0.0 and math.copysign(1.0, pat4_s101[2]) < 0.0
    assert pat4_s101[4] == 0.0 and math.copysign(1.0, pat4_s101[4]) < 0.0

    for disable_spec in ("0", "1"):
        if disable_spec == "1":
            monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", "1")
        else:
            monkeypatch.delenv("TENZZA_DISABLE_SPECIALIZATIONS", raising=False)
        gcon = tenzza.connect(
            str(db_path), mode="gpu", device=_GPU_DEVICE, read_only=True, require_native=True
        )
        try:
            for lbl, sql in sliding_queries:
                actual = gcon.execute(sql).fetchall()
                st = tenzza.status(gcon)
                assert st["selected_engine"] == "tenzza" and int(st["cpu_fallback_executions"]) == 0
                assert len(actual) == len(base_rows) == len(cpu_sliding[lbl])
                for r_i, (act_row, cpu_row, (_, pat, seq, _, _)) in enumerate(
                    zip(actual, cpu_sliding[lbl], base_rows)
                ):
                    assert act_row[0] == cpu_row[0]
                    for c_idx in range(4):
                        av = act_row[c_idx + 1]
                        cv = cpu_row[c_idx + 1]
                        assert _values_equal_bit_exact_zero(av, cv), (
                            f"{lbl}[{disable_spec}] row {r_i} (pat={pat},seq={seq}) col {c_idx+1}: "
                            f"actual={_fmt_val(av)} != cpu={_fmt_val(cv)}"
                        )
        finally:
            gcon.close()


def test_r7_rank3_entropy_and_sum_avg_distinct_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "r7_rank3.duckdb"
    _build_r7_db(db_path)

    queries = [
        (
            "entropy_sum_avg_distinct_small_ungrouped",
            """
            SELECT ENTROPY(d_mix), ENTROPY(d_mix2), ENTROPY(d_neg0),
                   ENTROPY(f_mix), ENTROPY(f_mix2), ENTROPY(f_neg0),
                   SUM(DISTINCT d_neg0), AVG(DISTINCT d_neg0),
                   SUM(DISTINCT d_mix), AVG(DISTINCT d_mix),
                   SUM(DISTINCT d_mix2), AVG(DISTINCT d_mix2),
                   SUM(DISTINCT f_neg0), AVG(DISTINCT f_neg0),
                   SUM(DISTINCT f_mix2), AVG(DISTINCT f_mix2)
            FROM r7_ent_small
            WHERE grp < 99
            """,
        ),
        (
            "entropy_sum_avg_distinct_small_grouped",
            """
            SELECT grp,
                   ENTROPY(d_mix), ENTROPY(d_mix2), ENTROPY(f_mix),
                   SUM(DISTINCT d_neg0), AVG(DISTINCT d_neg0),
                   SUM(DISTINCT d_mix2), AVG(DISTINCT d_mix2),
                   SUM(DISTINCT f_neg0), AVG(DISTINCT f_mix2)
            FROM r7_ent_small
            GROUP BY grp
            ORDER BY grp
            """,
        ),
        (
            "entropy_sum_avg_distinct_large_ungrouped",
            """
            SELECT ENTROPY(d_mix), ENTROPY(d_mix2), ENTROPY(f_mix),
                   SUM(DISTINCT d_neg0), AVG(DISTINCT d_neg0),
                   SUM(DISTINCT d_mix2), AVG(DISTINCT d_mix2),
                   SUM(DISTINCT f_neg0), AVG(DISTINCT f_mix2)
            FROM r7_ent_large
            WHERE grp < 99
            """,
        ),
        (
            "entropy_sum_avg_distinct_large_grouped",
            """
            SELECT grp,
                   ENTROPY(d_mix), ENTROPY(d_mix2), ENTROPY(f_mix),
                   SUM(DISTINCT d_neg0), AVG(DISTINCT d_neg0),
                   SUM(DISTINCT d_mix2), AVG(DISTINCT d_mix2),
                   SUM(DISTINCT f_neg0), AVG(DISTINCT f_mix2)
            FROM r7_ent_large
            GROUP BY grp
            ORDER BY grp
            """,
        ),
    ]
    expected = _run_parity_matrix(db_path, queries, monkeypatch, require_native=True)
    row = expected["entropy_sum_avg_distinct_small_ungrouped"][0]
    assert row[0] == 0.0 and math.copysign(1.0, row[0]) > 0.0
    assert math.isclose(row[11], 1.0, rel_tol=1e-9)


def test_r7_rank4_to_rank7_topk_aot_multiquantile_and_join_agg(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "r7_rank4_7.duckdb"
    _build_r7_db(db_path)

    queries = [
        # Rank 4: A7 Top-K ORDER BY MIN/MAX with -0.0 / +0.0 ties deferring to secondary key k
        (
            "topk_order_by_min_f64_tiebreak_asc",
            """
            SELECT k, MIN(d_asc) AS md
            FROM r7_topk_ties
            GROUP BY k
            ORDER BY md ASC, k ASC
            LIMIT 5
            """,
        ),
        (
            "topk_order_by_max_f64_tiebreak_desc",
            """
            SELECT k, MAX(d_desc) AS md
            FROM r7_topk_ties
            GROUP BY k
            ORDER BY md DESC, k ASC
            LIMIT 5
            """,
        ),
        (
            "topk_order_by_min_f32_tiebreak_asc_offset",
            """
            SELECT k, MIN(f_asc) AS mf
            FROM r7_topk_ties
            GROUP BY k
            ORDER BY mf ASC, k ASC
            LIMIT 5 OFFSET 2
            """,
        ),
        (
            "topk_order_by_max_f32_tiebreak_k_desc",
            """
            SELECT k, MAX(f_desc) AS mf
            FROM r7_topk_ties
            GROUP BY k
            ORDER BY mf DESC, k DESC
            LIMIT 5
            """,
        ),
        # Rank 5: AOT lift ABS(-0.0), ABS(-0.0::FLOAT), and -0.0::FLOAT constant loading
        (
            "aot_lift_abs_and_f32_neg0_constants",
            """
            SELECT id,
                   ABS(d_neg0),
                   ABS(f_neg0),
                   ABS(-0.0::DOUBLE),
                   ABS(-0.0::FLOAT),
                   COALESCE(f_nullable, -0.0::FLOAT),
                   CASE WHEN flag THEN -0.0::FLOAT ELSE f_one END,
                   f_one * (-0.0::FLOAT),
                   (-0.0::FLOAT) + (-0.0::FLOAT)
            FROM r7_aot_lift
            ORDER BY id
            LIMIT 32
            """,
        ),
        # Rank 6: Multi-point QUANTILE_CONT on FLOAT and DOUBLE
        (
            "multi_point_quantile_cont_grouped_f32_f64",
            """
            SELECT grp,
                   QUANTILE_CONT(d, [0.0, 0.25, 0.5, 0.75, 1.0]),
                   QUANTILE_CONT(f, [0.0, 0.25, 0.5, 0.75, 1.0])
            FROM r7_multi_q
            GROUP BY grp
            ORDER BY grp
            """,
        ),
        (
            "multi_point_quantile_cont_ungrouped_all_neg0_f32_f64",
            """
            SELECT QUANTILE_CONT(d, [0.0, 0.25, 0.5, 0.75, 1.0]),
                   QUANTILE_CONT(f, [0.0, 0.25, 0.5, 0.75, 1.0])
            FROM r7_multi_q
            WHERE grp = 0
            """,
        ),
        # Rank 7: Zero-mat join->agg SUM/AVG on DOUBLE and FLOAT
        (
            "join_agg_sum_avg_neg0_grouped",
            """
            SELECT b.grp,
                   SUM(p.pd_neg0), AVG(p.pd_neg0),
                   SUM(p.pd_mix), AVG(p.pd_mix),
                   SUM(b.bd_neg0), AVG(b.bd_neg0),
                   SUM(p.pf_neg0), AVG(p.pf_neg0),
                   SUM(p.pf_mix), AVG(p.pf_mix),
                   SUM(b.bf_neg0), AVG(b.bf_neg0)
            FROM r7_j_probe p
            JOIN r7_j_build b ON p.k = b.k
            GROUP BY b.grp
            ORDER BY b.grp
            """,
        ),
        (
            "join_agg_sum_avg_neg0_ungrouped",
            """
            SELECT SUM(p.pd_neg0), AVG(p.pd_neg0),
                   SUM(b.bd_neg0), AVG(b.bd_neg0),
                   SUM(p.pf_neg0), AVG(p.pf_neg0),
                   SUM(b.bf_neg0), AVG(b.bf_neg0)
            FROM r7_j_probe p
            JOIN r7_j_build b ON p.k = b.k
            """,
        ),
    ]
    expected = _run_parity_matrix(db_path, queries, monkeypatch, require_native=True)

    # Confirm Top-K tie-breaking selects [0, 1, 2, 3, 4] with genuine alternating +0.0 / -0.0!
    min_rows = expected["topk_order_by_min_f64_tiebreak_asc"]
    max_rows = expected["topk_order_by_max_f64_tiebreak_desc"]
    assert [r[0] for r in min_rows] == [0, 1, 2, 3, 4]
    assert [math.copysign(1.0, r[1]) for r in min_rows] == [1.0, -1.0, 1.0, -1.0, 1.0]
    assert [r[0] for r in max_rows] == [0, 1, 2, 3, 4]
    assert [math.copysign(1.0, r[1]) for r in max_rows] == [1.0, -1.0, 1.0, -1.0, 1.0]

    # Confirm multi-point QUANTILE_CONT FLOAT vs DOUBLE signed-zero behavior on oracle.
    mq_u = expected["multi_point_quantile_cont_ungrouped_all_neg0_f32_f64"][0]
    assert [math.copysign(1.0, x) for x in mq_u[0]] == [-1.0, -1.0, -1.0, -1.0, -1.0]
    assert [math.copysign(1.0, x) for x in mq_u[1]] == [-1.0, 1.0, 1.0, 1.0, -1.0]


def _build_r8_db(db_path: Path) -> None:
    con = duckdb.connect(str(db_path), config={"threads": "2"})
    try:
        con.execute("PRAGMA force_compression = 'uncompressed';")
        con.execute(
            """
            -- R8 Rank 1: 320 rows/partition (>= 272 = 17*16) for DuckDB WindowSegmentTree
            -- fanout-16 traversal across sliding (21/31/201), running, suffix, EXCLUDE, FILTER, FULL.
            CREATE TABLE r8_win_320 AS
            SELECT
                (p * 320 + s)::INTEGER AS id,
                p::INTEGER AS pat,
                s::INTEGER AS seq,
                (s // 4)::INTEGER AS peer_ord,
                CASE
                    WHEN p = 0 THEN CASE WHEN s = 0 THEN CAST('0.0' AS DOUBLE) ELSE CAST('-0.0' AS DOUBLE) END
                    WHEN p = 1 THEN CASE WHEN s = 0 THEN CAST('-0.0' AS DOUBLE) ELSE CAST('0.0' AS DOUBLE) END
                    WHEN p = 2 THEN CASE WHEN s < 16 THEN CAST('0.0' AS DOUBLE) ELSE CAST('-0.0' AS DOUBLE) END
                    WHEN p = 3 THEN CASE WHEN s < 256 THEN CAST('0.0' AS DOUBLE) ELSE CAST('-0.0' AS DOUBLE) END
                    WHEN p = 4 THEN CASE WHEN s = 0 THEN (-1.0)::DOUBLE WHEN s = 1 THEN CAST('0.0' AS DOUBLE) ELSE CAST('-0.0' AS DOUBLE) END
                    ELSE CASE WHEN s = 0 THEN (1.0)::DOUBLE WHEN s = 1 THEN CAST('-0.0' AS DOUBLE) ELSE CAST('0.0' AS DOUBLE) END
                END AS d,
                CASE
                    WHEN p = 0 THEN CASE WHEN s = 0 THEN CAST('0.0' AS FLOAT) ELSE CAST('-0.0' AS FLOAT) END
                    WHEN p = 1 THEN CASE WHEN s = 0 THEN CAST('-0.0' AS FLOAT) ELSE CAST('0.0' AS FLOAT) END
                    WHEN p = 2 THEN CASE WHEN s < 16 THEN CAST('0.0' AS FLOAT) ELSE CAST('-0.0' AS FLOAT) END
                    WHEN p = 3 THEN CASE WHEN s < 256 THEN CAST('0.0' AS FLOAT) ELSE CAST('-0.0' AS FLOAT) END
                    WHEN p = 4 THEN CASE WHEN s = 0 THEN (-1.0)::FLOAT WHEN s = 1 THEN CAST('0.0' AS FLOAT) ELSE CAST('-0.0' AS FLOAT) END
                    ELSE CASE WHEN s = 0 THEN (1.0)::FLOAT WHEN s = 1 THEN CAST('-0.0' AS FLOAT) ELSE CAST('0.0' AS FLOAT) END
                END AS f
            FROM range(0, 6) tp(p), range(0, 320) ts(s);

            -- R8 Rank 2: Grouped, ungrouped, and join-agg MIN/MAX first-seen zero semantics.
            CREATE TABLE r8_agg_mm (
                id INTEGER NOT NULL,
                grp INTEGER NOT NULL,
                d DOUBLE,
                f FLOAT
            );
            INSERT INTO r8_agg_mm VALUES
                -- grp 0: [+0.0, -0.0] -> MIN=+0.0, MAX=+0.0
                (0, 0, CAST('0.0' AS DOUBLE), CAST('0.0' AS FLOAT)),
                (1, 0, CAST('-0.0' AS DOUBLE), CAST('-0.0' AS FLOAT)),
                -- grp 1: [-0.0, +0.0] -> MIN=-0.0, MAX=-0.0
                (2, 1, CAST('-0.0' AS DOUBLE), CAST('-0.0' AS FLOAT)),
                (3, 1, CAST('0.0' AS DOUBLE), CAST('0.0' AS FLOAT)),
                -- grp 2: all -0.0
                (4, 2, CAST('-0.0' AS DOUBLE), CAST('-0.0' AS FLOAT)),
                (5, 2, CAST('-0.0' AS DOUBLE), CAST('-0.0' AS FLOAT)),
                -- grp 3: all +0.0
                (6, 3, CAST('0.0' AS DOUBLE), CAST('0.0' AS FLOAT)),
                (7, 3, CAST('0.0' AS DOUBLE), CAST('0.0' AS FLOAT)),
                -- grp 4: [NULL, +0.0, -0.0]
                (8, 4, NULL::DOUBLE, NULL::FLOAT),
                (9, 4, CAST('0.0' AS DOUBLE), CAST('0.0' AS FLOAT)),
                (10, 4, CAST('-0.0' AS DOUBLE), CAST('-0.0' AS FLOAT)),
                -- grp 5: [NULL, -0.0, +0.0]
                (11, 5, NULL::DOUBLE, NULL::FLOAT),
                (12, 5, CAST('-0.0' AS DOUBLE), CAST('-0.0' AS FLOAT)),
                (13, 5, CAST('0.0' AS DOUBLE), CAST('0.0' AS FLOAT)),
                -- grp 6: [-2.0, +0.0, -0.0] -> MIN=-2.0, MAX=+0.0
                (14, 6, (-2.0)::DOUBLE, (-2.0)::FLOAT),
                (15, 6, CAST('0.0' AS DOUBLE), CAST('0.0' AS FLOAT)),
                (16, 6, CAST('-0.0' AS DOUBLE), CAST('-0.0' AS FLOAT)),
                -- grp 7: [+2.0, -0.0, +0.0] -> MIN=-0.0, MAX=+2.0
                (17, 7, (2.0)::DOUBLE, (2.0)::FLOAT),
                (18, 7, CAST('-0.0' AS DOUBLE), CAST('-0.0' AS FLOAT)),
                (19, 7, CAST('0.0' AS DOUBLE), CAST('0.0' AS FLOAT)),
                -- grp 8: all NULL
                (20, 8, NULL::DOUBLE, NULL::FLOAT),
                (21, 8, NULL::DOUBLE, NULL::FLOAT);

            CREATE TABLE r8_agg_mm_high AS
            SELECT
                i::INTEGER AS id,
                (i % 2000)::INTEGER AS grp,
                CASE
                    WHEN (i % 2000) = 1999 THEN (3.0)::DOUBLE
                    WHEN (i % 2000) % 2 = 0 THEN CASE WHEN i < 2000 THEN CAST('0.0' AS DOUBLE) ELSE CAST('-0.0' AS DOUBLE) END
                    ELSE CASE WHEN i < 2000 THEN CAST('-0.0' AS DOUBLE) ELSE CAST('0.0' AS DOUBLE) END
                END AS d,
                CASE
                    WHEN (i % 2000) = 1999 THEN (3.0)::FLOAT
                    WHEN (i % 2000) % 2 = 0 THEN CASE WHEN i < 2000 THEN CAST('0.0' AS FLOAT) ELSE CAST('-0.0' AS FLOAT) END
                    ELSE CASE WHEN i < 2000 THEN CAST('-0.0' AS FLOAT) ELSE CAST('0.0' AS FLOAT) END
                END AS f
            FROM range(0, 16000) t(i);

            CREATE TABLE r8_agg_u_pos AS
            SELECT
                i::INTEGER AS id,
                CASE WHEN i = 0 THEN CAST('0.0' AS DOUBLE) WHEN i = 511 THEN (1.0)::DOUBLE ELSE CAST('-0.0' AS DOUBLE) END AS d_min,
                CASE WHEN i = 0 THEN CAST('0.0' AS DOUBLE) WHEN i = 511 THEN (-1.0)::DOUBLE ELSE CAST('-0.0' AS DOUBLE) END AS d_max,
                CASE WHEN i = 0 THEN CAST('0.0' AS FLOAT) WHEN i = 511 THEN (1.0)::FLOAT ELSE CAST('-0.0' AS FLOAT) END AS f_min,
                CASE WHEN i = 0 THEN CAST('0.0' AS FLOAT) WHEN i = 511 THEN (-1.0)::FLOAT ELSE CAST('-0.0' AS FLOAT) END AS f_max
            FROM range(0, 512) t(i);

            CREATE TABLE r8_agg_u_neg AS
            SELECT
                i::INTEGER AS id,
                CASE WHEN i = 0 THEN CAST('-0.0' AS DOUBLE) WHEN i = 511 THEN (1.0)::DOUBLE ELSE CAST('0.0' AS DOUBLE) END AS d_min,
                CASE WHEN i = 0 THEN CAST('-0.0' AS DOUBLE) WHEN i = 511 THEN (-1.0)::DOUBLE ELSE CAST('0.0' AS DOUBLE) END AS d_max,
                CASE WHEN i = 0 THEN CAST('-0.0' AS FLOAT) WHEN i = 511 THEN (1.0)::FLOAT ELSE CAST('0.0' AS FLOAT) END AS f_min,
                CASE WHEN i = 0 THEN CAST('-0.0' AS FLOAT) WHEN i = 511 THEN (-1.0)::FLOAT ELSE CAST('0.0' AS FLOAT) END AS f_max
            FROM range(0, 512) t(i);

            CREATE TABLE r8_jm_build AS
            SELECT
                i::INTEGER AS k,
                (i % 8)::INTEGER AS grp,
                CASE
                    WHEN i = 63 THEN (2.0)::DOUBLE
                    WHEN (i % 8) % 2 = 0 THEN CASE WHEN i < 8 THEN CAST('0.0' AS DOUBLE) ELSE CAST('-0.0' AS DOUBLE) END
                    ELSE CASE WHEN i < 8 THEN CAST('-0.0' AS DOUBLE) ELSE CAST('0.0' AS DOUBLE) END
                END AS bd,
                CASE
                    WHEN i = 63 THEN (2.0)::FLOAT
                    WHEN (i % 8) % 2 = 0 THEN CASE WHEN i < 8 THEN CAST('0.0' AS FLOAT) ELSE CAST('-0.0' AS FLOAT) END
                    ELSE CASE WHEN i < 8 THEN CAST('-0.0' AS FLOAT) ELSE CAST('0.0' AS FLOAT) END
                END AS bf
            FROM range(0, 64) t(i);

            CREATE TABLE r8_jm_probe AS
            SELECT
                (i % 64)::INTEGER AS k,
                CASE
                    WHEN (i % 8) % 2 = 0 THEN CASE WHEN i < 64 THEN CAST('0.0' AS DOUBLE) ELSE CAST('-0.0' AS DOUBLE) END
                    ELSE CASE WHEN i < 64 THEN CAST('-0.0' AS DOUBLE) ELSE CAST('0.0' AS DOUBLE) END
                END AS pd,
                CASE
                    WHEN (i % 8) % 2 = 0 THEN CASE WHEN i < 64 THEN CAST('0.0' AS FLOAT) ELSE CAST('-0.0' AS FLOAT) END
                    ELSE CASE WHEN i < 64 THEN CAST('-0.0' AS FLOAT) ELSE CAST('0.0' AS FLOAT) END
                END AS pf
            FROM range(0, 512) t(i)
            UNION ALL
            SELECT 999::INTEGER, (1.0)::DOUBLE, (1.0)::FLOAT;

            -- R8 Rank 3: Scalar QUANTILE_DISC / QUANTILE_CONT / MEDIAN on mixed -0.0/+0.0.
            CREATE TABLE r8_q_mix (
                grp INTEGER NOT NULL,
                d DOUBLE,
                f FLOAT
            );
            INSERT INTO r8_q_mix VALUES
                -- grp 0: [+0.0, -0.0] -> QD(0.0)=+0.0, QD(0.5)=+0.0, QD(1.0)=-0.0
                (0, CAST('0.0' AS DOUBLE), CAST('0.0' AS FLOAT)),
                (0, CAST('-0.0' AS DOUBLE), CAST('-0.0' AS FLOAT)),
                -- grp 1: [-0.0, +0.0] -> QD(0.0)=-0.0, QD(0.5)=-0.0, QD(1.0)=+0.0
                (1, CAST('-0.0' AS DOUBLE), CAST('-0.0' AS FLOAT)),
                (1, CAST('0.0' AS DOUBLE), CAST('0.0' AS FLOAT)),
                -- grp 2: [-0.0, +0.0, -0.0] -> MEDIAN=+0.0
                (2, CAST('-0.0' AS DOUBLE), CAST('-0.0' AS FLOAT)),
                (2, CAST('0.0' AS DOUBLE), CAST('0.0' AS FLOAT)),
                (2, CAST('-0.0' AS DOUBLE), CAST('-0.0' AS FLOAT)),
                -- grp 3: [+0.0, -0.0, +0.0] -> MEDIAN=-0.0
                (3, CAST('0.0' AS DOUBLE), CAST('0.0' AS FLOAT)),
                (3, CAST('-0.0' AS DOUBLE), CAST('-0.0' AS FLOAT)),
                (3, CAST('0.0' AS DOUBLE), CAST('0.0' AS FLOAT)),
                -- grp 4: [-0.0, -0.0] -> DOUBLE MEDIAN=-0.0, FLOAT MEDIAN=+0.0f
                (4, CAST('-0.0' AS DOUBLE), CAST('-0.0' AS FLOAT)),
                (4, CAST('-0.0' AS DOUBLE), CAST('-0.0' AS FLOAT)),
                -- grp 5: [-1.0, -0.0, -0.0, +1.0] (interior -0.0 pair, non-zero bounds)
                (5, (-1.0)::DOUBLE, (-1.0)::FLOAT),
                (5, CAST('-0.0' AS DOUBLE), CAST('-0.0' AS FLOAT)),
                (5, CAST('-0.0' AS DOUBLE), CAST('-0.0' AS FLOAT)),
                (5, (1.0)::DOUBLE, (1.0)::FLOAT),
                -- grp 6: [-2.0, -1.0, -0.0, +1.0, +2.0] (odd n=5 with exact -0.0 median)
                (6, (-2.0)::DOUBLE, (-2.0)::FLOAT),
                (6, (-1.0)::DOUBLE, (-1.0)::FLOAT),
                (6, CAST('-0.0' AS DOUBLE), CAST('-0.0' AS FLOAT)),
                (6, (1.0)::DOUBLE, (1.0)::FLOAT),
                (6, (2.0)::DOUBLE, (2.0)::FLOAT),
                -- grp 7: NULLs + mixed zeros
                (7, NULL::DOUBLE, NULL::FLOAT),
                (7, CAST('0.0' AS DOUBLE), CAST('0.0' AS FLOAT)),
                (7, NULL::DOUBLE, NULL::FLOAT),
                (7, CAST('-0.0' AS DOUBLE), CAST('-0.0' AS FLOAT)),
                -- grp 8: all NULL
                (8, NULL::DOUBLE, NULL::FLOAT),
                (8, NULL::DOUBLE, NULL::FLOAT);

            -- R8 Rank 4: Deterministic first-seen representative row on float GROUP BY / DISTINCT.
            CREATE TABLE r8_gk_pos_first AS
            SELECT
                i::INTEGER AS id,
                (i % 4)::INTEGER AS k2,
                CASE WHEN i = 499 THEN (1.0)::DOUBLE WHEN i < 4 THEN CAST('0.0' AS DOUBLE) ELSE CAST('-0.0' AS DOUBLE) END AS d,
                CASE WHEN i = 499 THEN (1.0)::FLOAT WHEN i < 4 THEN CAST('0.0' AS FLOAT) ELSE CAST('-0.0' AS FLOAT) END AS f,
                (i % 7)::DOUBLE AS v
            FROM range(0, 500) t(i);

            CREATE TABLE r8_gk_neg_first AS
            SELECT
                i::INTEGER AS id,
                (i % 4)::INTEGER AS k2,
                CASE WHEN i = 499 THEN (1.0)::DOUBLE WHEN i < 4 THEN CAST('-0.0' AS DOUBLE) ELSE CAST('0.0' AS DOUBLE) END AS d,
                CASE WHEN i = 499 THEN (1.0)::FLOAT WHEN i < 4 THEN CAST('-0.0' AS FLOAT) ELSE CAST('0.0' AS FLOAT) END AS f,
                (i % 7)::DOUBLE AS v
            FROM range(0, 500) t(i);

            CREATE TABLE r8_gk_large AS
            SELECT
                i::INTEGER AS id,
                (i % 500)::INTEGER AS k2,
                CASE
                    WHEN (i % 500) = 499 THEN (1.0)::DOUBLE
                    WHEN (i % 500) % 2 = 0 THEN CASE WHEN i < 500 THEN CAST('0.0' AS DOUBLE) ELSE CAST('-0.0' AS DOUBLE) END
                    ELSE CASE WHEN i < 500 THEN CAST('-0.0' AS DOUBLE) ELSE CAST('0.0' AS DOUBLE) END
                END AS d,
                CASE
                    WHEN (i % 500) = 499 THEN (1.0)::FLOAT
                    WHEN (i % 500) % 2 = 0 THEN CASE WHEN i < 500 THEN CAST('0.0' AS FLOAT) ELSE CAST('-0.0' AS FLOAT) END
                    ELSE CASE WHEN i < 500 THEN CAST('-0.0' AS FLOAT) ELSE CAST('0.0' AS FLOAT) END
                END AS f
            FROM range(0, 20000) t(i);
            CHECKPOINT;
            """
        )
    finally:
        con.close()


def test_r8_rank1_window_fanout16_minmax_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "r8_rank1.duckdb"
    _build_r8_db(db_path)

    queries = [
        (
            "sliding_w21_and_w31_small_fixed",
            """
            SELECT id,
                   MIN(d) OVER (PARTITION BY pat ORDER BY seq ROWS BETWEEN 10 PRECEDING AND 10 FOLLOWING),
                   MAX(d) OVER (PARTITION BY pat ORDER BY seq ROWS BETWEEN 10 PRECEDING AND 10 FOLLOWING),
                   MIN(f) OVER (PARTITION BY pat ORDER BY seq ROWS BETWEEN 10 PRECEDING AND 10 FOLLOWING),
                   MAX(f) OVER (PARTITION BY pat ORDER BY seq ROWS BETWEEN 10 PRECEDING AND 10 FOLLOWING),
                   MIN(d) OVER (PARTITION BY pat ORDER BY seq ROWS BETWEEN 15 PRECEDING AND 15 FOLLOWING),
                   MAX(d) OVER (PARTITION BY pat ORDER BY seq ROWS BETWEEN 15 PRECEDING AND 15 FOLLOWING),
                   MIN(f) OVER (PARTITION BY pat ORDER BY seq ROWS BETWEEN 15 PRECEDING AND 15 FOLLOWING),
                   MAX(f) OVER (PARTITION BY pat ORDER BY seq ROWS BETWEEN 15 PRECEDING AND 15 FOLLOWING)
            FROM r8_win_320
            ORDER BY id
            """,
        ),
        (
            "sliding_w201_rmq",
            """
            SELECT id,
                   MIN(d) OVER (PARTITION BY pat ORDER BY seq ROWS BETWEEN 100 PRECEDING AND 100 FOLLOWING),
                   MAX(d) OVER (PARTITION BY pat ORDER BY seq ROWS BETWEEN 100 PRECEDING AND 100 FOLLOWING),
                   MIN(f) OVER (PARTITION BY pat ORDER BY seq ROWS BETWEEN 100 PRECEDING AND 100 FOLLOWING),
                   MAX(f) OVER (PARTITION BY pat ORDER BY seq ROWS BETWEEN 100 PRECEDING AND 100 FOLLOWING)
            FROM r8_win_320
            ORDER BY id
            """,
        ),
        (
            "running_320_rows_and_range",
            """
            SELECT id,
                   MIN(d) OVER (PARTITION BY pat ORDER BY seq ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW),
                   MAX(d) OVER (PARTITION BY pat ORDER BY seq ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW),
                   MIN(f) OVER (PARTITION BY pat ORDER BY seq ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW),
                   MAX(f) OVER (PARTITION BY pat ORDER BY seq ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW),
                   MIN(d) OVER (PARTITION BY pat ORDER BY peer_ord RANGE BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW),
                   MAX(d) OVER (PARTITION BY pat ORDER BY peer_ord RANGE BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW),
                   MIN(f) OVER (PARTITION BY pat ORDER BY peer_ord RANGE BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW),
                   MAX(f) OVER (PARTITION BY pat ORDER BY peer_ord RANGE BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW)
            FROM r8_win_320
            ORDER BY id
            """,
        ),
        (
            "suffix_320_rows_and_range",
            """
            SELECT id,
                   MIN(d) OVER (PARTITION BY pat ORDER BY seq ROWS BETWEEN CURRENT ROW AND UNBOUNDED FOLLOWING),
                   MAX(d) OVER (PARTITION BY pat ORDER BY seq ROWS BETWEEN CURRENT ROW AND UNBOUNDED FOLLOWING),
                   MIN(f) OVER (PARTITION BY pat ORDER BY seq ROWS BETWEEN CURRENT ROW AND UNBOUNDED FOLLOWING),
                   MAX(f) OVER (PARTITION BY pat ORDER BY seq ROWS BETWEEN CURRENT ROW AND UNBOUNDED FOLLOWING),
                   MIN(d) OVER (PARTITION BY pat ORDER BY peer_ord RANGE BETWEEN CURRENT ROW AND UNBOUNDED FOLLOWING),
                   MAX(d) OVER (PARTITION BY pat ORDER BY peer_ord RANGE BETWEEN CURRENT ROW AND UNBOUNDED FOLLOWING),
                   MIN(f) OVER (PARTITION BY pat ORDER BY peer_ord RANGE BETWEEN CURRENT ROW AND UNBOUNDED FOLLOWING),
                   MAX(f) OVER (PARTITION BY pat ORDER BY peer_ord RANGE BETWEEN CURRENT ROW AND UNBOUNDED FOLLOWING)
            FROM r8_win_320
            ORDER BY id
            """,
        ),
        (
            "exclude_current_group_ties_and_filter",
            """
            SELECT id,
                   MIN(d) OVER (PARTITION BY pat ORDER BY peer_ord RANGE BETWEEN 10 PRECEDING AND 10 FOLLOWING EXCLUDE CURRENT ROW),
                   MAX(d) OVER (PARTITION BY pat ORDER BY peer_ord RANGE BETWEEN 10 PRECEDING AND 10 FOLLOWING EXCLUDE CURRENT ROW),
                   MIN(f) OVER (PARTITION BY pat ORDER BY peer_ord GROUPS BETWEEN 5 PRECEDING AND 5 FOLLOWING EXCLUDE GROUP),
                   MAX(f) OVER (PARTITION BY pat ORDER BY peer_ord GROUPS BETWEEN 5 PRECEDING AND 5 FOLLOWING EXCLUDE GROUP),
                   MIN(d) OVER (PARTITION BY pat ORDER BY peer_ord GROUPS BETWEEN 5 PRECEDING AND 5 FOLLOWING EXCLUDE TIES),
                   MAX(f) OVER (PARTITION BY pat ORDER BY peer_ord GROUPS BETWEEN 5 PRECEDING AND 5 FOLLOWING EXCLUDE TIES),
                   MIN(d) OVER (PARTITION BY pat ORDER BY peer_ord ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING EXCLUDE TIES),
                   MIN(d) FILTER (WHERE seq % 7 <> 0) OVER (PARTITION BY pat ORDER BY seq ROWS BETWEEN 20 PRECEDING AND 20 FOLLOWING),
                   MAX(f) FILTER (WHERE seq % 7 <> 0) OVER (PARTITION BY pat ORDER BY seq ROWS BETWEEN 20 PRECEDING AND 20 FOLLOWING)
            FROM r8_win_320
            ORDER BY id
            """,
        ),
        (
            "full_partition_ltr_320",
            """
            SELECT id,
                   MIN(d) OVER (PARTITION BY pat ORDER BY seq ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING),
                   MAX(d) OVER (PARTITION BY pat ORDER BY seq ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING),
                   MIN(f) OVER (PARTITION BY pat ORDER BY seq ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING),
                   MAX(f) OVER (PARTITION BY pat ORDER BY seq ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING)
            FROM r8_win_320
            ORDER BY id
            """,
        ),
    ]
    expected = _run_parity_matrix(db_path, queries, monkeypatch, require_native=True)

    # Verify the exact 272-row (17 * 16) running-frame transition on pat=3 ([+0.0]*256 + [-0.0]*64):
    # At seq=270 (frame [0..271)), level-2 [0..256) visits before leaf [256..271) -> +0.0.
    # At seq=271 (frame [0..272)), level-1 [256..272) visits before level-2 [0..256) -> -0.0.
    # Full partition without EXCLUDE stays strict LTR (+0.0) across all 320 rows.
    run_rows = expected["running_320_rows_and_range"]
    assert math.copysign(1.0, run_rows[3 * 320 + 270][1]) > 0.0
    assert math.copysign(1.0, run_rows[3 * 320 + 271][1]) < 0.0
    assert math.copysign(1.0, run_rows[3 * 320 + 271][3]) < 0.0
    full_rows = expected["full_partition_ltr_320"]
    assert math.copysign(1.0, full_rows[3 * 320 + 271][1]) > 0.0
    assert math.copysign(1.0, full_rows[3 * 320 + 271][3]) > 0.0


def test_r8_rank2_agg_and_join_minmax_first_seen_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "r8_rank2.duckdb"
    _build_r8_db(db_path)

    queries = [
        (
            "agg_minmax_grouped_small_all_patterns",
            """
            SELECT grp, MIN(d), MAX(d), MIN(f), MAX(f), COUNT(d)
            FROM r8_agg_mm
            GROUP BY grp
            ORDER BY grp
            """,
        ),
        (
            "agg_minmax_grouped_high_cardinality",
            """
            SELECT grp, MIN(d), MAX(d), MIN(f), MAX(f)
            FROM r8_agg_mm_high
            GROUP BY grp
            ORDER BY grp
            LIMIT 64
            """,
        ),
        (
            "agg_minmax_ungrouped_pos_first",
            """
            SELECT MIN(d_min), MAX(d_max), MIN(f_min), MAX(f_max)
            FROM r8_agg_u_pos
            """,
        ),
        (
            "agg_minmax_ungrouped_neg_first",
            """
            SELECT MIN(d_min), MAX(d_max), MIN(f_min), MAX(f_max)
            FROM r8_agg_u_neg
            """,
        ),
        (
            "join_agg_minmax_grouped_8aggs",
            """
            SELECT b.grp,
                   MIN(p.pd), MAX(p.pd), MIN(p.pf), MAX(p.pf),
                   MIN(b.bd), MAX(b.bd), MIN(b.bf), MAX(b.bf)
            FROM r8_jm_probe p
            JOIN r8_jm_build b ON p.k = b.k
            GROUP BY b.grp
            ORDER BY b.grp
            """,
        ),
        (
            "join_agg_minmax_grouped_fast_2aggs",
            """
            SELECT b.grp, MIN(p.pd), MAX(p.pf)
            FROM r8_jm_probe p
            JOIN r8_jm_build b ON p.k = b.k
            GROUP BY b.grp
            ORDER BY b.grp
            """,
        ),
        (
            "join_agg_minmax_ungrouped_general_pos_first",
            """
            SELECT MIN(p.pd), MAX(p.pd), MIN(p.pf), MAX(p.pf),
                   MIN(b.bd), MAX(b.bd), MIN(b.bf), MAX(b.bf)
            FROM r8_jm_probe p
            JOIN r8_jm_build b ON p.k = b.k
            """,
        ),
        (
            "join_agg_minmax_ungrouped_general_neg_first",
            """
            SELECT MIN(p.pd), MAX(p.pd), MIN(p.pf), MAX(p.pf),
                   MIN(b.bd), MAX(b.bd), MIN(b.bf), MAX(b.bf)
            FROM r8_jm_probe p
            JOIN r8_jm_build b ON p.k = b.k
            WHERE p.k % 2 = 1
            """,
        ),
    ]
    expected = _run_parity_matrix(db_path, queries, monkeypatch, require_native=True)

    # Confirm DuckDB oracle preserves first-seen sign on mixed [+0.0, -0.0] vs [-0.0, +0.0].
    sm = expected["agg_minmax_grouped_small_all_patterns"]
    assert math.copysign(1.0, sm[0][1]) > 0.0 and math.copysign(1.0, sm[0][2]) > 0.0
    assert math.copysign(1.0, sm[1][1]) < 0.0 and math.copysign(1.0, sm[1][2]) < 0.0
    assert sm[8][1] is None and sm[8][2] is None and sm[8][5] == 0
    up = expected["agg_minmax_ungrouped_pos_first"][0]
    un = expected["agg_minmax_ungrouped_neg_first"][0]
    assert all(math.copysign(1.0, x) > 0.0 for x in up)
    assert all(math.copysign(1.0, x) < 0.0 for x in un)


def test_r8_rank3_scalar_quantile_and_median_signed_zero_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "r8_rank3.duckdb"
    _build_r8_db(db_path)

    queries = [
        (
            "scalar_quantile_disc_cont_median_grouped_f64",
            """
            SELECT grp,
                   QUANTILE_DISC(d, 0.0), QUANTILE_DISC(d, 0.5), QUANTILE_DISC(d, 1.0),
                   PERCENTILE_DISC(0.5) WITHIN GROUP (ORDER BY d DESC),
                   QUANTILE_CONT(d, 0.0), QUANTILE_CONT(d, 0.25), QUANTILE_CONT(d, 0.5),
                   QUANTILE_CONT(d, 0.75), QUANTILE_CONT(d, 1.0),
                   PERCENTILE_CONT(0.25) WITHIN GROUP (ORDER BY d DESC),
                   MEDIAN(d)
            FROM r8_q_mix
            GROUP BY grp
            ORDER BY grp
            """,
        ),
        (
            "scalar_quantile_disc_cont_median_grouped_f32",
            """
            SELECT grp,
                   QUANTILE_DISC(f, 0.0), QUANTILE_DISC(f, 0.5), QUANTILE_DISC(f, 1.0),
                   PERCENTILE_DISC(0.5) WITHIN GROUP (ORDER BY f DESC),
                   QUANTILE_CONT(f, 0.0), QUANTILE_CONT(f, 0.25), QUANTILE_CONT(f, 0.5),
                   QUANTILE_CONT(f, 0.75), QUANTILE_CONT(f, 1.0),
                   PERCENTILE_CONT(0.25) WITHIN GROUP (ORDER BY f DESC),
                   MEDIAN(f)
            FROM r8_q_mix
            GROUP BY grp
            ORDER BY grp
            """,
        ),
        (
            "scalar_quantile_ungrouped_pos_neg",
            """
            SELECT QUANTILE_DISC(d, 0.0), QUANTILE_DISC(d, 0.5), QUANTILE_DISC(d, 1.0),
                   QUANTILE_CONT(d, 0.0), QUANTILE_CONT(d, 0.5), QUANTILE_CONT(d, 1.0),
                   MEDIAN(d),
                   QUANTILE_DISC(f, 0.0), QUANTILE_DISC(f, 0.5), QUANTILE_DISC(f, 1.0),
                   QUANTILE_CONT(f, 0.0), QUANTILE_CONT(f, 0.5), QUANTILE_CONT(f, 1.0),
                   MEDIAN(f)
            FROM r8_q_mix
            WHERE grp = 0
            """,
        ),
        (
            "scalar_quantile_ungrouped_neg_pos_neg",
            """
            SELECT QUANTILE_DISC(d, 0.0), QUANTILE_DISC(d, 0.5), QUANTILE_DISC(d, 1.0),
                   MEDIAN(d),
                   QUANTILE_DISC(f, 0.0), QUANTILE_DISC(f, 0.5), QUANTILE_DISC(f, 1.0),
                   MEDIAN(f)
            FROM r8_q_mix
            WHERE grp = 2
            """,
        ),
        (
            "scalar_quantile_ungrouped_all_neg0_even",
            """
            SELECT QUANTILE_CONT(d, 0.5), MEDIAN(d), QUANTILE_CONT(f, 0.5), MEDIAN(f)
            FROM r8_q_mix
            WHERE grp = 4
            """,
        ),
    ]
    expected = _run_parity_matrix(db_path, queries, monkeypatch, require_native=True)

    # Confirm exact DuckDB 1.3.0 signed-zero quantile outcomes:
    # [+0.0, -0.0] -> QD(0.0)=+0.0, QD(0.5)=+0.0, QD(1.0)=-0.0
    u0 = expected["scalar_quantile_ungrouped_pos_neg"][0]
    assert math.copysign(1.0, u0[0]) > 0.0
    assert math.copysign(1.0, u0[1]) > 0.0
    assert math.copysign(1.0, u0[2]) < 0.0
    assert math.copysign(1.0, u0[7]) > 0.0
    assert math.copysign(1.0, u0[8]) > 0.0
    assert math.copysign(1.0, u0[9]) < 0.0
    # [-0.0, +0.0, -0.0] -> MEDIAN=+0.0
    u2 = expected["scalar_quantile_ungrouped_neg_pos_neg"][0]
    assert math.copysign(1.0, u2[0]) < 0.0
    assert math.copysign(1.0, u2[1]) > 0.0
    assert math.copysign(1.0, u2[2]) < 0.0
    assert math.copysign(1.0, u2[3]) > 0.0
    assert math.copysign(1.0, u2[7]) > 0.0


def test_r8_rank4_groupby_distinct_float_key_first_seen_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "r8_rank4.duckdb"
    _build_r8_db(db_path)

    queries = [
        (
            "groupby_f64_pos_first",
            "SELECT d, COUNT(*) FROM r8_gk_pos_first GROUP BY d ORDER BY d",
        ),
        (
            "groupby_f64_neg_first",
            "SELECT d, COUNT(*) FROM r8_gk_neg_first GROUP BY d ORDER BY d",
        ),
        (
            "groupby_f32_pos_first",
            "SELECT f, COUNT(*) FROM r8_gk_pos_first GROUP BY f ORDER BY f",
        ),
        (
            "groupby_f32_neg_first",
            "SELECT f, COUNT(*) FROM r8_gk_neg_first GROUP BY f ORDER BY f",
        ),
        (
            "distinct_f64_pos_and_neg_first",
            "SELECT DISTINCT d FROM r8_gk_pos_first ORDER BY d",
        ),
        (
            "distinct_f64_neg_first",
            "SELECT DISTINCT d FROM r8_gk_neg_first ORDER BY d",
        ),
        (
            "distinct_f32_pos_first",
            "SELECT DISTINCT f FROM r8_gk_pos_first ORDER BY f",
        ),
        (
            "distinct_f32_neg_first",
            "SELECT DISTINCT f FROM r8_gk_neg_first ORDER BY f",
        ),
        (
            "groupby_multikey_int_f64_and_f32_ext",
            """
            SELECT k2, d, f, COUNT(*), MEDIAN(v)
            FROM r8_gk_neg_first
            GROUP BY k2, d, f
            ORDER BY k2, d, f
            """,
        ),
        (
            "groupby_large_20k_int_f64_f32",
            """
            SELECT k2, d, f, COUNT(*)
            FROM r8_gk_large
            GROUP BY k2, d, f
            ORDER BY k2, d, f
            LIMIT 64
            """,
        ),
        (
            "distinct_large_20k_int_f64",
            """
            SELECT DISTINCT k2, d
            FROM r8_gk_large
            ORDER BY k2, d
            LIMIT 64
            """,
        ),
    ]
    expected = _run_parity_matrix(db_path, queries, monkeypatch, require_native=True)

    assert math.copysign(1.0, expected["groupby_f64_pos_first"][0][0]) > 0.0
    assert math.copysign(1.0, expected["groupby_f64_neg_first"][0][0]) < 0.0
    assert math.copysign(1.0, expected["groupby_f32_pos_first"][0][0]) > 0.0
    assert math.copysign(1.0, expected["groupby_f32_neg_first"][0][0]) < 0.0
    assert math.copysign(1.0, expected["distinct_f64_pos_and_neg_first"][0][0]) > 0.0
    assert math.copysign(1.0, expected["distinct_f64_neg_first"][0][0]) < 0.0
    lg = expected["groupby_large_20k_int_f64_f32"]
    assert math.copysign(1.0, lg[0][1]) > 0.0 and math.copysign(1.0, lg[0][2]) > 0.0
    assert math.copysign(1.0, lg[1][1]) < 0.0 and math.copysign(1.0, lg[1][2]) < 0.0


def test_float_quantile_selection_order(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A list advances one partitioned suffix, independent scalars start afresh."""
    path = tmp_path / "float_selection.duckdb"
    with duckdb.connect(str(path), config={"threads": 2}) as db:
        db.execute("PRAGMA force_compression=uncompressed")
        db.execute(
            """
            CREATE TABLE mixed AS
            SELECT i::INTEGER i,
                   CASE WHEN i = 100 THEN 1.0::DOUBLE
                        WHEN i % 2 = 0 THEN '-0.0'::DOUBLE ELSE 0::DOUBLE END d
            FROM range(101) t(i)
            """
        )
        db.execute(
            """
            CREATE TABLE varied AS
            SELECT i, g, d, d::FLOAT f FROM (
                SELECT i::INTEGER i, (i % 5)::INTEGER g,
                       CASE WHEN g = 4 OR i % 17 = 0 THEN NULL
                            WHEN g = 3 AND i % 23 = 0 THEN 'NaN'::DOUBLE
                            WHEN i % 11 = 0 THEN -2.0::DOUBLE
                            WHEN i % 7 = 0 THEN 5.0::DOUBLE
                            WHEN i % 3 = 0 THEN '-0.0'::DOUBLE ELSE 0::DOUBLE END d
                FROM range(4097) t(i)
            )
            """
        )
        db.execute("CREATE TABLE nan_tail(d DOUBLE)")
        db.execute("INSERT INTO nan_tail VALUES (2), ('NaN'), (1)")
        db.execute("CHECKPOINT")
    queries = [
        (
            "nan_tail",
            """
            SELECT QUANTILE_DISC(d, 0.0), MEDIAN(d), QUANTILE_DISC(d, 1.0),
                   QUANTILE_DISC(d, [0.0,0.5,1.0]), QUANTILE_CONT(d, [0.0,0.5,1.0])
            FROM nan_tail
            """,
        ),
        (
            "scalar_and_list",
            """
            SELECT COUNT(*) FILTER (WHERE SIGNBIT(d)),
                   QUANTILE_DISC(d, 0), QUANTILE_DISC(d, 0.5), MEDIAN(d),
                   QUANTILE_DISC(d, [0.0,0.25,0.5,0.75,1.0]),
                   QUANTILE_CONT(d, [0.75,0.0,0.125,0.5,0.75])
            FROM mixed
            """,
        ),
        (
            "multi_batch",
            """
            SELECT QUANTILE_DISC(d, [0.05,0.10,0.15,0.20,0.25,0.30,0.35,0.40,0.45,
                                     0.50,0.55,0.60,0.65,0.70,0.75,0.80,0.85]),
                   QUANTILE_DISC(d, [0.50000000000000000000,0.49999999999999999999]) FILTER (WHERE i < 9),
                   QUANTILE_DISC(d, [0.5,0.5]) FILTER (WHERE i < 9),
                   QUANTILE_CONT(d::FLOAT, [-0.85,-0.80,-0.75,-0.70,-0.65,-0.60,-0.55,
                                            -0.50,-0.45,-0.40,-0.35,-0.30,-0.25,-0.20,-0.15,-0.10,-0.05])
            FROM mixed
            """,
        ),
        (
            "sorted_float",
            """
            SELECT QUANTILE_CONT(f, [-0.75,-0.25,-0.5]),
                   QUANTILE_DISC(d, [-0.55,-0.25,-0.5,0.0])
            FROM varied WHERE d <> 0 AND g < 3
            """,
        ),
        (
            "grouped_scalar",
            """
            SELECT g, MEDIAN(d), QUANTILE_DISC(f, 0.45), QUANTILE_DISC(d, -0.5),
                   QUANTILE_CONT(d, 0.125) FILTER (WHERE i % 2 = 0),
                   QUANTILE_CONT(f, -0.625) FILTER (WHERE i % 3 <> 1)
            FROM varied GROUP BY g ORDER BY g
            """,
        ),
        (
            "grouped_list",
            """
            SELECT g, QUANTILE_DISC(d, [0.5,0.0,0.25,0.5]) FILTER (WHERE i % 2 = 0),
                   QUANTILE_CONT(d, [0.375,0.125,0.75,0.5]),
                   QUANTILE_CONT(f, [0.75,0.25,0.5]),
                   QUANTILE_DISC(f, [-0.55,-0.25,-0.5,0.0])
            FROM varied GROUP BY g ORDER BY g
            """,
        ),
    ]
    rows = _run_parity_matrix(path, queries, monkeypatch)
    assert rows["scalar_and_list"][0][0] == 50
    assert rows["grouped_scalar"][-1] == (4, None, None, None, None, None)
    assert rows["grouped_list"][-1] == (4, None, None, None, None)


def test_float_quantile_window_order(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Ordered frames use a value index. A constant partition uses the aggregate selector."""
    path = tmp_path / "window_order.duckdb"
    with duckdb.connect(str(path), config={"threads": 2}) as db:
        db.execute("PRAGMA force_compression=uncompressed")
        db.execute(
            """
            CREATE TABLE frames AS
            SELECT g::INTEGER g, i::INTEGER i, (i // 3)::INTEGER peer, d, d::FLOAT f FROM (
                SELECT g, i,
                       CASE WHEN g = 3 THEN NULL
                            WHEN i = 0 THEN 0::DOUBLE
                            WHEN i = 1 THEN '-0.0'::DOUBLE
                            WHEN i = 2 THEN 'Infinity'::DOUBLE
                            WHEN i = 3 THEN '-Infinity'::DOUBLE
                            WHEN i % 7 = 4 THEN 'NaN'::DOUBLE
                            WHEN i % 13 = 6 THEN NULL
                            WHEN (i+g) % 5 = 1 THEN -2::DOUBLE
                            WHEN (i+g) % 3 = 2 THEN '-0.0'::DOUBLE
                            ELSE 0::DOUBLE END d
                FROM range(4) a(g), range(21) b(i)
            ) ORDER BY g, i
            """
        )
        db.execute("CREATE TABLE peers (i INTEGER, x DOUBLE)")
        db.execute("INSERT INTO peers VALUES (1, 'NaN'), (2, 2), (3, 1)")
        db.execute("CHECKPOINT")

    queries = [
        (
            "all_peers",
            """
            SELECT i, MEDIAN(x) OVER (RANGE BETWEEN CURRENT ROW AND CURRENT ROW),
                   QUANTILE_DISC(x, [0.25,0.5,0.75]) OVER (RANGE BETWEEN CURRENT ROW AND UNBOUNDED FOLLOWING)
            FROM peers ORDER BY i
            """,
        ),
        (
            "argument_order",
            """
            SELECT i, MEDIAN(x ORDER BY i DESC) OVER w, QUANTILE_DISC(x, 0.5 ORDER BY i) OVER w
            FROM peers WINDOW w AS (ORDER BY i ROWS UNBOUNDED PRECEDING) ORDER BY i
            """,
        ),
        (
            "streaming",
            """
            SELECT i, MEDIAN(x) OVER w, QUANTILE_DISC(x, 0.5) OVER w, QUANTILE_CONT(x, [0.2,0.5]) OVER w
            FROM peers WINDOW w AS (ROWS UNBOUNDED PRECEDING) ORDER BY i
            """,
        ),
        (
            "prefix",
            """
            SELECT g, i, QUANTILE_DISC(d, 0.5) OVER w, MEDIAN(f) OVER w,
                   QUANTILE_CONT(d, 0.75) OVER w, QUANTILE_DISC(f, -0.25) OVER w
            FROM frames
            WINDOW w AS (PARTITION BY g ORDER BY i ROWS UNBOUNDED PRECEDING)
            ORDER BY g, i
            """,
        ),
        (
            "sliding",
            """
            SELECT g, i, MEDIAN(d) OVER w, QUANTILE_DISC(f, 0.45) FILTER (WHERE i%3 <> 0) OVER w,
                   QUANTILE_DISC(d, [-0.75,-0.25,-0.5]) OVER w
            FROM frames
            WINDOW w AS (PARTITION BY g ORDER BY i DESC ROWS BETWEEN 3 PRECEDING AND 2 FOLLOWING)
            ORDER BY g, i
            """,
        ),
        (
            "peers",
            """
            SELECT g, i, QUANTILE_CONT(f, [0.5,0.25,0.75]) OVER w, QUANTILE_DISC(d, 0.5) OVER w
            FROM frames
            WINDOW w AS (PARTITION BY g ORDER BY peer RANGE BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW)
            ORDER BY g, i
            """,
        ),
        (
            "constant",
            """
            SELECT g, i, MEDIAN(d) OVER w, QUANTILE_DISC(f, -0.25) FILTER (WHERE i%2=1) OVER w,
                   QUANTILE_DISC(d, [0.75,0.5,0.0]) OVER w
            FROM frames
            WINDOW w AS (PARTITION BY g ORDER BY i DESC
                         ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING)
            ORDER BY g, i
            """,
        ),
    ]
    expected = _run_parity_matrix(path, queries, monkeypatch)
    # At this rank the frame contains -Inf, +0, -0, +Inf in index order.
    assert math.copysign(1.0, expected["prefix"][3][2]) > 0.0
    assert expected["sliding"][-1][2:] == (None, None, None)


def test_streaming_float_quantile_state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """PhysicalStreamingWindow reuses its aggregate state after every finalize."""
    path = tmp_path / "running_rank.duckdb"
    with duckdb.connect(str(path), config={"threads": 2}) as db:
        db.execute("PRAGMA force_compression=uncompressed")
        db.execute(
            """
            CREATE TABLE running AS
            SELECT i::INTEGER i,
                   CASE WHEN i = 320 THEN 1.0::DOUBLE
                        WHEN i % 2 = 0 THEN '-0.0'::DOUBLE ELSE 0.0::DOUBLE END z,
                   CASE WHEN i = 0 THEN 2.0::DOUBLE
                        WHEN i = 1 THEN 1.0::DOUBLE
                        WHEN i = 2 THEN 'NaN'::DOUBLE
                        WHEN i = 3 THEN 2.0::DOUBLE
                        WHEN i % 11 = 0 THEN NULL
                        WHEN i % 3 = 0 THEN '-0.0'::DOUBLE ELSE (i%9-4)::DOUBLE END x,
                   CASE WHEN i < 5 OR i%17 = 0 THEN NULL ELSE ((i*53)%29-13)::DOUBLE END v
            FROM range(321) t(i) ORDER BY i
            """
        )
        db.execute("CHECKPOINT")
    queries = [
        (
            "mutating_prefix",
            """
            SELECT i, QUANTILE_DISC(z, 0.5) OVER w, MEDIAN(x) OVER w,
                   QUANTILE_CONT(z::FLOAT, -0.75) OVER w,
                   QUANTILE_DISC(z, [0.75,0.25,0.5,0.25]) OVER w
            FROM running WINDOW w AS (ROWS UNBOUNDED PRECEDING) ORDER BY i
            """,
        ),
        (
            "filtered_prefix",
            """
            SELECT i, MEDIAN(x) FILTER (WHERE i%3=1) OVER w,
                   QUANTILE_CONT(x, [-0.5,-0.25,-0.1]) FILTER (WHERE i%4>0) OVER w,
                   QUANTILE_DISC(z, 0.45) FILTER (WHERE i>70) OVER w
            FROM running WINDOW w AS (ROWS UNBOUNDED PRECEDING) ORDER BY i
            """,
        ),
        (
            "ordered_prefix",
            """
            SELECT i, QUANTILE_DISC(v, -0.55) OVER w, MEDIAN(v::FLOAT) OVER w,
                   QUANTILE_CONT(v, [0.5,0.0,0.125,1.0]) FILTER (WHERE i%4>0) OVER w,
                   QUANTILE_DISC(v, [0.4,0.5]) FILTER (WHERE i=90) OVER w,
                   MEDIAN(v) FILTER (WHERE i<2) OVER w
            FROM running WINDOW w AS (ROWS UNBOUNDED PRECEDING) ORDER BY i
            """,
        ),
    ]
    expected = _run_parity_matrix(path, queries, monkeypatch)
    assert expected["ordered_prefix"][0][1:] == (None, None, None, None, None)
    assert expected["filtered_prefix"][70][-1] is None
    assert expected["filtered_prefix"][71][-1] == 0.0
