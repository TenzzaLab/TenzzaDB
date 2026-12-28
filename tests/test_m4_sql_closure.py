# SPDX-License-Identifier: Apache-2.0
"""End-to-end GPU SQL closure tests for Milestone M4 Tier-1 General Operators.

Every positive test runs identically on:
  - GPU: ``tenzza.connect(":memory:", mode="gpu", device=device, require_native=True)``
         verifying ``selected_engine == 'tenzza'``, ``cpu_fallback_executions == 0``,
         and frozen 26-column ``tenzza_status()`` schema.
  - CPU Oracle: stock ``duckdb.connect(":memory:", config={"threads": "2"})``.

Covers all M4 SQL features:
  1. 2-Pass variable-length Unicode UPPER/LOWER (ß -> ẞ, ⱥ -> Ⱥ, İ -> i, K -> k, İ, Greek, NULLs).
  2. Unified NFA Regex: REGEXP_MATCHES, REGEXP_FULL_MATCH, REGEXP_EXTRACT(s, pat, 0..9),
     REGEXP_REPLACE(s, pat, '\\2-\\1', 'g'), flags 'i'/'m'/'s', lazy *?, {m,n}, \\b.
  3. 100% Standard SQL Window: bounded RANGE (INT/DOUBLE/DATE/TIMESTAMP), GROUPS,
     EXCLUDE {CURRENT ROW, GROUP, TIES}, IGNORE NULLS (LAG/LEAD/FIRST_VALUE/LAST_VALUE/NTH_VALUE),
     Window FILTER (WHERE ...), plus non-binary collation fail-closed check.
  4. STRING_AGG / ARRAY_AGG / LIST with ORDER BY, DISTINCT, FILTER, and mixed aggregates.
  5. Multi-point QUANTILE_CONT(x, [...]) / QUANTILE_DISC(x, [...]) & MODE(x).
  6. Sort-Merge Range Join (BETWEEN & pure inequality) and ASOF JOIN (INNER/LEFT/SEMI/ANTI).
  7. 50K:1 heavy-hitter skewed 1:N join parity.
  8. SET tenzza_disable_specializations = true + tenzza_last_profile_json() verification.
"""

from __future__ import annotations

import datetime
import json
import math
from pathlib import Path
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
from verification.core.oracle import TENZZA_STATUS_COLUMNS, read_status  # noqa: E402


def _require_gpu() -> str:
    assert "torch" not in sys.modules
    dev = detect_gpu_device()
    if dev is None:
        pytest.skip("M4 end-to-end GPU SQL closure tests require an available GPU")
    return dev


def _cell_equal(a: Any, b: Any, rel_tol: float = 1e-6, abs_tol: float = 1e-6) -> bool:
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if isinstance(a, datetime.time) or isinstance(b, datetime.time):
        return (
            isinstance(a, datetime.time)
            and isinstance(b, datetime.time)
            and a.isoformat() == b.isoformat()
            and a.utcoffset() == b.utcoffset()
        )
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_cell_equal(x, y, rel_tol, abs_tol) for x, y in zip(a, b))
    if isinstance(a, int) and isinstance(b, int):
        return a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        fa, fb = float(a), float(b)
        if math.isnan(fa) or math.isnan(fb):
            return math.isnan(fa) and math.isnan(fb)
        return math.isclose(fa, fb, rel_tol=rel_tol, abs_tol=abs_tol)
    return a == b


def _assert_parity(
    gpu_con: Any,
    cpu_con: duckdb.DuckDBPyConnection,
    sql: str,
    *,
    label: str,
    expected_variant_substr: str | None = None,
) -> dict[str, Any]:
    st_before = read_status(gpu_con)
    assert tuple(st_before.keys()) == TENZZA_STATUS_COLUMNS

    gpu_rows = gpu_con.execute(sql).fetchall()
    st_after = read_status(gpu_con)
    assert tuple(st_after.keys()) == TENZZA_STATUS_COLUMNS
    assert st_after["selected_engine"] == "tenzza", f"[{label}] status={st_after}"
    assert int(st_after["cpu_fallback_executions"]) == int(st_before["cpu_fallback_executions"]), (
        f"[{label}] unexpected CPU fallback: before={st_before['cpu_fallback_executions']} "
        f"after={st_after['cpu_fallback_executions']}"
    )
    if expected_variant_substr is not None:
        pvar = str(st_after.get("physical_variant", ""))
        assert expected_variant_substr in pvar, (
            f"[{label}] expected physical_variant containing {expected_variant_substr!r}, got {pvar!r}"
        )

    cpu_rows = cpu_con.execute(sql).fetchall()
    assert len(gpu_rows) == len(cpu_rows), (
        f"[{label}] row count mismatch: gpu={len(gpu_rows)} cpu={len(cpu_rows)}"
    )
    for ridx, (gr, cr) in enumerate(zip(gpu_rows, cpu_rows)):
        assert len(gr) == len(cr), f"[{label}] col count mismatch at row {ridx}"
        for cidx, (gv, cv) in enumerate(zip(gr, cr)):
            assert _cell_equal(gv, cv), (
                f"[{label}] mismatch at row {ridx} col {cidx}: gpu={gv!r} cpu={cv!r}\n  SQL: {sql}"
            )
    return st_after


def _setup_tables(con: Any) -> None:
    con.execute(
        """
        CREATE TABLE m4_strings AS
        SELECT * FROM (VALUES
            (0, 'straße', 'foo-123-bar', 'alpha 10 beta 20'),
            (1, 'ﬁle', 'FOO-99-baz', 'gamma 300'),
            (2, 'İstanbul', 'no_match_here', 'delta-45-eps'),
            (3, 'Μάϊος', 'item-7-ok', 'x1 y2 z3'),
            (4, 'Hello World', 'k12-v345-end', 'line1\nline2'),
            (5, NULL, NULL, NULL),
            (6, '', '', '')
        ) t(id, u_txt, rx_txt, rep_txt)
        """
    )
    con.execute(
        """
        CREATE TABLE m4_win AS
        SELECT
            CAST(i AS INTEGER) AS id,
            CAST(i % 4 AS INTEGER) AS grp,
            CAST((i // 2) * 3 AS BIGINT) AS ord_i,
            CAST(((i // 2) * 1.5) AS DOUBLE) AS ord_f,
            DATE '2024-01-01' + CAST((i // 2) * 2 AS INTEGER) AS ord_d,
            TIMESTAMP '2024-01-01 00:00:00' + INTERVAL (CAST((i // 2) * 30 AS INTEGER)) MINUTE AS ord_ts,
            CASE WHEN i % 5 = 0 THEN NULL ELSE CAST((i * 7) % 19 - 5 AS BIGINT) END AS val,
            (i % 3 <> 0) AS flag
        FROM range(120) t(i)
        """
    )
    con.execute(
        """
        CREATE TABLE m4_agg AS
        SELECT
            CAST(i AS INTEGER) AS id,
            CAST(i % 6 AS INTEGER) AS grp,
            CASE WHEN i % 7 = 0 THEN NULL ELSE 'tok_' || CAST(i % 5 AS VARCHAR) END AS tag,
            CASE WHEN i % 9 = 0 THEN NULL ELSE CAST((i * 13) % 47 AS DOUBLE) END AS metric,
            CASE WHEN i % 11 = 0 THEN NULL ELSE CAST(i % 4 AS INTEGER) END AS cat,
            (i % 2 = 0) AS active
        FROM range(240) t(i)
        """
    )
    con.execute(
        """
        CREATE TABLE m4_intervals AS
        SELECT
            CAST(i AS INTEGER) AS win_id,
            CAST(i % 5 AS INTEGER) AS grp,
            CAST((i // 5) * 20 AS BIGINT) AS lo,
            CAST((i // 5) * 20 + 15 AS BIGINT) AS hi
        FROM range(50) t(i)
        """
    )
    con.execute(
        """
        CREATE TABLE m4_events AS
        SELECT
            CAST(i AS INTEGER) AS ev_id,
            CAST(i % 6 AS INTEGER) AS grp,
            CAST(i * 3 AS BIGINT) AS ts
        FROM range(200) t(i)
        """
    )


def test_m4_unicode_case_and_nfa_regex_sql_closure() -> None:
    """Verify 2-pass Unicode UPPER/LOWER and unified NFA regex SQL closure."""
    device = _require_gpu()
    cpu_con = duckdb.connect(":memory:", config={"threads": "2"})
    with tenzza.connect(":memory:", mode="gpu", device=device, require_native=True) as gpu_con:
        _setup_tables(cpu_con)
        _setup_tables(gpu_con)

        _assert_parity(
            gpu_con,
            cpu_con,
            "SELECT id, UPPER(u_txt), LOWER(u_txt) FROM m4_strings ORDER BY id",
            label="unicode_case_2pass",
        )
        _assert_parity(
            gpu_con,
            cpu_con,
            """
            SELECT id,
                   REGEXP_MATCHES(rx_txt, '\\bfoo-[0-9]{2,3}\\b', 'i'),
                   REGEXP_FULL_MATCH(rx_txt, '[a-z]+-[0-9]+-[a-z]+', 'i'),
                   REGEXP_EXTRACT(rx_txt, '([a-z]+?)-([0-9]+)', 1, 'i'),
                   REGEXP_EXTRACT(rx_txt, '([a-z]+?)-([0-9]+)', 2, 'i'),
                   REGEXP_REPLACE(rep_txt, '([a-z]+)[ -]([0-9]+)', '\\2:\\1', 'g')
            FROM m4_strings
            ORDER BY id
            """,
            label="regex_nfa_full",
        )


def test_m4_standard_sql_window_closure() -> None:
    """Verify bounded RANGE (int/double/date/ts), GROUPS, EXCLUDE, IGNORE NULLS, FILTER."""
    device = _require_gpu()
    cpu_con = duckdb.connect(":memory:", config={"threads": "2"})
    with tenzza.connect(":memory:", mode="gpu", device=device, require_native=True) as gpu_con:
        _setup_tables(cpu_con)
        _setup_tables(gpu_con)

        _assert_parity(
            gpu_con,
            cpu_con,
            """
            SELECT id,
                   SUM(val) OVER (PARTITION BY grp ORDER BY ord_i RANGE BETWEEN 6 PRECEDING AND 6 FOLLOWING),
                   AVG(val) OVER (PARTITION BY grp ORDER BY ord_f RANGE BETWEEN 3.0 PRECEDING AND 3.0 FOLLOWING),
                   COUNT(*) OVER (PARTITION BY grp ORDER BY ord_d RANGE BETWEEN INTERVAL '4 days' PRECEDING AND INTERVAL '4 days' FOLLOWING),
                   SUM(val) OVER (PARTITION BY grp ORDER BY ord_ts RANGE BETWEEN INTERVAL '1 hour' PRECEDING AND INTERVAL '1 hour' FOLLOWING)
            FROM m4_win
            ORDER BY id
            """,
            label="window_bounded_range_all_types",
        )
        _assert_parity(
            gpu_con,
            cpu_con,
            """
            SELECT id,
                   SUM(val) OVER (PARTITION BY grp ORDER BY ord_i GROUPS BETWEEN 1 PRECEDING AND 1 FOLLOWING),
                   SUM(val) OVER (PARTITION BY grp ORDER BY ord_i GROUPS BETWEEN 1 PRECEDING AND 1 FOLLOWING EXCLUDE CURRENT ROW),
                   SUM(val) OVER (PARTITION BY grp ORDER BY ord_i GROUPS BETWEEN 1 PRECEDING AND 1 FOLLOWING EXCLUDE GROUP),
                   SUM(val) OVER (PARTITION BY grp ORDER BY ord_i GROUPS BETWEEN 1 PRECEDING AND 1 FOLLOWING EXCLUDE TIES)
            FROM m4_win
            ORDER BY id
            """,
            label="window_groups_and_exclude",
        )
        _assert_parity(
            gpu_con,
            cpu_con,
            """
            SELECT id,
                   LAG(val IGNORE NULLS) OVER (PARTITION BY grp ORDER BY id),
                   LEAD(val IGNORE NULLS) OVER (PARTITION BY grp ORDER BY id),
                   FIRST_VALUE(val IGNORE NULLS) OVER (PARTITION BY grp ORDER BY id ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW),
                   LAST_VALUE(val IGNORE NULLS) OVER (PARTITION BY grp ORDER BY id ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW),
                   NTH_VALUE(val, 2 IGNORE NULLS) OVER (PARTITION BY grp ORDER BY id ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW),
                   SUM(val) FILTER (WHERE flag) OVER (PARTITION BY grp ORDER BY id ROWS BETWEEN 3 PRECEDING AND 2 FOLLOWING),
                   COUNT(*) FILTER (WHERE flag) OVER (PARTITION BY grp ORDER BY ord_i RANGE BETWEEN 3 PRECEDING AND 3 FOLLOWING)
            FROM m4_win
            ORDER BY id
            """,
            label="window_ignore_nulls_and_filter",
        )

        # Non-binary collation in Window MUST fail closed under require_native=True
        with pytest.raises(Exception):
            gpu_con.execute(
                """
                SELECT id, ROW_NUMBER() OVER (ORDER BY u_txt COLLATE NOCASE)
                FROM m4_strings
                """
            ).fetchall()


def test_m4_string_list_multi_quantile_mode_agg_closure() -> None:
    """Verify STRING_AGG, ARRAY_AGG/LIST (ORDER BY, DISTINCT, FILTER), QUANTILE([...]), MODE."""
    device = _require_gpu()
    cpu_con = duckdb.connect(":memory:", config={"threads": "2"})
    with tenzza.connect(":memory:", mode="gpu", device=device, require_native=True) as gpu_con:
        _setup_tables(cpu_con)
        _setup_tables(gpu_con)

        _assert_parity(
            gpu_con,
            cpu_con,
            """
            SELECT grp,
                   COUNT(*) AS cnt,
                   SUM(metric) AS sum_m,
                   STRING_AGG(tag, '|' ORDER BY id DESC),
                   STRING_AGG(DISTINCT tag, ',' ORDER BY tag ASC),
                   ARRAY_AGG(cat ORDER BY id ASC),
                   ARRAY_AGG(DISTINCT cat ORDER BY cat ASC),
                   LIST(cat ORDER BY id ASC) FILTER (WHERE active)
            FROM m4_agg
            GROUP BY grp
            ORDER BY grp
            """,
            label="agg_string_list_mixed",
        )
        _assert_parity(
            gpu_con,
            cpu_con,
            """
            SELECT grp,
                   QUANTILE_CONT(metric, [0.1, 0.5, 0.9]),
                   QUANTILE_DISC(metric, [0.25, 0.5, 0.75]),
                   MODE(cat),
                   MODE(tag)
            FROM m4_agg
            GROUP BY grp
            ORDER BY grp
            """,
            label="agg_multi_quantile_and_mode",
        )
        # Ungrouped M4 aggregates
        _assert_parity(
            gpu_con,
            cpu_con,
            """
            SELECT STRING_AGG(DISTINCT tag, ';' ORDER BY tag ASC),
                   QUANTILE_CONT(metric, [0.0, 0.5, 1.0]),
                   MODE(cat)
            FROM m4_agg
            """,
            label="agg_m4_ungrouped",
        )


def test_m4_range_join_asof_and_50k_skew_closure() -> None:
    """Verify Sort-Merge Range Join (J7), ASOF JOIN (J8), and 50K:1 skewed 1:N join."""
    device = _require_gpu()
    cpu_con = duckdb.connect(":memory:", config={"threads": "2"})
    with tenzza.connect(":memory:", mode="gpu", device=device, require_native=True) as gpu_con:
        _setup_tables(cpu_con)
        _setup_tables(gpu_con)

        # Range BETWEEN join (with & without equality key)
        _assert_parity(
            gpu_con,
            cpu_con,
            """
            SELECT e.ev_id, w.win_id, e.grp, e.ts
            FROM m4_events e
            INNER JOIN m4_intervals w
              ON e.grp = w.grp AND e.ts >= w.lo AND e.ts <= w.hi
            ORDER BY e.ev_id, w.win_id
            """,
            label="range_join_equi_between",
        )
        _assert_parity(
            gpu_con,
            cpu_con,
            """
            SELECT e.ev_id, w.win_id
            FROM m4_events e
            LEFT JOIN m4_intervals w
              ON e.ts >= w.lo AND e.ts <= w.hi AND w.win_id < 10
            ORDER BY e.ev_id, w.win_id NULLS LAST
            """,
            label="range_join_pure_between_left",
        )

        # ASOF JOIN: INNER, LEFT, SEMI, ANTI (partitioned and unpartitioned)
        for jtype in ("INNER", "LEFT"):
            _assert_parity(
                gpu_con,
                cpu_con,
                f"""
                SELECT e.ev_id, w.win_id, e.ts, w.lo
                FROM m4_events e
                ASOF {jtype} JOIN m4_intervals w
                  ON e.grp = w.grp AND e.ts >= w.lo
                ORDER BY e.ev_id
                """,
                label=f"asof_{jtype.lower()}_partitioned",
            )
        _assert_parity(
            gpu_con,
            cpu_con,
            """
            SELECT e.ev_id, e.ts
            FROM m4_events e
            ASOF SEMI JOIN m4_intervals w
              ON e.grp = w.grp AND e.ts >= w.lo
            ORDER BY e.ev_id
            """,
            label="asof_semi",
        )
        _assert_parity(
            gpu_con,
            cpu_con,
            """
            SELECT e.ev_id, e.ts
            FROM m4_events e
            ASOF ANTI JOIN m4_intervals w
              ON e.grp = w.grp AND e.ts >= w.lo
            ORDER BY e.ev_id
            """,
            label="asof_anti",
        )

        # 50K:1 heavy-hitter skewed 1:N join
        for con in (cpu_con, gpu_con):
            con.execute(
                """
                CREATE TABLE skew_probe AS
                SELECT CAST(i AS INTEGER) AS pid,
                       CASE WHEN i = 0 THEN 1 ELSE CAST(1000 + i AS INTEGER) END AS k
                FROM range(50) t(i)
                """
            )
            con.execute(
                """
                CREATE TABLE skew_build AS
                SELECT CAST(i AS INTEGER) AS bid,
                       CASE WHEN i < 50000 THEN 1 ELSE CAST(1000 + (i - 49999) AS INTEGER) END AS k
                FROM range(50020) t(i)
                """
            )
        _assert_parity(
            gpu_con,
            cpu_con,
            """
            SELECT p.k, COUNT(*) AS matches, SUM(b.bid) AS sum_bid
            FROM skew_probe p
            INNER JOIN skew_build b ON p.k = b.k
            GROUP BY p.k
            ORDER BY p.k
            """,
            label="skew_50k_to_1_join",
        )


def test_m4_disable_specializations_setting_and_profile() -> None:
    """Verify SET tenzza_disable_specializations = true routes purely to Tier-1 general kernels."""
    device = _require_gpu()
    cpu_con = duckdb.connect(":memory:", config={"threads": "2"})
    with tenzza.connect(":memory:", mode="gpu", device=device, require_native=True) as gpu_con:
        _setup_tables(cpu_con)
        _setup_tables(gpu_con)
        gpu_con.execute("SET tenzza_disable_specializations = true")
        gpu_con.execute("SET tenzza_profile = true")

        st = _assert_parity(
            gpu_con,
            cpu_con,
            """
            SELECT grp, COUNT(*) AS cnt, SUM(val) AS total
            FROM m4_win
            WHERE flag
            GROUP BY grp
            ORDER BY grp
            """,
            label="disable_spec_grouped_agg",
        )
        pvar = str(st.get("physical_variant", ""))
        assert any(t1 in pvar for t1 in ("agg.a4_global_hash", "agg.a5_radix_partitioned")), pvar

        raw_prof = gpu_con.execute("SELECT tenzza_last_profile_json()").fetchone()[0]
        prof = json.loads(raw_prof)
        variants = [str(n.get("chosen_variant", "")) for n in prof.get("nodes", [])]
        forbidden = (
            "agg.a0_", "agg.a1_", "agg.a2_", "agg.a3_", "agg.a7_", "agg.a8_",
            "res_fixed", "join.j1_", "join.j4_", "zeromat",
            "str.s1_", "str.s4_", "str.s5_", "expr.e0", "expr.e1_", "expr.e2_",
        )
        for v in variants:
            for bad in forbidden:
                assert bad not in v, f"Tier-2 specialized variant leaked while disabled: {v!r}"


def test_m4_reviewer_audit_regressions() -> None:
    """Regression suite locking all 7 M4 Independent Reviewer P0/P1 audit findings."""
    device = _require_gpu()
    oracle = duckdb.connect(":memory:", config={"threads": "2"})
    with tenzza.connect(":memory:", mode="gpu", device=device, require_native=True) as gpu:
        gpu.execute("SET tenzza_disable_specializations = true")
        gpu.execute("SET tenzza_profile = true")

        # P0-1 & P1-1B: Ungrouped nested MIN/MAX under disable_specializations (non-empty + 0-row)
        setup_nested = (
            "CREATE TABLE n_reg AS SELECT [i, i + 1] AS arr, i AS x FROM range(20) t(i)"
        )
        oracle.execute(setup_nested)
        gpu.execute(setup_nested)
        for sql in (
            "SELECT MIN(arr), MAX(arr) FROM n_reg WHERE x < 5",
            "SELECT MIN(arr), MAX(arr) FROM n_reg WHERE x > 100",
        ):
            g_rows = gpu.execute(sql).fetchall()
            o_rows = oracle.execute(sql).fetchall()
            assert g_rows == o_rows, f"P0-1 mismatch on {sql}: {g_rows} != {o_rows}"
            st = tenzza.status(gpu)
            assert st["selected_engine"] == "tenzza"
            prof_json = gpu.execute("SELECT tenzza_last_profile_json()").fetchone()[0]
            assert "agg.a0_tree_rle" not in prof_json, f"P1-1B leaked agg.a0_tree_rle: {prof_json}"

        # P0-NEW-1: 0-row empty table & 0-row filter ungrouped standard aggregates under disable_specializations
        setup_emp = "CREATE TABLE emp_reg(x BIGINT, y DOUBLE, s VARCHAR)"
        oracle.execute(setup_emp)
        gpu.execute(setup_emp)
        for sql in (
            "SELECT COUNT(*) FROM emp_reg",
            "SELECT SUM(x), AVG(y), MIN(s), MAX(s), COUNT(DISTINCT x), STDDEV_SAMP(y) FROM emp_reg",
            "SELECT COUNT(*) FROM emp_reg HAVING COUNT(*) = 0",
            "SELECT COUNT(*), SUM(x) FROM n_reg WHERE x > 100000",
        ):
            assert gpu.execute(sql).fetchall() == oracle.execute(sql).fetchall(), f"P0-NEW-1 mismatch: {sql}"
            prof_emp = gpu.execute("SELECT tenzza_last_profile_json()").fetchone()[0]
            assert "agg.a0_tree_rle" not in prof_emp, f"P0-NEW-1 leaked agg.a0_tree_rle: {prof_emp}"

        # Also assert non-vacuous P0-2 word-boundary output values directly!
        wb_rows = gpu.execute(
            r"SELECT REGEXP_REPLACE('foo-12-bar', '\b', '|', 'g'), REGEXP_EXTRACT('xfoo foo', '\bfoo', 0)"
        ).fetchall()
        assert wb_rows == [("|foo|-|12|-|bar|", "foo")], f"P0-2 non-vacuous check failed: {wb_rows}"

        # P0-2 & P0-3: PikeVM vis_curr reset after failed zero-width assertions + DuckDB 'm'/'n'/'p'
        setup_re = (
            "CREATE TABLE re_reg(id INT, s VARCHAR); "
            "INSERT INTO re_reg VALUES "
            "(1, 'ab'), (2, 'foo-12-bar'), (3, 'xfoo foo'), (4, 'abc'), (5, 'foo' || chr(10) || 'bar')"
        )
        oracle.execute(setup_re)
        gpu.execute(setup_re)
        for sql in (
            r"SELECT id, REGEXP_REPLACE(s, '\b', '|', 'g') FROM re_reg ORDER BY id",
            r"SELECT id, REGEXP_EXTRACT(s, '\bfoo', 0) FROM re_reg ORDER BY id",
            r"SELECT id, REGEXP_REPLACE(s, '$', '!', 'g') FROM re_reg ORDER BY id",
            "SELECT id, REGEXP_EXTRACT(s, '^bar', 0, 'm') FROM re_reg ORDER BY id",
            "SELECT id, REGEXP_EXTRACT(s, '(?m)^bar', 0) FROM re_reg ORDER BY id",
            "SELECT id, REGEXP_MATCHES(s, 'foo.bar', 'm'), REGEXP_MATCHES(s, 'foo.bar', 's') FROM re_reg ORDER BY id",
        ):
            assert gpu.execute(sql).fetchall() == oracle.execute(sql).fetchall(), f"P0-2/3 mismatch: {sql}"

        # P0-4: QUANTILE_CONT on FLOAT/DECIMAL/DATE/TIMETZ are natively supported on GPU (exact parity).
        setup_q = (
            "CREATE TABLE q_reg AS SELECT (i % 2) AS g, i * 20 AS vi, "
            "CAST(i AS FLOAT) AS vf, CAST(i * 1.25 AS DECIMAL(10, 2)) AS vd, "
            "DATE '2024-01-01' + CAST(i AS INT) AS vdt, "
            "CAST(TIME '00:00:00' + INTERVAL '1 minute' * i AS TIMETZ) AS vttz FROM range(20) t(i)"
        )
        oracle.execute(setup_q)
        gpu.execute(setup_q)
        for ok_q in (
            "SELECT QUANTILE_CONT(vf, [0.25, 0.75]) FROM q_reg",
            "SELECT g, QUANTILE_CONT(vd, [0.25, 0.75]) FROM q_reg GROUP BY g ORDER BY g",
            "SELECT g, QUANTILE_CONT(vdt, [0.25, 0.75]) FROM q_reg GROUP BY g ORDER BY g",
        ):
            assert gpu.execute(ok_q).fetchall() == oracle.execute(ok_q).fetchall(), f"P0-4 parity mismatch: {ok_q}"
        q_timetz_sql = "SELECT g, QUANTILE_CONT(vttz, [0.25, 0.75]) FROM q_reg GROUP BY g ORDER BY g"
        st_ttz = _assert_parity(
            gpu,
            oracle,
            q_timetz_sql,
            label="p0_4_timetz_multi_quantile_cont",
        )
        assert int(st_ttz["cpu_fallback_executions"]) == 0, f"P0-4 TIMETZ fallback={st_ttz}"
        setup_q_ttz_mix = (
            "CREATE TABLE q_ttz_mix(g INT, vttz TIMETZ); INSERT INTO q_ttz_mix VALUES "
            "(0, TIMETZ '01:02:03.123456+03:00'), (0, TIMETZ '04:05:06.654320-03:00'), "
            "(0, TIMETZ '09:10:11.250000+08:00'), (0, TIMETZ '14:15:16.875124-11:00'), (0, NULL), "
            "(1, TIMETZ '05:00:00.250000-03:00'), (1, TIMETZ '10:00:00.750000+08:00'), (1, NULL), (2, NULL)"
        )
        oracle.execute(setup_q_ttz_mix)
        gpu.execute(setup_q_ttz_mix)
        st_ttz_mix = _assert_parity(
            gpu,
            oracle,
            "SELECT g, QUANTILE_CONT(vttz, [0.25, 0.5, 0.75]) FROM q_ttz_mix GROUP BY g ORDER BY g",
            label="p0_4_timetz_mixed_offsets_multi_quantile_cont",
        )
        assert int(st_ttz_mix["cpu_fallback_executions"]) == 0, f"P0-4 TIMETZ mixed fallback={st_ttz_mix}"
        # Verify DB is completely healthy after grouped multi-point QUANTILE_CONT checks!
        assert gpu.execute("SELECT COUNT(*) FROM q_reg").fetchall() == [(20,)]

        # P0-5: QUANTILE_DISC FMA-free exact parity (n=10, q=0.9)
        q_disc_sql = (
            "SELECT g, QUANTILE_DISC(vi, [0.9, 0.1, 0.5, 0.25, 0.75]) "
            "FROM q_reg GROUP BY g ORDER BY g"
        )
        assert gpu.execute(q_disc_sql).fetchall() == oracle.execute(q_disc_sql).fetchall()

        # P1-1A: SEMI/ANTI join with equi + <> non-equi must NOT leak join.j4_semi_bloom
        setup_j = (
            "CREATE TABLE j_a(k INT, x INT); INSERT INTO j_a VALUES (1, 10), (1, 20), (2, 30); "
            "CREATE TABLE j_b(k INT, x INT); INSERT INTO j_b VALUES (1, 10), (2, 30), (2, 40)"
        )
        oracle.execute(setup_j)
        gpu.execute(setup_j)
        semi_sql = (
            "SELECT a.k, a.x FROM j_a a "
            "WHERE EXISTS (SELECT 1 FROM j_b b WHERE a.k = b.k AND a.x <> b.x) "
            "ORDER BY a.k, a.x"
        )
        assert gpu.execute(semi_sql).fetchall() == oracle.execute(semi_sql).fetchall()
        prof_j = gpu.execute("SELECT tenzza_last_profile_json()").fetchone()[0]
        assert "join.j4_semi_bloom" not in prof_j, f"P1-1A leaked join.j4_semi_bloom: {prof_j}"

        # P1-2: Huge INTERVAL days in bounded RANGE must fail closed (never signed-overflow wrap)
        huge_iv_sql = (
            "SELECT ts, COUNT(*) OVER (ORDER BY ts RANGE BETWEEN INTERVAL '213503983 days' PRECEDING AND CURRENT ROW) "
            "FROM (VALUES (TIMESTAMP '2020-01-01 00:00:00'), (TIMESTAMP '2020-01-05 00:00:00')) t(ts)"
        )
        with pytest.raises(duckdb.Error):
            gpu.execute(huge_iv_sql).fetchall()
        assert gpu.execute("SELECT COUNT(*) FROM q_reg").fetchall() == [(20,)]
    oracle.close()


def test_m4_rollup_cube_grouping_sets_parity_ds0_ds1() -> None:
    """P0-1 regression: ROLLUP/CUBE/GROUPING SETS + M4 string_agg/list + GROUPING(...) on non-empty & empty inputs (DS=0 & DS=1)."""
    dev = _require_gpu()
    oracle = duckdb.connect(":memory:", config={"threads": "2"})
    setup_sql = (
        "CREATE TABLE m4_gs (a INT, b VARCHAR, s VARCHAR, x INT);"
        "INSERT INTO m4_gs VALUES "
        "(1, 'x', 'alpha', 10), (1, 'x', 'beta', 20), (1, 'y', NULL, 30), "
        "(1, NULL, 'gamma', NULL), (2, 'x', 'delta', 40), (NULL, 'y', 'eps', 50), "
        "(NULL, NULL, NULL, NULL);"
        "CREATE TABLE m4_gs_empty (a INT, b VARCHAR, s VARCHAR, x INT);"
    )
    oracle.execute(setup_sql)
    queries = [
        # Non-empty ROLLUP with string_agg + list + GROUPING(...) + NULL keys/payloads
        (
            "SELECT a, b, GROUPING(a, b) AS gid, COUNT(*) AS cnt, SUM(x) AS sx, "
            "STRING_AGG(s, ',' ORDER BY s) AS sa, LIST(x ORDER BY x NULLS LAST) AS lx "
            "FROM m4_gs GROUP BY ROLLUP(a, b) ORDER BY gid, a NULLS LAST, b NULLS LAST"
        ),
        # Non-empty CUBE with M4-only aggregates + GROUPING(...)
        (
            "SELECT a, b, GROUPING(a) AS ga, GROUPING(b) AS gb, "
            "STRING_AGG(DISTINCT s, '|' ORDER BY s DESC) AS sa, LIST(s ORDER BY s NULLS FIRST) AS ls "
            "FROM m4_gs GROUP BY CUBE(a, b) ORDER BY ga, gb, a NULLS LAST, b NULLS LAST"
        ),
        # Non-empty GROUPING SETS (with and without empty grand-total set)
        (
            "SELECT a, b, GROUPING(a, b) AS gid, COUNT(x) AS cx, "
            "STRING_AGG(s, ';' ORDER BY s) AS sa, LIST(x ORDER BY x DESC NULLS LAST) AS lx "
            "FROM m4_gs GROUP BY GROUPING SETS ((a), (b), ()) ORDER BY gid, a NULLS LAST, b NULLS LAST"
        ),
        (
            "SELECT a, b, GROUPING(a, b) AS gid, STRING_AGG(s, ',' ORDER BY s) AS sa, LIST(x ORDER BY x) AS lx "
            "FROM m4_gs GROUP BY GROUPING SETS ((a), (b)) ORDER BY gid, a NULLS LAST, b NULLS LAST"
        ),
        # Empty table: ROLLUP (produces 1 grand-total row), CUBE (1 grand-total row), GROUPING SETS without () (0 rows)
        (
            "SELECT a, b, GROUPING(a, b) AS gid, COUNT(*) AS cnt, "
            "STRING_AGG(s, ',') AS sa, LIST(x) AS lx "
            "FROM m4_gs_empty GROUP BY ROLLUP(a, b)"
        ),
        (
            "SELECT a, b, GROUPING(a, b) AS gid, COUNT(*) AS cnt, "
            "STRING_AGG(s, ',') AS sa, LIST(x) AS lx "
            "FROM m4_gs_empty GROUP BY CUBE(a, b)"
        ),
        (
            "SELECT a, b, GROUPING(a, b) AS gid, COUNT(*) AS cnt, "
            "STRING_AGG(s, ',') AS sa, LIST(x) AS lx "
            "FROM m4_gs_empty GROUP BY GROUPING SETS ((a), (b))"
        ),
    ]
    refs = [oracle.execute(q).fetchall() for q in queries]
    oracle.close()

    with tenzza.connect(":memory:", mode="gpu", device=dev, require_native=True) as gpu:
        gpu.execute(setup_sql)
        for disable_spec in (False, True):
            gpu.execute(f"SET tenzza_disable_specializations = {'true' if disable_spec else 'false'}")
            st_before = read_status(gpu)
            for q, ref in zip(queries, refs):
                got = gpu.execute(q).fetchall()
                assert got == ref, f"DS={int(disable_spec)} mismatch for {q}:\ngot={got}\nref={ref}"
            st_after = read_status(gpu)
            assert int(st_after["cpu_fallback_executions"]) == int(st_before["cpu_fallback_executions"]), (
                f"DS={int(disable_spec)} triggered CPU fallback on ROLLUP/CUBE/GROUPING SETS + M4"
            )
            # Confirm DB remains healthy (no FatalException invalidation)
            assert gpu.execute("SELECT COUNT(*) FROM m4_gs").fetchall() == [(7,)]
