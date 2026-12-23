# SPDX-License-Identifier: Apache-2.0
"""R8 independent code review regression suite (3 P0 + 11 P1 defects).

Verifies every P0 and P1 fix against live DuckDB 1.3.0 CPU (`config={"threads": "2"}`)
in BOTH Default GPU mode and `TENZZA_DISABLE_SPECIALIZATIONS=1`:
  - P0-1: Async GPU UAF & host DMA race in RunHybridLdLongBatchedHost /
          ForEachHybridLdLongBatchHost (>512B, >4096B, and >128 MiB multi-slice DICT_FSST).
  - P0-2: Stacked projection_map bottom-up propagation in gpu_post_optimizer_cse.hpp.
  - P0-3: Partitioned window wexpr.arg_orders column collection (ops_window_partitioned.hpp).
  - P1-1: Grouped DISTINCT Top-N with below-AGGREGATE computed VARCHAR projections
          (ops_topn_agg.cpp & key-only below_projs hashing in ops_agg_partitioned_distinct.hpp).
  - P1-2: Bit-exact IEEE-754 signed-zero preservation across fused A4 inline-filter/agg,
          local hash agg (A7/A8), and A4InsertRowsKernel with non-monotonic row IDs.
  - P1-3: TIMESTAMPTZ +/- INTERVAL and DATE_DIFF/DATE_SUB across DST transitions.
  - P1-4: Invalid timezone rejection ('+05:30', '+5', 'Z', 'Etc/GMT+05') vs valid IANA/Etc.
  - P1-5: Unicode regex case-insensitive charclasses, >4096 replace matches,
          string_split_regex empty/a* splits, and regexp_extract_all unmatched group NULL.
  - P1-6: format() float width & integer precision error, printf() integer precision zero-pad.
  - P1-7: Temporal EXTRACT(TIMESTAMP_S|MS|NS +/-infinity), date_diff('week'),
          date_sub('month'|'year'|'quarter') end-of-month clamping, make_timestamptz overflow.
  - P1-8: TIMESTAMP_S|MS string half-away-from-epoch rounding & UHUGEINT '-0'/'1_000' parsing.
  - P1-9: list_position(string_split('', ''), '') == 1.
  - P1-10: 2-column VARCHAR comparison on indexed .tzdb VARCHAR_NATIVE_REF columns.
  - P1-11: Temporal MAD(TIMESTAMP|TIMESTAMPTZ|DATE 'infinity', 'infinity') OutOfRangeException
           while MAD('-infinity', 'infinity') succeeds.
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
from verification.core.oracle import read_status  # noqa: E402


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
    reason="R8 review regression suite requires a CUDA or ROCm/HIP GPU",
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


def _values_equal(av: Any, ev: Any, *, check_signed_zero: bool = False) -> bool:
    if av is None or ev is None:
        return av is None and ev is None
    if isinstance(av, (list, tuple)) and isinstance(ev, (list, tuple)):
        return len(av) == len(ev) and all(
            _values_equal(x, y, check_signed_zero=check_signed_zero) for x, y in zip(av, ev)
        )
    if isinstance(av, float) and isinstance(ev, float):
        if math.isnan(av) and math.isnan(ev):
            return True
        if math.isinf(av) and math.isinf(ev):
            return (av > 0) == (ev > 0)
        if check_signed_zero and av == 0.0 and ev == 0.0:
            return math.copysign(1.0, av) == math.copysign(1.0, ev)
        return math.isclose(av, ev, rel_tol=1e-9, abs_tol=1e-9)
    if isinstance(av, Decimal) and isinstance(ev, Decimal):
        return av == ev
    if isinstance(av, datetime.timedelta) and isinstance(ev, datetime.timedelta):
        return av == ev
    if isinstance(av, (datetime.date, datetime.datetime, datetime.time)) and isinstance(
        ev, (datetime.date, datetime.datetime, datetime.time)
    ):
        return type(av) is type(ev) and av == ev
    return av == ev


def _assert_rows_equal(
    actual: list[tuple[Any, ...]],
    expected: list[tuple[Any, ...]],
    ctx: str,
    *,
    check_signed_zero: bool = False,
) -> None:
    assert len(actual) == len(expected), (
        f"{ctx}: row count mismatch actual={len(actual)} != expected={len(expected)}\n"
        f"actual[:5]={actual[:5]!r}\nexpected[:5]={expected[:5]!r}"
    )
    for r_idx, (ar, er) in enumerate(zip(actual, expected)):
        assert len(ar) == len(er), f"{ctx}: row {r_idx} width mismatch {len(ar)} != {len(er)}"
        for c_idx, (av, ev) in enumerate(zip(ar, er)):
            assert _values_equal(av, ev, check_signed_zero=check_signed_zero), (
                f"{ctx}: row {r_idx} col {c_idx} mismatch actual={av!r} ({type(av).__name__}) "
                f"!= expected={ev!r} ({type(ev).__name__})"
            )


def _create_shell_db(shell_db: Path, ref_db: Path, tables: list[str]) -> None:
    ref = duckdb.connect(str(ref_db), read_only=True, config={"threads": "2"})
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

    sh = duckdb.connect(str(shell_db), config={"threads": "2"})
    try:
        for tbl, col_defs in schemas:
            sh.execute(f"CREATE TABLE {tbl} ({col_defs})")
        sh.execute("CHECKPOINT")
    finally:
        sh.close()


def _export_companion_tzdb(
    ref_db: Path, shell_db: Path, table_name: str, device: str, rg_size: int = 16384
) -> Path:
    _create_shell_db(shell_db, ref_db, [table_name])
    tzdb_path = shell_db.with_suffix(".tzdb")
    writer = tenzza.connect(str(ref_db), mode="auto", device=device, cpu_threads=2)
    try:
        writer.execute(
            f"COPY (SELECT * FROM {table_name}) TO '{tzdb_path}' "
            f"(FORMAT tenzza, RG_SIZE {rg_size})"
        )
    finally:
        writer.close()
    return tzdb_path


def _run_parity(
    db_path: Path,
    sql: str,
    *,
    disable_specializations: bool,
    ctx: str,
    timezone: str = "UTC",
    require_native: bool = True,
    check_signed_zero: bool = False,
    assert_zero_hsr: bool = False,
    vram_budget_mb: int | None = None,
    monkeypatch: pytest.MonkeyPatch | None = None,
) -> dict[str, Any]:
    cpu_con = duckdb.connect(str(db_path), read_only=True, config={"threads": "2"})
    try:
        cpu_con.execute(f"SET TimeZone = '{timezone}'")
        expected = cpu_con.execute(sql).fetchall()
    finally:
        cpu_con.close()

    if monkeypatch is not None:
        if disable_specializations:
            monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", "1")
        else:
            monkeypatch.delenv("TENZZA_DISABLE_SPECIALIZATIONS", raising=False)
        if vram_budget_mb is not None:
            monkeypatch.setenv("TENZZA_VRAM_BUDGET_MB", str(vram_budget_mb))
        else:
            monkeypatch.delenv("TENZZA_VRAM_BUDGET_MB", raising=False)

    gpu_con = tenzza.connect(
        str(db_path),
        read_only=True,
        mode="gpu" if require_native else "auto",
        device=_GPU_DEVICE,
        require_native=require_native,
    )
    try:
        gpu_con.execute(f"SET TimeZone = '{timezone}'")
        if disable_specializations:
            gpu_con.execute("SET tenzza_disable_specializations = true")
        actual = gpu_con.execute(sql).fetchall()
        status = read_status(gpu_con)
    finally:
        gpu_con.close()

    if require_native:
        _assert_zero_fallbacks(status, ctx)
    if assert_zero_hsr:
        assert int(status.get("host_scalar_rows", 0)) == 0, (
            f"{ctx}: expected host_scalar_rows == 0, got status={status!r}"
        )
    _assert_rows_equal(actual, expected, ctx, check_signed_zero=check_signed_zero)
    return status


@pytest.fixture(scope="module")
def r8_review_dbs(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    base = tmp_path_factory.mktemp("r8_review_regressions")
    main_db = base / "main.duckdb"
    con = duckdb.connect(str(main_db), config={"threads": "2"})
    try:
        # P0-2: stacked projection_map + CSE list/bit expressions
        con.execute(
            """
            CREATE TABLE cse_tbl AS
            SELECT i::INT AS id,
                   (i % 5 - 1)::INT AS keep_flag,
                   ((i * 17) % 97)::INT AS sort_k,
                   (i * 3)::BIGINT AS extra1,
                   'pad_' || (i % 11)::VARCHAR AS extra2,
                   'tok' || (i % 7)::VARCHAR || ',mid' || (i % 13)::VARCHAR || ',end' || (i % 19)::VARCHAR AS s
            FROM range(256) t(i);
            """
        )

        # P0-3: partitioned window with wexpr.arg_orders referencing unique column
        # 1.5M rows * 48B est_scratch = 72 MiB > 64 MiB VRAM budget -> enters
        # TryExecutePartitionedWindowOnPreparedInput where secret_arg_ord is ONLY in arg_orders.
        con.execute(
            """
            CREATE TABLE win_arg_ord AS
            SELECT i::INT AS id,
                   (i % 64)::INT AS part_k,
                   (i % 4)::INT AS tie_k,
                   ((i * 73) % 100003)::INT AS secret_arg_ord,
                   ((i * 19 + 7) % 17)::INT AS val_i
            FROM range(1500000) t(i);
            """
        )

        # P1-1: grouped DISTINCT Top-N with below-AGGREGATE computed VARCHAR transforms
        con.execute(
            """
            CREATE TABLE dist_topn_tbl AS
            SELECT i::INT AS id,
                   (i % 128)::INT AS k_int,
                   '  Group_' || (i % 64)::VARCHAR || '  ' AS grp_s,
                   '  Title_' || (i % 200)::VARCHAR || '_payload_text  ' AS title_s,
                   (i % 3 != 0) AS active_flag
            FROM range(16384) t(i);
            """
        )

        # P1-2: signed-zero tables covering F2 fused A4, A7/A8 local hash agg, A4InsertRowsKernel
        con.execute(
            """
            CREATE TABLE sz_tbl (
                id INT,
                flag INT,
                k_f64 DOUBLE,
                k_f32 FLOAT,
                k_i32 INT,
                k_str VARCHAR,
                v_f64 DOUBLE,
                v_f32 FLOAT
            );
            INSERT INTO sz_tbl
            SELECT i::INT AS id,
                   CASE WHEN i % 10 = 0 THEN 0 ELSE 1 END AS flag,
                   CASE
                       WHEN i % 4 = 0 THEN (-0.0)::DOUBLE
                       WHEN i % 4 = 1 THEN (0.0)::DOUBLE
                       WHEN i % 4 = 2 THEN (1.0)::DOUBLE
                       ELSE (-1.0)::DOUBLE
                   END AS k_f64,
                   CASE
                       WHEN i % 4 = 0 THEN (-0.0)::FLOAT
                       WHEN i % 4 = 1 THEN (0.0)::FLOAT
                       WHEN i % 4 = 2 THEN (1.0)::FLOAT
                       ELSE (-1.0)::FLOAT
                   END AS k_f32,
                   (i % 5)::INT AS k_i32,
                   'g_' || (i % 3)::VARCHAR AS k_str,
                   CASE
                       WHEN i % 6 = 0 THEN (-0.0)::DOUBLE
                       WHEN i % 6 = 1 THEN (0.0)::DOUBLE
                       ELSE (i % 7 - 3)::DOUBLE
                   END AS v_f64,
                   CASE
                       WHEN i % 6 = 0 THEN (-0.0)::FLOAT
                       WHEN i % 6 = 1 THEN (0.0)::FLOAT
                       ELSE (i % 7 - 3)::FLOAT
                   END AS v_f32
            FROM range(2048) t(i);

            CREATE TABLE sz_pos_first (
                id INT,
                flag INT,
                k_f64 DOUBLE,
                k_f32 FLOAT,
                k_i32 INT,
                k_str VARCHAR,
                v_f64 DOUBLE
            );
            INSERT INTO sz_pos_first
            SELECT i::INT AS id,
                   1::INT AS flag,
                   CASE
                       WHEN i = 0 THEN (0.0)::DOUBLE
                       WHEN i % 2 = 1 THEN (-0.0)::DOUBLE
                       ELSE (0.0)::DOUBLE
                   END AS k_f64,
                   CASE
                       WHEN i = 0 THEN (0.0)::FLOAT
                       WHEN i % 2 = 1 THEN (-0.0)::FLOAT
                       ELSE (0.0)::FLOAT
                   END AS k_f32,
                   (i % 2)::INT AS k_i32,
                   CASE WHEN i % 2 = 0 THEN 'a' ELSE 'b' END AS k_str,
                   CASE WHEN i = 0 THEN (0.0)::DOUBLE ELSE (-0.0)::DOUBLE END AS v_f64
            FROM range(512) t(i);
            """
        )

        # P1-3: TIMESTAMPTZ DST transition table
        con.execute(
            """
            CREATE TABLE dst_tbl (
                id INT,
                t1 TIMESTAMPTZ,
                t2 TIMESTAMPTZ,
                iv INTERVAL
            );
            INSERT INTO dst_tbl VALUES
              (1, TIMESTAMPTZ '2024-03-10 01:30:00-05', TIMESTAMPTZ '2024-03-10 03:30:00-04', INTERVAL '1 hour'),
              (2, TIMESTAMPTZ '2024-03-10 01:30:00-05', TIMESTAMPTZ '2024-03-10 03:01:00-04', INTERVAL '1 day'),
              (3, TIMESTAMPTZ '2024-03-10 01:30:00-05', TIMESTAMPTZ '2024-03-11 01:30:00-04', INTERVAL '1 day 1 hour'),
              (4, TIMESTAMPTZ '2024-03-10 01:30:00-05', TIMESTAMPTZ '2024-04-10 03:30:00-04', INTERVAL '1 month 2 hours'),
              (5, TIMESTAMPTZ '2024-11-03 00:30:00-04', TIMESTAMPTZ '2024-11-03 02:30:00-05', INTERVAL '2 hours'),
              (6, TIMESTAMPTZ '2024-11-03 00:30:00-04', TIMESTAMPTZ '2024-11-04 01:30:00-05', INTERVAL '1 day 1 hour'),
              (7, TIMESTAMPTZ '2024-11-03 01:30:00-04', TIMESTAMPTZ '2024-11-03 01:30:00-05', INTERVAL '1 hour'),
              (8, TIMESTAMPTZ '2024-11-03 01:30:00-05', TIMESTAMPTZ '2024-11-03 02:30:00-05', INTERVAL '1 hour'),
              (9, TIMESTAMPTZ '2024-01-01 00:15:00+05:30', TIMESTAMPTZ '2024-01-01 00:45:00+05:30', INTERVAL '30 minutes'),
              (10, TIMESTAMPTZ '2024-01-01 00:15:00+05:30', TIMESTAMPTZ '2024-01-01 01:15:00+05:30', INTERVAL '1 hour'),
              (11, NULL, TIMESTAMPTZ '2024-03-10 03:30:00-04', INTERVAL '1 hour'),
              (12, TIMESTAMPTZ '2024-03-10 01:30:00-05', TIMESTAMPTZ '2024-04-10 03:30:00-04', INTERVAL '1 month' - INTERVAL '2 hours');
            """
        )

        # P1-4: timezone table
        con.execute(
            """
            CREATE TABLE tz_tbl (
                id INT,
                ts TIMESTAMP,
                tstz TIMESTAMPTZ,
                yr INT,
                mo INT,
                dy INT
            );
            INSERT INTO tz_tbl VALUES
              (1, TIMESTAMP '2024-01-01 00:00:00', TIMESTAMPTZ '2024-01-01 00:00:00+00', 2024, 1, 1),
              (2, TIMESTAMP '2024-07-15 12:30:45', TIMESTAMPTZ '2024-07-15 12:30:45+00', 2024, 7, 15);
            """
        )

        # P1-5: Unicode regex table
        con.execute(
            """
            CREATE TABLE regex_tbl (
                id INT,
                ch VARCHAR,
                sp VARCHAR,
                big_ascii VARCHAR,
                big_uni VARCHAR
            );
            INSERT INTO regex_tbl VALUES
              (1,  '[',   '',    repeat('a', 5000), repeat('а', 5000)),
              (2,  'B',   'aba', repeat('a', 4500), repeat('а', 4500)),
              (3,  'b',   'a',   'abc',             'абв'),
              (4,  'a',   'ab',  'aaaa',            'аааа'),
              (5,  'A',   'ba',  'x',               'я'),
              (6,  '_',   'bb',  '',                ''),
              (7,  'c',   'abc', NULL,              NULL),
              (8,  'y',   'a',   'a',               'А'),
              (9,  'w',   'ab',  'b',               'Я'),
              (10, 'Я',   'баб', 'ab',              'Ёё');
            """
        )

        # P1-6: format / printf table
        con.execute(
            """
            CREATE TABLE fmt_tbl (
                id INT,
                i_val INT,
                d_val DOUBLE,
                f_val FLOAT,
                dec_val DECIMAL(10, 2)
            );
            INSERT INTO fmt_tbl VALUES
              (1,  42, 1.23456789, 1.5,  12.34),
              (2, -42, 1.0,        2.0,  -5.50),
              (3,   0, 0.0,        0.25,  0.00),
              (4,   8, 123.456,    3.75, 99.99),
              (5, NULL, NULL,      NULL, NULL);
            """
        )

        # P1-7: temporal edge table
        con.execute(
            """
            CREATE TABLE temp_edge_tbl (
                id INT,
                ts_s1 TIMESTAMP_S,
                ts_s2 TIMESTAMP_S,
                ts_ms1 TIMESTAMP_MS,
                ts_ms2 TIMESTAMP_MS,
                ts_ns1 TIMESTAMP_NS
            );
            INSERT INTO temp_edge_tbl VALUES
              (1, TIMESTAMP_S '2024-01-07 00:00:00', TIMESTAMP_S '2024-01-08 00:00:00',
                  TIMESTAMP_MS '2024-01-07 00:00:00', TIMESTAMP_MS '2024-01-08 00:00:00',
                  TIMESTAMP_NS '2024-01-07 00:00:00'),
              (2, TIMESTAMP_S '2024-01-08 00:00:00', TIMESTAMP_S '2024-01-07 00:00:00',
                  TIMESTAMP_MS '2024-01-01 23:00:00', TIMESTAMP_MS '2024-01-08 01:00:00',
                  TIMESTAMP_NS '2024-01-08 00:00:00'),
              (3, TIMESTAMP_S '2024-01-31 00:00:00', TIMESTAMP_S '2024-02-29 00:00:00',
                  TIMESTAMP_MS '2024-01-31 12:00:00', TIMESTAMP_MS '2024-02-29 06:00:00',
                  TIMESTAMP_NS '2024-01-31 00:00:00'),
              (4, TIMESTAMP_S '2024-02-29 00:00:00', TIMESTAMP_S '2025-02-28 00:00:00',
                  TIMESTAMP_MS '2024-02-29 12:00:00', TIMESTAMP_MS '2025-02-28 06:00:00',
                  TIMESTAMP_NS '2024-02-29 00:00:00'),
              (5, TIMESTAMP_S '2024-01-31 00:00:00', TIMESTAMP_S '2024-04-30 00:00:00',
                  TIMESTAMP_MS '2024-02-29 00:00:00', TIMESTAMP_MS '2024-01-31 00:00:00',
                  TIMESTAMP_NS '2024-04-30 00:00:00'),
              (6, TIMESTAMP_S 'infinity', TIMESTAMP_S '2024-01-01 00:00:00',
                  TIMESTAMP_MS '-infinity', TIMESTAMP_MS '2024-01-01 00:00:00',
                  TIMESTAMP_NS 'infinity');

            CREATE TABLE make_tstz_bad (id INT, yr BIGINT, mo INT, dy INT, hr INT, mi INT, sc DOUBLE);
            INSERT INTO make_tstz_bad VALUES (1, 999999, 1, 1, 0, 0, 0.0);

            CREATE TABLE make_tstz_edge (id INT, yr BIGINT, mo INT, dy INT, hr INT, mi INT, sc DOUBLE);
            INSERT INTO make_tstz_edge VALUES
              (1, 294247, 1, 10, 4, 0, 54.0),
              (2, 2024, 6, 15, 12, 30, 0.5);
            """
        )

        # P1-8 & P1-9: cast & split position tables
        con.execute(
            """
            CREATE TABLE cast_ext_tbl (
                id INT,
                ts_s_str VARCHAR,
                ts_ms_str VARCHAR,
                uh_ok VARCHAR,
                uh_try VARCHAR,
                sp_s VARCHAR,
                sp_d VARCHAR,
                sp_n VARCHAR
            );
            INSERT INTO cast_ext_tbl VALUES
              (1, '1970-01-01 00:00:00.5',    '1970-01-01 00:00:00.0005',  '-0',        '-0',    '',    '',  ''),
              (2, '1970-01-01 00:00:00.499',  '1970-01-01 00:00:00.00049', '-000',      '-1',    '',    '',  'a'),
              (3, '1969-12-31 23:59:59.5',    '1969-12-31 23:59:59.9995',  '1_000',     '_100',  'abc', '',  'b'),
              (4, '1969-12-31 23:59:59.6',    '1969-12-31 23:59:59.9996',  '1_000_000', '100_',  'a,b', ',', 'b'),
              (5, '1969-12-31 23:59:59.4',    '1969-12-31 23:59:59.9994',  '+1_000',    '1__0',  '',    ',', ''),
              (6, '2024-06-15 12:34:56.789',  '2024-06-15 12:34:56.7895',  '42',        '-0_0',  'x',   '',  'x');
            """
        )

        # P1-11: temporal MAD infinity tables
        con.execute(
            """
            CREATE TABLE mad_pos_inf (ts TIMESTAMP, tstz TIMESTAMPTZ, d DATE);
            INSERT INTO mad_pos_inf VALUES
              (TIMESTAMP 'infinity', TIMESTAMPTZ 'infinity', DATE 'infinity'),
              (TIMESTAMP 'infinity', TIMESTAMPTZ 'infinity', DATE 'infinity');

            CREATE TABLE mad_ok_inf (grp INT, ts TIMESTAMP, tstz TIMESTAMPTZ, d DATE);
            INSERT INTO mad_ok_inf VALUES
              (1, TIMESTAMP '-infinity', TIMESTAMPTZ '-infinity', DATE '-infinity'),
              (1, TIMESTAMP 'infinity',  TIMESTAMPTZ 'infinity',  DATE 'infinity'),
              (2, TIMESTAMP '2020-01-01 00:00:00', TIMESTAMPTZ '2020-01-01 00:00:00+00', DATE '2020-01-01'),
              (2, TIMESTAMP 'infinity',  TIMESTAMPTZ 'infinity',  DATE 'infinity');
            """
        )
        con.execute("CHECKPOINT")
    finally:
        con.close()

    # P0-1 & P1-10: .tzdb DICT_FSST long strings (>512B, >4096B, AND >128 MiB multi-slice!)
    fsst_ref = base / "fsst_ref.duckdb"
    fcon = duckdb.connect(str(fsst_ref), config={"threads": "2"})
    try:
        # 2,400 distinct strings of ~63 KB each across 9,600 rows (25% cardinality => DICT_FSST)
        # => ~151 MiB decoded per RG (> 128 MiB multi-slice threshold in RunHybridLdLongBatchedHost
        # and ForEachHybridLdLongBatchHost!), plus s_med (~900B, >512B single-slice DICT_FSST).
        fcon.execute(
            """
            CREATE TABLE long_fsst AS
            SELECT i::INT AS id,
                   (i % 7)::INT AS grp,
                   'https://example.com/analytics/page_' || (i % 2400)::VARCHAR || '/' ||
                   repeat('segment=alpha&utm_source=google&category=news&region=europe&', 1050) ||
                   CASE WHEN (i % 2400) % 13 = 0 THEN 'NEEDLE_ALPHA_HIT_' || (i % 2400)::VARCHAR
                        WHEN (i % 2400) % 17 = 0 THEN 'NEEDLE_BETA_HIT_' || (i % 2400)::VARCHAR
                        ELSE 'TAIL_OK_' || (i % 2400)::VARCHAR END AS url,
                   'https://example.com/analytics/page_' || ((i + CASE WHEN i % 5 = 0 THEN 0 ELSE 1 END) % 2400)::VARCHAR || '/' ||
                   repeat('segment=alpha&utm_source=google&category=news&region=europe&', 1050) ||
                   CASE WHEN ((i + CASE WHEN i % 5 = 0 THEN 0 ELSE 1 END) % 2400) % 13 = 0 THEN 'NEEDLE_ALPHA_HIT_' || ((i + CASE WHEN i % 5 = 0 THEN 0 ELSE 1 END) % 2400)::VARCHAR
                        WHEN ((i + CASE WHEN i % 5 = 0 THEN 0 ELSE 1 END) % 2400) % 17 = 0 THEN 'NEEDLE_BETA_HIT_' || ((i + CASE WHEN i % 5 = 0 THEN 0 ELSE 1 END) % 2400)::VARCHAR
                        ELSE 'TAIL_OK_' || ((i + CASE WHEN i % 5 = 0 THEN 0 ELSE 1 END) % 2400)::VARCHAR END AS referer,
                   'https://med.example.com/p_' || (i % 1200)::VARCHAR || '/' ||
                   repeat('k=v&alpha=beta&gamma=delta&', 32) ||
                   CASE WHEN (i % 1200) % 11 = 0 THEN 'MED_NEEDLE_' || (i % 1200)::VARCHAR
                        ELSE 'MED_TAIL_' || (i % 1200)::VARCHAR END AS s_med
            FROM range(9600) t(i);
            """
        )
        fcon.execute("CHECKPOINT")
    finally:
        fcon.close()

    fsst_shell = base / "fsst_shell.duckdb"
    _export_companion_tzdb(fsst_ref, fsst_shell, "long_fsst", _GPU_DEVICE, rg_size=9600)

    return {"main": main_db, "fsst_ref": fsst_ref, "fsst_shell": fsst_shell}


def _run_tzdb_parity(
    ref_db: Path,
    shell_db: Path,
    sql: str,
    *,
    disable_specializations: bool,
    ctx: str,
    monkeypatch: pytest.MonkeyPatch,
) -> dict[str, Any]:
    cpu_con = duckdb.connect(str(ref_db), read_only=True, config={"threads": "2"})
    try:
        expected = cpu_con.execute(sql).fetchall()
    finally:
        cpu_con.close()

    if disable_specializations:
        monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", "1")
    else:
        monkeypatch.delenv("TENZZA_DISABLE_SPECIALIZATIONS", raising=False)

    gpu_con = tenzza.connect(
        str(shell_db),
        read_only=True,
        mode="gpu",
        device=_GPU_DEVICE,
        require_native=True,
    )
    try:
        if disable_specializations:
            gpu_con.execute("SET tenzza_disable_specializations = true")
        actual = gpu_con.execute(sql).fetchall()
        status = read_status(gpu_con)
    finally:
        gpu_con.close()

    _assert_zero_fallbacks(status, ctx)
    _assert_rows_equal(actual, expected, ctx)
    return status


@pytest.mark.parametrize("disable_specializations", [False, True], ids=["default", "no_spec"])
class TestR8ReviewP0AndP1Closures:
    def test_p0_1_hybrid_long_fsst_multislice_and_p1_10_indexed_cmp(
        self,
        r8_review_dbs: dict[str, Path],
        disable_specializations: bool,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        ref_db = r8_review_dbs["fsst_ref"]
        shell_db = r8_review_dbs["fsst_shell"]
        queries = [
            # Exercises RunHybridLdLongBatchedHost (>512B single-slice AND >4096B / >128 MiB multi-slice)
            "SELECT COUNT(*), SUM(id) FROM long_fsst WHERE s_med LIKE '%MED_NEEDLE_%'",
            "SELECT COUNT(*), SUM(id) FROM long_fsst WHERE url LIKE '%NEEDLE_ALPHA_HIT%'",
            "SELECT COUNT(*), SUM(id) FROM long_fsst WHERE regexp_matches(url, 'NEEDLE_(ALPHA|BETA)_HIT_[0-9]+')",
            # Exercises ForEachHybridLdLongBatchHost (fused multi-pred & STRLEN over >128 MiB multi-slice FSST)
            """
            SELECT grp, COUNT(*) AS c, SUM(STRLEN(url)) AS sum_len
            FROM long_fsst
            WHERE url LIKE '%NEEDLE_ALPHA_HIT%' OR url LIKE '%NEEDLE_BETA_HIT%'
            GROUP BY grp
            ORDER BY grp
            """,
            # Exercises P1-10: 2-col VARCHAR compare on indexed VARCHAR_NATIVE_REF (after selective filter)
            """
            SELECT COUNT(*) FILTER (WHERE url = referer) AS c_eq,
                   COUNT(*) FILTER (WHERE url < referer) AS c_lt,
                   COUNT(*) FILTER (WHERE url IS DISTINCT FROM referer) AS c_df
            FROM long_fsst
            WHERE id % 3 = 0
            """,
        ]
        for idx, sql in enumerate(queries):
            _run_tzdb_parity(
                ref_db,
                shell_db,
                sql,
                disable_specializations=disable_specializations,
                ctx=f"p0_1_p1_10_{idx}_ds={disable_specializations}",
                monkeypatch=monkeypatch,
            )

    def test_p0_2_stacked_projection_map_cse(
        self,
        r8_review_dbs: dict[str, Path],
        disable_specializations: bool,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        queries = [
            """
            WITH inner_p AS (
                SELECT id, keep_flag, sort_k, extra1, extra2,
                       string_split(s, ',') AS sp,
                       md5_number_lower(s) AS ml,
                       md5_number_upper(s) AS mu
                FROM cse_tbl
            )
            SELECT id, sp[1] AS s1, sp[2] AS s2, len(sp) AS slen, ml, mu
            FROM (
                SELECT id, keep_flag, sort_k, sp, ml, mu
                FROM inner_p
                WHERE keep_flag > 0
                ORDER BY sort_k DESC, id ASC
            ) t
            WHERE id % 2 = 0
            ORDER BY id
            """,
            """
            SELECT id, sp[3] AS s3, ml
            FROM (
                SELECT id, sp, ml
                FROM (
                    SELECT id, keep_flag, sort_k,
                           string_split(s, ',') AS sp,
                           md5_number_lower(s) AS ml
                    FROM cse_tbl
                ) a
                WHERE keep_flag >= 0
                ORDER BY sort_k ASC, id DESC
            ) b
            WHERE id < 100
            ORDER BY id
            """,
        ]
        for idx, sql in enumerate(queries):
            _run_parity(
                r8_review_dbs["main"],
                sql,
                disable_specializations=disable_specializations,
                ctx=f"p0_2_{idx}_ds={disable_specializations}",
                monkeypatch=monkeypatch,
            )

    def test_p0_3_partitioned_window_arg_orders(
        self,
        r8_review_dbs: dict[str, Path],
        disable_specializations: bool,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Outer filter AFTER the window so all 1.5M rows enter the window operator under 64 MiB
        # VRAM budget -> triggers TryExecutePartitionedWindowOnPreparedInput. secret_arg_ord is
        # referenced ONLY inside wexpr.arg_orders (not SELECT, not PARTITION BY, not OVER ORDER BY).
        sql = """
        SELECT id, mode_desc, argmin_asc
        FROM (
            SELECT id,
                   MODE(val_i ORDER BY secret_arg_ord DESC, id DESC) OVER (
                       PARTITION BY part_k
                   ) AS mode_desc,
                   ARG_MIN(val_i, tie_k ORDER BY secret_arg_ord ASC, id ASC) OVER (
                       PARTITION BY part_k
                   ) AS argmin_asc
            FROM win_arg_ord
        ) w
        WHERE id < 128
        ORDER BY id
        """
        _run_parity(
            r8_review_dbs["main"],
            sql,
            disable_specializations=disable_specializations,
            ctx=f"p0_3_ds={disable_specializations}",
            vram_budget_mb=64,
            monkeypatch=monkeypatch,
        )

    def test_p1_1_topn_distinct_agg_below_proj(
        self,
        r8_review_dbs: dict[str, Path],
        disable_specializations: bool,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        queries = [
            """
            SELECT k_int, COUNT(DISTINCT TRIM(title_s)) AS u_titles, COUNT(*) AS cnt
            FROM dist_topn_tbl
            WHERE active_flag
            GROUP BY k_int
            ORDER BY u_titles DESC, k_int ASC
            LIMIT 10
            """,
            """
            SELECT LOWER(TRIM(grp_s)) AS gk, COUNT(DISTINCT TRIM(title_s)) AS u_titles
            FROM dist_topn_tbl
            GROUP BY LOWER(TRIM(grp_s))
            ORDER BY u_titles DESC, gk ASC
            LIMIT 10
            """,
        ]
        for idx, sql in enumerate(queries):
            _run_parity(
                r8_review_dbs["main"],
                sql,
                disable_specializations=disable_specializations,
                ctx=f"p1_1_{idx}_ds={disable_specializations}",
                assert_zero_hsr=True,
                monkeypatch=monkeypatch,
            )

    def test_p1_2_signed_zero_fused_a4_local_and_rows(
        self,
        r8_review_dbs: dict[str, Path],
        disable_specializations: bool,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        queries = [
            # F2 fused A4 inline64: inline filter + inline agg MIN/MAX signed-zero
            """
            SELECT k_f64,
                   MIN(v_f64 + 0.0) AS mn_e,
                   MAX(v_f64 + 0.0) AS mx_e,
                   COUNT(*) AS c
            FROM sz_tbl
            WHERE flag = 1
            GROUP BY k_f64
            ORDER BY k_f64
            """,
            # F2 fused A4 inline128: 2-key (DOUBLE, INT) + inline filter + inline agg
            """
            SELECT k_f64, k_i32,
                   MIN(v_f64 * 1.0) AS mn_e,
                   MAX(v_f64 * 1.0) AS mx_e,
                   COUNT(*) AS c
            FROM sz_tbl
            WHERE flag = 1
            GROUP BY k_f64, k_i32
            ORDER BY k_f64, k_i32
            """,
            # A7 Bloom Top-K / local hash agg on FLOAT/DOUBLE keys (+0.0 first vs -0.0 first)
            """
            SELECT k_f64, COUNT(*) AS c
            FROM sz_pos_first
            GROUP BY k_f64
            ORDER BY c DESC, k_f64 ASC
            LIMIT 5
            """,
            """
            SELECT k_f32, k_i32, COUNT(*) AS c
            FROM sz_pos_first
            GROUP BY k_f32, k_i32
            ORDER BY c DESC, k_f32 ASC, k_i32 ASC
            LIMIT 5
            """,
            # A4InsertRowsKernel (multi-key incl. DOUBLE + VARCHAR) with filter
            """
            SELECT k_f64, k_i32, k_str, COUNT(*) AS c
            FROM sz_pos_first
            WHERE id >= 0
            GROUP BY k_f64, k_i32, k_str
            ORDER BY k_f64, k_i32, k_str
            """,
        ]
        for idx, sql in enumerate(queries):
            _run_parity(
                r8_review_dbs["main"],
                sql,
                disable_specializations=disable_specializations,
                ctx=f"p1_2_{idx}_ds={disable_specializations}",
                check_signed_zero=True,
                monkeypatch=monkeypatch,
            )

    def test_p1_3_timestamptz_dst_transitions(
        self,
        r8_review_dbs: dict[str, Path],
        disable_specializations: bool,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        for tz in ("America/New_York", "Asia/Kolkata"):
            sql = """
            SELECT id,
                   t1 + iv AS add_iv,
                   t2 - iv AS sub_iv,
                   date_diff('day', t1, t2) AS dd_day,
                   date_diff('hour', t1, t2) AS dd_hr,
                   date_diff('minute', t1, t2) AS dd_min,
                   date_diff('second', t1, t2) AS dd_sec,
                   date_diff('millisecond', t1, t2) AS dd_ms,
                   date_diff('microsecond', t1, t2) AS dd_us,
                   date_sub('day', t1, t2) AS ds_day,
                   date_sub('hour', t1, t2) AS ds_hr,
                   date_sub('minute', t1, t2) AS ds_min,
                   date_sub('second', t1, t2) AS ds_sec,
                   date_sub('millisecond', t1, t2) AS ds_ms,
                   date_sub('microsecond', t1, t2) AS ds_us
            FROM dst_tbl
            ORDER BY id
            """
            _run_parity(
                r8_review_dbs["main"],
                sql,
                disable_specializations=disable_specializations,
                ctx=f"p1_3_{tz}_ds={disable_specializations}",
                timezone=tz,
                assert_zero_hsr=True,
                monkeypatch=monkeypatch,
            )

    def test_p1_4_timezone_validation_and_valid_zones(
        self,
        r8_review_dbs: dict[str, Path],
        disable_specializations: bool,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Valid zones must run natively on GPU with exact parity.
        valid_sql = """
        SELECT id,
               timezone('UTC', ts) AS tz_utc,
               timezone('GMT', ts) AS tz_gmt,
               timezone('Etc/UTC', ts) AS tz_eutc,
               timezone('Etc/GMT+5', ts) AS tz_p5,
               timezone('Etc/GMT-8', ts) AS tz_m8,
               timezone('Etc/GMT+12', ts) AS tz_p12,
               timezone('Etc/GMT-14', ts) AS tz_m14,
               timezone('America/New_York', ts) AS tz_ny,
               make_timestamptz(yr, mo, dy, 12, 0, 0.0, 'Etc/GMT+5') AS mk_p5,
               make_timestamptz(yr, mo, dy, 12, 0, 0.0, 'Asia/Shanghai') AS mk_sh
        FROM tz_tbl
        ORDER BY id
        """
        _run_parity(
            r8_review_dbs["main"],
            valid_sql,
            disable_specializations=disable_specializations,
            ctx=f"p1_4_valid_ds={disable_specializations}",
            assert_zero_hsr=True,
            monkeypatch=monkeypatch,
        )

        # Invalid timezone strings must reject and raise NotImplementedException matching DuckDB CPU.
        if disable_specializations:
            monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", "1")
        else:
            monkeypatch.delenv("TENZZA_DISABLE_SPECIALIZATIONS", raising=False)
        for bad_tz in ("+05:30", "+5", "-08:00", "Z", "Etc/GMT+05", "Etc/GMT-08"):
            for sql in (
                f"SELECT timezone('{bad_tz}', ts) FROM tz_tbl",
                f"SELECT make_timestamptz(yr, mo, dy, 0, 0, 0.0, '{bad_tz}') FROM tz_tbl",
            ):
                cpu_con = duckdb.connect(
                    str(r8_review_dbs["main"]), read_only=True, config={"threads": "2"}
                )
                try:
                    with pytest.raises(duckdb.NotImplementedException):
                        cpu_con.execute(sql).fetchall()
                finally:
                    cpu_con.close()

                gpu_con = tenzza.connect(
                    str(r8_review_dbs["main"]),
                    read_only=True,
                    mode="auto",
                    device=_GPU_DEVICE,
                )
                try:
                    if disable_specializations:
                        gpu_con.execute("SET tenzza_disable_specializations = true")
                    with pytest.raises(duckdb.NotImplementedException):
                        gpu_con.execute(sql).fetchall()
                finally:
                    gpu_con.close()

    def test_p1_5_unicode_regex_4_defects(
        self,
        r8_review_dbs: dict[str, Path],
        disable_specializations: bool,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        sql = """
        SELECT id,
               regexp_matches(ch, '[0-Z]', 'i') AS m_0z,
               regexp_matches(ch, '[0-A]', 'i') AS m_0a,
               regexp_matches(ch, '[X-b]', 'i') AS m_xb,
               regexp_matches(ch, '[а-я]', 'i') AS m_cyr,
               length(regexp_replace(big_ascii, 'a', 'bb', 'g')) AS rep_a_len,
               length(regexp_replace(big_uni, 'а', 'бб', 'g')) AS rep_u_len,
               len(string_split_regex(sp, '')) AS sp_empty_len,
               string_split_regex(sp, '')[1] AS sp_empty_1,
               len(string_split_regex(sp, 'a*')) AS sp_astar_len,
               string_split_regex(sp, 'a*')[1] AS sp_astar_1,
               string_split_regex(sp, 'a*')[2] AS sp_astar_2,
               string_split_regex(sp, 'a*')[4] AS sp_astar_4,
               len(regexp_extract_all(sp, '(a)|(b)', 2)) AS ea_len,
               regexp_extract_all(sp, '(a)|(b)', 2)[1] AS ea_g2_1,
               regexp_extract(sp, '(a)|(b)', 2) AS ex_g2
        FROM regex_tbl
        ORDER BY id
        """
        _run_parity(
            r8_review_dbs["main"],
            sql,
            disable_specializations=disable_specializations,
            ctx=f"p1_5_ds={disable_specializations}",
            assert_zero_hsr=True,
            monkeypatch=monkeypatch,
        )

    def test_p1_6_format_and_printf_edge_cases(
        self,
        r8_review_dbs: dict[str, Path],
        disable_specializations: bool,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # printf() integer precision runs natively on GPU with host_scalar_rows == 0!
        printf_sql = """
        SELECT id,
               printf('%.5d', i_val) AS p5d,
               printf('%8.5d', i_val) AS p85d,
               printf('%08.5d', i_val) AS p085d,
               printf('%.0d', i_val) AS p0d,
               printf('%.5x', i_val) AS p5x,
               printf('%#.5x', i_val) AS pa5x,
               printf('%#.5o', i_val) AS pa5o,
               printf('%#.2o', i_val) AS pa2o,
               printf('%#.0o', i_val) AS pa0o,
               printf('%-8.5d', i_val) AS pl85d
        FROM fmt_tbl
        ORDER BY id
        """
        _run_parity(
            r8_review_dbs["main"],
            printf_sql,
            disable_specializations=disable_specializations,
            ctx=f"p1_6_printf_ds={disable_specializations}",
            assert_zero_hsr=True,
            monkeypatch=monkeypatch,
        )

        # format() generic float/decimal width matches DuckDB {fmt} shortest round-trip
        fmt_sql = """
        SELECT id,
               format('{:10}', d_val) AS fd,
               format('{:10}', f_val) AS ff,
               format('{:10}', dec_val) AS fdec
        FROM fmt_tbl
        ORDER BY id
        """
        _run_parity(
            r8_review_dbs["main"],
            fmt_sql,
            disable_specializations=disable_specializations,
            ctx=f"p1_6_format_ds={disable_specializations}",
            require_native=False,
            monkeypatch=monkeypatch,
        )

        # format() integer precision must raise InvalidInputException matching DuckDB CPU
        if disable_specializations:
            monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", "1")
        else:
            monkeypatch.delenv("TENZZA_DISABLE_SPECIALIZATIONS", raising=False)
        for bad_sql in (
            "SELECT format('{:.2}', i_val) FROM fmt_tbl WHERE i_val IS NOT NULL",
            "SELECT format('{:.2d}', i_val) FROM fmt_tbl WHERE i_val IS NOT NULL",
        ):
            gpu_con = tenzza.connect(
                str(r8_review_dbs["main"]),
                read_only=True,
                mode="auto",
                device=_GPU_DEVICE,
            )
            try:
                if disable_specializations:
                    gpu_con.execute("SET tenzza_disable_specializations = true")
                with pytest.raises(duckdb.InvalidInputException):
                    gpu_con.execute(bad_sql).fetchall()
            finally:
                gpu_con.close()

    def test_p1_7_temporal_4_edge_defects(
        self,
        r8_review_dbs: dict[str, Path],
        disable_specializations: bool,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        sql_extract = """
        SELECT id,
               EXTRACT('year' FROM ts_s1) AS ys,
               EXTRACT('epoch' FROM ts_s1) AS es,
               EXTRACT('year' FROM ts_ms1) AS yms,
               EXTRACT('epoch' FROM ts_ms1) AS ems,
               EXTRACT('year' FROM ts_ns1) AS yns,
               EXTRACT('epoch' FROM ts_ns1) AS ens
        FROM temp_edge_tbl
        ORDER BY id
        """
        _run_parity(
            r8_review_dbs["main"],
            sql_extract,
            disable_specializations=disable_specializations,
            ctx=f"p1_7_extract_ds={disable_specializations}",
            assert_zero_hsr=True,
            monkeypatch=monkeypatch,
        )

        sql_diff_sub = """
        SELECT id,
               date_diff('week', ts_s1, ts_s2) AS dw_s,
               date_diff('week', ts_ms1, ts_ms2) AS dw_ms,
               date_sub('month', ts_s1, ts_s2) AS dm_s,
               date_sub('month', ts_ms1, ts_ms2) AS dm_ms,
               date_sub('year', ts_s1, ts_s2) AS dy_s,
               date_sub('year', ts_ms1, ts_ms2) AS dy_ms,
               date_sub('quarter', ts_s1, ts_s2) AS dq_s
        FROM temp_edge_tbl
        WHERE id <= 5
        ORDER BY id
        """
        _run_parity(
            r8_review_dbs["main"],
            sql_diff_sub,
            disable_specializations=disable_specializations,
            ctx=f"p1_7_diff_sub_ds={disable_specializations}",
            assert_zero_hsr=True,
            monkeypatch=monkeypatch,
        )

        sql_ok_mk = """
        SELECT id, make_timestamptz(yr, mo, dy, hr, mi, sc, 'UTC') AS tstz
        FROM make_tstz_edge
        ORDER BY id
        """
        _run_parity(
            r8_review_dbs["main"],
            sql_ok_mk,
            disable_specializations=disable_specializations,
            ctx=f"p1_7_mk_ok_ds={disable_specializations}",
            assert_zero_hsr=True,
            monkeypatch=monkeypatch,
        )

        # make_timestamptz overflow must throw ConversionException natively on GPU
        if disable_specializations:
            monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", "1")
        else:
            monkeypatch.delenv("TENZZA_DISABLE_SPECIALIZATIONS", raising=False)
        gpu_con = tenzza.connect(
            str(r8_review_dbs["main"]),
            read_only=True,
            mode="gpu",
            device=_GPU_DEVICE,
            require_native=True,
        )
        try:
            if disable_specializations:
                gpu_con.execute("SET tenzza_disable_specializations = true")
            with pytest.raises(duckdb.ConversionException):
                gpu_con.execute(
                    "SELECT make_timestamptz(yr, mo, dy, hr, mi, sc, 'UTC') FROM make_tstz_bad"
                ).fetchall()
        finally:
            gpu_con.close()

    def test_p1_8_and_p1_9_ts_res_rounding_uhugeint_and_split_position(
        self,
        r8_review_dbs: dict[str, Path],
        disable_specializations: bool,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        sql = """
        SELECT id,
               CAST(ts_s_str AS TIMESTAMP_S) AS ts_s,
               CAST(ts_ms_str AS TIMESTAMP_MS) AS ts_ms,
               CAST(uh_ok AS UHUGEINT) AS uh_ok,
               TRY_CAST(uh_try AS UHUGEINT) AS uh_try,
               list_position(string_split(sp_s, sp_d), sp_n) AS pos
        FROM cast_ext_tbl
        ORDER BY id
        """
        _run_parity(
            r8_review_dbs["main"],
            sql,
            disable_specializations=disable_specializations,
            ctx=f"p1_8_p1_9_ds={disable_specializations}",
            assert_zero_hsr=True,
            monkeypatch=monkeypatch,
        )

    def test_p1_11_temporal_mad_infinity(
        self,
        r8_review_dbs: dict[str, Path],
        disable_specializations: bool,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # MAD('-infinity', 'infinity') and MAD('2020-01-01', 'infinity') succeed
        _run_parity(
            r8_review_dbs["main"],
            "SELECT grp, MAD(ts), MAD(tstz), MAD(d) FROM mad_ok_inf GROUP BY grp ORDER BY grp",
            disable_specializations=disable_specializations,
            ctx=f"p1_11_ok_ds={disable_specializations}",
            assert_zero_hsr=True,
            monkeypatch=monkeypatch,
        )

        # MAD(TIMESTAMP|TIMESTAMPTZ|DATE 'infinity', 'infinity') throws OutOfRangeException
        if disable_specializations:
            monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", "1")
        else:
            monkeypatch.delenv("TENZZA_DISABLE_SPECIALIZATIONS", raising=False)
        for col in ("ts", "tstz", "d"):
            gpu_con = tenzza.connect(
                str(r8_review_dbs["main"]),
                read_only=True,
                mode="gpu",
                device=_GPU_DEVICE,
                require_native=True,
            )
            try:
                if disable_specializations:
                    gpu_con.execute("SET tenzza_disable_specializations = true")
                with pytest.raises(duckdb.OutOfRangeException):
                    gpu_con.execute(f"SELECT MAD({col}) FROM mad_pos_inf").fetchall()
            finally:
                gpu_con.close()
