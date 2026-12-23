# SPDX-License-Identifier: Apache-2.0
"""TDD Regression Suite for All 11 R7 Review Findings (P0-1..P0-7 + P1-1..P1-4).

Tests exact DuckDB 1.3.0 CPU parity (inline `config={"threads": "2"}`) in BOTH
Default mode and `TENZZA_DISABLE_SPECIALIZATIONS=1` (DS=1), plus `host_scalar_rows == 0`
on all GPU-native paths, multi-segment DICT_FSST `DictFsstWriteXformEntryKernel`, and
`projection_ids`-reordered / residual-filtered `TryStoreFilteredCountStar`.
"""

from __future__ import annotations

import datetime
from decimal import Decimal
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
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
    reason="R7 review regression suite requires a CUDA or ROCm/HIP GPU",
)


def _extract_host_scalar_rows(status: dict[str, Any]) -> int:
    msg = str(status.get("support_message") or "")
    m = re.search(r"host_scalar_rows=(\d+)", msg)
    return int(m.group(1)) if m else 0


def _values_equal(av: Any, ev: Any) -> bool:
    if av is None or ev is None:
        return av is None and ev is None
    if isinstance(av, float) and isinstance(ev, float):
        if math.isnan(av) and math.isnan(ev):
            return True
        if math.isinf(av) and math.isinf(ev):
            return (av > 0) == (ev > 0)
        return math.isclose(av, ev, rel_tol=1e-9, abs_tol=1e-9)
    if isinstance(av, Decimal) and isinstance(ev, Decimal):
        return av == ev
    if isinstance(av, (bytes, bytearray)) and isinstance(ev, (bytes, bytearray)):
        return bytes(av) == bytes(ev)
    if isinstance(av, datetime.datetime) and isinstance(ev, datetime.datetime):
        if av.tzinfo is not None and ev.tzinfo is not None:
            return av.astimezone(datetime.timezone.utc) == ev.astimezone(datetime.timezone.utc)
        return av == ev
    return av == ev


def _assert_rows_equal(
    actual: list[tuple[Any, ...]],
    expected: list[tuple[Any, ...]],
    ctx: str,
) -> None:
    assert len(actual) == len(expected), (
        f"{ctx}: row count mismatch {len(actual)} != {len(expected)}\n"
        f"actual={actual[:10]}\nexpected={expected[:10]}"
    )
    for idx, (a_row, e_row) in enumerate(zip(actual, expected)):
        assert len(a_row) == len(e_row), f"{ctx}: row {idx} width mismatch"
        for ci, (av, ev) in enumerate(zip(a_row, e_row)):
            assert _values_equal(av, ev), f"{ctx}: row {idx} col {ci}: {av!r} != {ev!r}"


def _run_parity(
    gpu_con: Any,
    cpu_con: duckdb.DuckDBPyConnection,
    sql: str,
    ctx: str,
    *,
    require_zero_host: bool = True,
) -> dict[str, Any]:
    exp = cpu_con.execute(sql).fetchall()
    act = gpu_con.execute(sql).fetchall()
    _assert_rows_equal(act, exp, ctx)
    st = tenzza.status(gpu_con)
    assert st.get("selected_engine") == "tenzza", f"{ctx}: expected tenzza, got {st!r}"
    assert st.get("cpu_fallback_executions", 0) == 0, f"{ctx}: CPU fallback: {st!r}"
    if require_zero_host:
        hsr = _extract_host_scalar_rows(st)
        assert hsr == 0, f"{ctx}: expected host_scalar_rows == 0, got {hsr} ({st!r})"
    return st


def _open_pair(
    db_pair: tuple[Path, Path], disable_spec: bool
) -> tuple[Any, duckdb.DuckDBPyConnection]:
    gpu_db, cpu_db = db_pair
    prev = os.environ.get("TENZZA_DISABLE_SPECIALIZATIONS")
    if disable_spec:
        os.environ["TENZZA_DISABLE_SPECIALIZATIONS"] = "1"
    else:
        os.environ.pop("TENZZA_DISABLE_SPECIALIZATIONS", None)
    try:
        gpu_con = tenzza.connect(
            str(gpu_db), mode="auto", device=_GPU_DEVICE, cpu_threads=2
        )
    finally:
        if prev is None:
            os.environ.pop("TENZZA_DISABLE_SPECIALIZATIONS", None)
        else:
            os.environ["TENZZA_DISABLE_SPECIALIZATIONS"] = prev
    cpu_con = duckdb.connect(str(cpu_db), read_only=True, config={"threads": "2"})
    return gpu_con, cpu_con


def _create_shell_and_tzdb(
    ref_db: Path, shell_db: Path, table_name: str, rg_size: int = 16384
) -> Path:
    ref = duckdb.connect(str(ref_db), read_only=True, config={"threads": "2"})
    try:
        cols = ref.execute(f"DESCRIBE {table_name}").fetchall()
        col_defs = ", ".join(
            f'"{c[0]}" {c[1]}' + (" NOT NULL" if c[2] == "NO" else "") for c in cols
        )
    finally:
        ref.close()

    sh = duckdb.connect(str(shell_db), config={"threads": "2"})
    try:
        sh.execute(f"CREATE TABLE {table_name} ({col_defs})")
        sh.execute("CHECKPOINT")
    finally:
        sh.close()

    tzdb_path = shell_db.with_suffix(".tzdb")
    writer = tenzza.connect(str(ref_db), mode="auto", device=_GPU_DEVICE, cpu_threads=2)
    try:
        writer.execute(
            f"COPY (SELECT * FROM {table_name}) TO '{tzdb_path}' "
            f"(FORMAT tenzza, RG_SIZE {rg_size})"
        )
    finally:
        writer.close()
    return tzdb_path


@pytest.fixture(scope="module")
def scalar_db(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    base = tmp_path_factory.mktemp("r7_review_scalar")
    db_path = base / "scalar.duckdb"
    cpu_path = base / "scalar_cpu.duckdb"
    con = duckdb.connect(str(db_path), config={"threads": "2"})
    try:
        con.execute("""
            CREATE TABLE t_cast (
                id INTEGER,
                s_dec VARCHAR,
                s_huge VARCHAR,
                s_tstz VARCHAR,
                s_tstz_named VARCHAR
            );
            INSERT INTO t_cast VALUES
                (1,  '1e5',            '1_000',                                   '2024-6-1',                       '2024-06-01 12:00:00 America/New_York'),
                (2,  '1_000.5',        '1_000_000',                               '2024-06-01 9:05:00',             '2024-06-01 12:00:00 UTC'),
                (3,  '1.23e-2',        '1e5',                                     '2024-6-1 9:5:3',                 '2024-06-01 12:00:00+02:00'),
                (4,  '1.005',          '1e1_0',                                   '2024-06-01 24:00:00',            '2024-6-1'),
                (5,  '-1.005',         '12.5',                                    '2024-06-01 24:00:01',            'infinity'),
                (6,  '1_000.5e2',      '-12.5',                                   'infinity',                       '-infinity'),
                (7,  '  -0.00  ',      '170141183460469231731687303715884105727', '-infinity',                      '2024-06-01 00:00:00+16:00'),
                (8,  'not-a-decimal',  '-170141183460469231731687303715884105728','epoch',                          '2024-06-01 12:00:00 GMT'),
                (9,  '0.0',            '0xff',                                    '2024-06-01 12:00:00 UTC',        'not-a-ts'),
                (10, NULL,             NULL,                                      '2024-06-01 12:00:00Z',           NULL),
                (11, '99999999999999999999999999.99', 'not-huge',                 '2024-06-01 12:00:00z',           '2024-06-01 09:05:00Z'),
                (12, '-12345678901234567890.12', '0',                             '2024-06-01 12:00:00.1234569+05', '2024-06-01 24:00:00.000000'),
                (13, '1.0',            '1',                                       '2024-06-01' || chr(9) || '12:00:00',       '2024-06-01 12:00:00 +02:30'),
                (14, '2.0',            '2',                                       '2024-06-01 12:00:00+023015',               '2024-06-01 12:00:00+02:30:15'),
                (15, '3.0',            '3',                                       '2024-06-01 12:00:00+0230:15',              '2024-06-01 12:00:00+0230'),
                (16, '4.0',            '4',                                       '2024-06-01 12:00:00+02:3015',              '2024-06-01 12:00:00  America/New_York'),
                (17, '5.0',            '5',                                       '2024-06-01 12:00:00  UTC',                 '2024-06-01 12:00:00' || chr(9) || 'America/New_York'),
                (18, '6.0',            '6',                                       '2024-06-01 12:00:00' || chr(9) || 'UTC',   '2024-06-01 12:00:00+02:');
        """)

        con.execute("""
            CREATE TABLE t_fmt (
                id INTEGER,
                d10 DECIMAL(10, 2),
                d25 DECIMAL(25, 2),
                d3  DECIMAL(10, 3),
                u64 UBIGINT,
                u32 UINTEGER,
                i32 INTEGER,
                h128 HUGEINT,
                uh128 UHUGEINT
            );
            INSERT INTO t_fmt VALUES
                (1,  12.30,  12345678901234567890.00, -12.345, 18446744073709551615, 4294967295, 70000,  42,   42),
                (2,  12.00,  0.00,                    0.000,   0,                    0,          300,    -1,   0),
                (3,  0.00,   -98765432109876543.25,   1.500,   42,                   12345,      -70000, 0,    100),
                (4,  NULL,   NULL,                    NULL,    NULL,                 NULL,       NULL,   NULL, NULL);
        """)

        con.execute("""
            CREATE TABLE t_hash_iv (
                id INTEGER,
                iv INTERVAL
            );
            INSERT INTO t_hash_iv VALUES
                (1, INTERVAL '-1 year -2 days -3 microseconds'),
                (2, INTERVAL '-1 month'),
                (3, INTERVAL '-1 day'),
                (4, INTERVAL '1 year 2 days 3 microseconds'),
                (5, INTERVAL '0 seconds'),
                (6, NULL);
        """)

        con.execute("""
            CREATE TABLE t_sim (
                id INTEGER,
                s VARCHAR
            );
            INSERT INTO t_sim VALUES
                (1, 'a\nb'),
                (2, 'axb'),
                (3, 'a'),
                (4, ']'),
                (5, 'x'),
                (6, '^'),
                (7, NULL);
        """)

        con.execute("""
            CREATE TABLE t_path_strp (
                id INTEGER,
                p VARCHAR,
                ts_ws VARCHAR,
                ts_ampm VARCHAR
            );
            INSERT INTO t_path_strp VALUES
                (1,  '/',       '2024-06-01   ',        '2024-06-01 12 AM'),
                (2,  '//',      '2024-06-02\t ',        '2024-06-01 12 PM'),
                (3,  '///',     '2024-06-03',           '2024-06-01 00 PM'),
                (4,  '////',    '2024-06-04 trailing',  '2024-06-01 13 PM'),
                (5,  '/a',      '2024-06-05  \n',       '2024-06-01 13 AM'),
                (6,  '/a/b',    NULL,                   '2024-06-01 01 PM'),
                (7,  '///a',    '2024-06-07   ',        '2024-06-01 00 AM'),
                (8,  'a///b',   '2024-06-08',           NULL),
                (9,  'a/b/',    'bad',                  '2024-06-01 23 PM'),
                (10, 'plain',   '2024-06-10 ',          '2024-06-01 11 AM'),
                (11, '',        '2024-06-11',           '2024-06-01 05 PM'),
                (12, NULL,      NULL,                   NULL);
        """)

        con.execute("""
            CREATE TABLE t_gr (
                id INTEGER,
                s VARCHAR,
                off BIGINT,
                ln BIGINT
            );
            INSERT INTO t_gr VALUES
                (1,  'ébc', 5,  -3),
                (2,  'ébc', 10, -2),
                (3,  'ébc', 5,  -1),
                (4,  'ébc', 5,  -2),
                (5,  'ébc', 5,  -4),
                (6,  'abc', 5,  -3),
                (7,  'abc', 10, -2),
                (8,  'ébc', -3, -1),
                (9,  'ébc', -4, -1),
                (10, 'ébc', -2, -1),
                (11, 'ébc', 0,   2),
                (12, 'ébc', 1,   0),
                (13, NULL,  5,  -3);
        """)

        con.execute("""
            CREATE TABLE t_math (
                id INTEGER,
                n_i32 INTEGER,
                n_i16 SMALLINT,
                ts TIMESTAMP,
                sec_d DOUBLE,
                ms_d DOUBLE
            );
            INSERT INTO t_math VALUES
                (1, -2, -1, TIMESTAMP '2024-01-01 00:00:00',  0.0000005,  0.0005),
                (2,  0,  0, TIMESTAMP '2024-01-01 00:00:00',  0.0000015,  0.0015),
                (3,  1,  1, TIMESTAMP '2024-01-01 00:00:00',  0.0000025,  0.0025),
                (4,  5,  6, TIMESTAMP '2024-01-01 00:00:00', -0.0000005, -0.0005),
                (5, 10, 12, TIMESTAMP '2024-01-01 00:00:00', -0.0000015, -0.0015),
                (6, 20, 20, TIMESTAMP '2024-01-01 00:00:00', -0.0000025, -0.0025),
                (7, 33, 33, TIMESTAMP '2024-06-15 12:34:56',  1.2500005,  1.5005),
                (8, NULL, NULL, NULL, NULL, NULL);
        """)

        con.execute("""
            CREATE TABLE t_tz (
                id INTEGER,
                ts_utc TIMESTAMPTZ,
                ts_local TIMESTAMP
            );
            INSERT INTO t_tz VALUES
                (1, TIMESTAMPTZ '1986-07-01 00:00:00+00', TIMESTAMP '1986-07-01 09:00:00'),
                (2, TIMESTAMPTZ '1986-01-15 00:00:00+00', TIMESTAMP '1986-01-15 08:00:00'),
                (3, TIMESTAMPTZ '1949-07-01 00:00:00+00', TIMESTAMP '1949-07-01 10:00:00'),
                (4, TIMESTAMPTZ '1900-01-01 00:00:00+00', TIMESTAMP '1900-01-01 08:05:43'),
                (5, TIMESTAMPTZ '2024-06-01 00:00:00+00', TIMESTAMP '2024-06-01 08:00:00'),
                (6, TIMESTAMPTZ '2024-12-15 12:30:45+00', TIMESTAMP '2024-12-15 20:30:45'),
                (7, NULL, NULL);
        """)
        con.execute("CHECKPOINT")
    finally:
        con.close()
    shutil.copy2(db_path, cpu_path)
    return db_path, cpu_path


@pytest.fixture(scope="module")
def dict_fsst_tzdb_pair(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    base = tmp_path_factory.mktemp("r7_review_dict_fsst")
    ref_db = base / "ref.duckdb"
    shell_db = base / "shell.duckdb"

    con = duckdb.connect(str(ref_db), config={"threads": "2"})
    try:
        # 16 segments x 16,384 rows = 262,144 rows.
        # Each segment has distinct repetitive wide strings (60-110B) so every segment builds
        # a distinct FSST symbol table and compacts to DICT_FSST on GPU (stressing multi-segment
        # DictFsstWriteXformEntryKernel & FsstEvalTileKernel SMEM reloads).
        con.execute("""
            CREATE TABLE df_tbl AS
            SELECT
                i::INTEGER AS id,
                ((i % 97) - 48)::INTEGER AS score,
                CASE
                    WHEN i % 41 = 0 THEN NULL
                    ELSE 'seg_' || ((i // 16384)::VARCHAR) || '_tag_' || ((i % 13)::VARCHAR)
                END AS tag,
                CASE
                    WHEN i % 53 = 0 THEN NULL
                    ELSE 'https://cdn-seg' || ((i // 16384)::VARCHAR)
                         || '.example.org/AlphaBetaGamma/Seg' || ((i // 16384)::VARCHAR)
                         || '/Item_' || ((i % 29)::VARCHAR)
                         || '/Path_' || repeat(chr((65 + ((i // 16384 + i % 7) % 26))::INTEGER), 24)
                         || '_' || ((i % 19)::VARCHAR)
                END AS url
            FROM range(262144) t(i);
        """)
        con.execute("CHECKPOINT")
    finally:
        con.close()

    _create_shell_and_tzdb(ref_db, shell_db, "df_tbl", rg_size=16384)
    return shell_db, ref_db


@pytest.mark.parametrize("disable_spec", [False, True], ids=["default", "ds1"])
def test_p0_1_dict_fsst_multi_segment_xform_and_pred(
    dict_fsst_tzdb_pair: tuple[Path, Path], disable_spec: bool
) -> None:
    gpu_con, cpu_con = _open_pair(dict_fsst_tzdb_pair, disable_spec)
    try:
        queries = [
            "SELECT COUNT(*), COUNT(LOWER(url)), SUM(LENGTH(LOWER(url))) FROM df_tbl",
            "SELECT id, LOWER(url), UPPER(url), SUBSTRING(url, 9, 28), LEFT(url, 22), RIGHT(url, 18) "
            "FROM df_tbl WHERE id % 4096 IN (0, 17, 53, 1024, 4095) ORDER BY id",
            "SELECT COUNT(*) FROM df_tbl WHERE url LIKE '%AlphaBetaGamma/Seg12%'",
            "SELECT COUNT(*) FROM df_tbl WHERE LOWER(url) LIKE '%seg7%item_11%'",
            "SELECT LEFT(UPPER(url), 26) AS k, COUNT(*) AS c FROM df_tbl GROUP BY 1 ORDER BY 2 DESC, 1 LIMIT 20",
        ]
        for idx, sql in enumerate(queries):
            _run_parity(gpu_con, cpu_con, sql, f"p0_1_ds{int(disable_spec)}_q{idx}")
    finally:
        gpu_con.close()
        cpu_con.close()


@pytest.mark.parametrize("disable_spec", [False, True], ids=["default", "ds1"])
def test_p0_2_filtered_count_star_residual_and_column_resolution(
    dict_fsst_tzdb_pair: tuple[Path, Path], disable_spec: bool
) -> None:
    gpu_con, cpu_con = _open_pair(dict_fsst_tzdb_pair, disable_spec)
    try:
        queries = [
            # Single pushed VARCHAR ExpressionFilter on column index 3 (url) with earlier cols unused.
            "SELECT COUNT(*) FROM df_tbl "
            "WHERE contains(regexp_replace(url, '[0-9]+', 'NUM'), 'NUM')",
            # Pushed VARCHAR ExpressionFilter PLUS residual multi-column predicate (must NOT drop residual!).
            "SELECT COUNT(*) FROM df_tbl "
            "WHERE contains(regexp_replace(url, 'Item_[0-9]+', 'MATCH'), 'MATCH') "
            "AND (id % 5 = 0) AND (score > 0)",
            # Pushed ExpressionFilter on tag (col 2) + residual predicate on url (col 3) & score (col 1).
            "SELECT COUNT(*) FROM df_tbl "
            "WHERE contains(regexp_replace(tag, 'seg_[0-9]+', 'S'), 'S_tag_3') "
            "AND score + (id % 7) > 10",
            # Reordered projection subquery before COUNT(*).
            "SELECT COUNT(*) FROM (SELECT url, score, id FROM df_tbl) sub "
            "WHERE contains(regexp_replace(url, 'Seg1[0-5]', 'HI'), 'HI') AND score >= -10",
        ]
        for idx, sql in enumerate(queries):
            _run_parity(gpu_con, cpu_con, sql, f"p0_2_ds{int(disable_spec)}_q{idx}")
    finally:
        gpu_con.close()
        cpu_con.close()


@pytest.mark.parametrize("disable_spec", [False, True], ids=["default", "ds1"])
def test_p0_3_fixed_tz_and_historical_dst_lmt_parity(
    scalar_db: Path, disable_spec: bool
) -> None:
    gpu_con, cpu_con = _open_pair(scalar_db, disable_spec)
    try:
        # 1. Historical DST & LMT in Asia/Shanghai (1986 DST +09, 1900 LMT +08:05:43) & Asia/Tokyo (1949 DST +10).
        for tz in ("Asia/Shanghai", "Asia/Tokyo"):
            gpu_con.execute(f"SET TimeZone='{tz}'")
            cpu_con.execute(f"SET TimeZone='{tz}'")
            for idx, sql in enumerate([
                "SELECT id, CAST(ts_utc AS TIMESTAMP), CAST(ts_utc AS DATE) FROM t_tz ORDER BY id",
                "SELECT id, strftime(ts_utc, '%Y-%m-%d %H:%M:%S') FROM t_tz ORDER BY id",
                "SELECT id, CAST(ts_local AS TIMESTAMPTZ) FROM t_tz WHERE id IN (1, 2, 3, 5, 6, 7) ORDER BY id",
            ]):
                _run_parity(gpu_con, cpu_con, sql, f"p0_3_{tz}_ds{int(disable_spec)}_q{idx}")
            # Formatted VARCHAR / %z with historical DST must match DuckDB 1.3.0 exactly.
            for idx, sql in enumerate([
                "SELECT id, CAST(ts_utc AS VARCHAR) FROM t_tz ORDER BY id",
                "SELECT id, strftime(ts_utc, '%Y-%m-%d %H:%M:%S %z') FROM t_tz ORDER BY id",
            ]):
                _run_parity(
                    gpu_con, cpu_con, sql, f"p0_3_{tz}_fmt_ds{int(disable_spec)}_q{idx}",
                    require_zero_host=False,
                )

        # 2. Constant-offset Etc/GMT±N POSIX inverted sign & %Z semantics.
        for tz in ("Etc/GMT+8", "Etc/GMT-8", "Etc/GMT+12", "Etc/GMT-14", "Etc/UTC", "Etc/UCT", "Etc/GMT+0"):
            gpu_con.execute(f"SET TimeZone='{tz}'")
            cpu_con.execute(f"SET TimeZone='{tz}'")
            _run_parity(
                gpu_con, cpu_con,
                "SELECT id, CAST(ts_utc AS TIMESTAMP), CAST(ts_utc AS DATE), "
                "strftime(ts_utc, '%Y-%m-%d %H:%M:%S %z') FROM t_tz ORDER BY id",
                f"p0_3_etc_{tz}_ds{int(disable_spec)}",
            )
            _run_parity(
                gpu_con, cpu_con,
                "SELECT id, strftime(ts_utc, '%Z') FROM t_tz ORDER BY id",
                f"p0_3_etc_pctZ_{tz}_ds{int(disable_spec)}",
                require_zero_host=(tz in ("Etc/UTC",)),
            )
    finally:
        gpu_con.close()
        cpu_con.close()


@pytest.mark.parametrize("disable_spec", [False, True], ids=["default", "ds1"])
def test_p0_4_try_cast_varchar_dec128_hugeint_tstz(
    scalar_db: Path, disable_spec: bool
) -> None:
    gpu_con, cpu_con = _open_pair(scalar_db, disable_spec)
    try:
        gpu_con.execute("SET TimeZone='UTC'")
        cpu_con.execute("SET TimeZone='UTC'")
        _run_parity(
            gpu_con, cpu_con,
            "SELECT id, TRY_CAST(s_dec AS DECIMAL(28, 2)), TRY_CAST(s_dec AS DECIMAL(28, 4)), "
            "TRY_CAST(s_huge AS HUGEINT) FROM t_cast ORDER BY id",
            f"p0_4_num_ds{int(disable_spec)}",
        )
        _run_parity(
            gpu_con, cpu_con,
            "SELECT id, TRY_CAST(s_tstz AS TIMESTAMPTZ) FROM t_cast ORDER BY id",
            f"p0_4_tstz_gpu_ds{int(disable_spec)}",
        )
        # Named timezone / +16:00 / whitespace-before-offset syntax must NOT silently return NULL;
        # delegates cleanly to DuckDB!
        _run_parity(
            gpu_con, cpu_con,
            "SELECT id, TRY_CAST(s_tstz_named AS TIMESTAMPTZ) FROM t_cast ORDER BY id",
            f"p0_4_tstz_named_ds{int(disable_spec)}",
            require_zero_host=False,
        )
        # Whitespace before short numeric offset ('2024-06-01 12:00:00 +02') throws
        # NotImplementedException (Unknown TimeZone '+02') in DuckDB 1.3.0 even inside TRY_CAST.
        for con_x in (cpu_con, gpu_con):
            with pytest.raises(duckdb.NotImplementedException):
                con_x.execute(
                    "SELECT TRY_CAST(CASE WHEN id = 1 THEN '2024-06-01 12:00:00 +02' "
                    "ELSE s_tstz END AS TIMESTAMPTZ) FROM t_cast"
                ).fetchall()
    finally:
        gpu_con.close()
        cpu_con.close()


@pytest.mark.parametrize("disable_spec", [False, True], ids=["default", "ds1"])
def test_p0_5_format_decimal_and_printf_specifiers(
    scalar_db: Path, disable_spec: bool
) -> None:
    gpu_con, cpu_con = _open_pair(scalar_db, disable_spec)
    try:
        _run_parity(
            gpu_con, cpu_con,
            "SELECT id, format('{}', d10), format('{}', d25), format('v={}', d3), "
            "printf('%d', u64), printf('%i', u64), printf('%d', u32), printf('%u', u64) "
            "FROM t_fmt ORDER BY id",
            f"p0_5_gpu_ds{int(disable_spec)}",
        )
        _run_parity(
            gpu_con, cpu_con,
            "SELECT id, printf('%hd', i32), printf('%hhd', i32), "
            "printf('%hu', i32), printf('%hhu', i32) FROM t_fmt ORDER BY id",
            f"p0_5_short_mods_ds{int(disable_spec)}",
            require_zero_host=False,
        )
        for bad_sql in (
            "SELECT printf('%d', h128) FROM t_fmt WHERE id = 1",
            "SELECT printf('%u', uh128) FROM t_fmt WHERE id = 1",
        ):
            with pytest.raises(duckdb.InvalidInputException):
                cpu_con.execute(bad_sql).fetchall()
            with pytest.raises(duckdb.InvalidInputException):
                gpu_con.execute(bad_sql).fetchall()
    finally:
        gpu_con.close()
        cpu_con.close()


@pytest.mark.parametrize("disable_spec", [False, True], ids=["default", "ds1"])
def test_p0_6_hash_null_null_and_negative_interval(
    scalar_db: Path, disable_spec: bool
) -> None:
    gpu_con, cpu_con = _open_pair(scalar_db, disable_spec)
    try:
        _run_parity(
            gpu_con, cpu_con,
            "SELECT id, HASH(NULL), HASH(NULL, NULL), HASH(NULL, NULL, NULL), "
            "HASH(iv), HASH(iv, NULL) FROM t_hash_iv ORDER BY id",
            f"p0_6_hash_ds{int(disable_spec)}",
        )
        # Explicit hex spot-checks against DuckDB 1.3.0 reference values.
        row = gpu_con.execute(
            "SELECT HASH(NULL, NULL), HASH(INTERVAL '-1 year -2 days -3 microseconds') "
            "FROM t_hash_iv WHERE id = 1"
        ).fetchone()
        assert row == (0xFCBE93F69915E605, 0x54F010DD37E0AEE6)
    finally:
        gpu_con.close()
        cpu_con.close()


@pytest.mark.parametrize("disable_spec", [False, True], ids=["default", "ds1"])
def test_p0_7_similar_to_newline_and_bracket_class(
    scalar_db: Path, disable_spec: bool
) -> None:
    gpu_con, cpu_con = _open_pair(scalar_db, disable_spec)
    try:
        _run_parity(
            gpu_con, cpu_con,
            "SELECT id, s SIMILAR TO 'a_b', s SIMILAR TO 'a%b', s NOT SIMILAR TO 'a_b', "
            "s SIMILAR TO '[]a]', s SIMILAR TO '[^]a]', s SIMILAR TO '[^^]' "
            "FROM t_sim ORDER BY id",
            f"p0_7_similar_ds{int(disable_spec)}",
        )
    finally:
        gpu_con.close()
        cpu_con.close()


def test_p1_1_no_phantom_vram_reclaim_under_tight_budget(
    dict_fsst_tzdb_pair: tuple[Path, Path],
) -> None:
    shell_db, ref_db = dict_fsst_tzdb_pair
    code = f"""
import duckdb, tenzza
cpu = duckdb.connect({str(ref_db)!r}, read_only=True, config={{"threads": "2"}})
gpu = tenzza.connect({str(shell_db)!r}, mode="auto", device={_GPU_DEVICE!r}, cpu_threads=2)
try:
    for q in [
        "SELECT SUM(id), SUM(score), COUNT(*) FROM df_tbl WHERE score > 0",
        "SELECT id % 17, COUNT(*), SUM(score) FROM df_tbl GROUP BY 1 ORDER BY 1",
        "SELECT COUNT(*) FROM df_tbl WHERE url LIKE '%Seg10%' AND score < 20",
    ]:
        assert gpu.execute(q).fetchall() == cpu.execute(q).fetchall()
finally:
    gpu.close()
    cpu.close()
"""
    env = dict(os.environ)
    env["TENZZA_VRAM_BUDGET_MB"] = "256"
    env["PYTHONPATH"] = f"{PROJECT_ROOT}:{PROJECT_ROOT / 'python'}"
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"


@pytest.mark.parametrize("disable_spec", [False, True], ids=["default", "ds1"])
def test_p1_2_parse_dirpath_and_try_strptime(
    scalar_db: Path, disable_spec: bool
) -> None:
    gpu_con, cpu_con = _open_pair(scalar_db, disable_spec)
    try:
        _run_parity(
            gpu_con, cpu_con,
            "SELECT id, parse_dirpath(p), parse_dirname(p), parse_filename(p), "
            "try_strptime(ts_ws, '%Y-%m-%d'), "
            "try_strptime(ts_ampm, '%Y-%m-%d %H %p'), "
            "try_strptime(ts_ampm, '%Y-%m-%d %I %p') "
            "FROM t_path_strp ORDER BY id",
            f"p1_2_path_strp_ds{int(disable_spec)}",
        )
    finally:
        gpu_con.close()
        cpu_con.close()


@pytest.mark.parametrize("disable_spec", [False, True], ids=["default", "ds1"])
def test_p1_3_substring_grapheme_edge_cases(
    scalar_db: Path, disable_spec: bool
) -> None:
    gpu_con, cpu_con = _open_pair(scalar_db, disable_spec)
    try:
        _run_parity(
            gpu_con, cpu_con,
            "SELECT id, substring_grapheme(s, off, ln), "
            "substring_grapheme('ébc', 5, -3), substring_grapheme('ébc', 10, -2) "
            "FROM t_gr ORDER BY id",
            f"p1_3_substr_gr_ds{int(disable_spec)}",
        )
    finally:
        gpu_con.close()
        cpu_con.close()


@pytest.mark.parametrize("disable_spec", [False, True], ids=["default", "ds1"])
def test_p1_4_factorial_width_and_to_seconds_rounding(
    scalar_db: tuple[Path, Path], disable_spec: bool
) -> None:
    gpu_con, cpu_con = _open_pair(scalar_db, disable_spec)
    try:
        for idx, sql in enumerate([
            "SELECT id, factorial(n_i32), factorial(n_i16) FROM t_math ORDER BY id",
            "SELECT id, ts + to_seconds(sec_d) FROM t_math ORDER BY id",
            "SELECT id, ts - to_seconds(sec_d) FROM t_math ORDER BY id",
            "SELECT id, ts + to_milliseconds(ms_d) FROM t_math ORDER BY id",
        ]):
            _run_parity(gpu_con, cpu_con, sql, f"p1_4_math_ds{int(disable_spec)}_q{idx}")
    finally:
        gpu_con.close()
        cpu_con.close()
