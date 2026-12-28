# SPDX-License-Identifier: LicenseRef-MITNAR-1.0
"""Regressions for dynamic VARCHAR temporal units in date_part, date_diff, and date_sub."""

import os
from pathlib import Path
import re
import shutil

import duckdb
import pytest

import tenzza
from tenzza._probe import detect_gpu_device

_HOST_ROWS_RE = re.compile(r"host_(?:scalar|projection|sort)_rows=[1-9]")


def _gpu_device() -> str:
    device = os.environ.get("TENZZA_TEST_DEVICE") or detect_gpu_device()
    if not device or device == "cpu":
        pytest.skip("GPU required")
    return device


def _skip_on_apple_metal(device: str) -> None:
    if device == "metal":
        pytest.skip("Dynamic VARCHAR date_part/date_diff/date_sub guarded off on Apple Metal")


@pytest.fixture(scope="module")
def source_cache(tmp_path_factory):
    return tmp_path_factory.mktemp("dynamic_temporal_units"), {}


def _build_duckdb_source(root: Path, tag: str, create_sql: str) -> Path:
    src_dir = root / tag
    src_dir.mkdir(parents=True, exist_ok=True)
    ref_db = src_dir / "ref.db"
    with duckdb.connect(str(ref_db), config={"threads": 2}) as cpu:
        cpu.execute(create_sql)
        cpu.execute("CHECKPOINT")
    return ref_db


def _build_tzdb_source(root: Path, tag: str, create_sql: str, device: str) -> tuple[Path, Path]:
    ref_db = _build_duckdb_source(root, tag, create_sql)
    archive = ref_db.parent / "source.tzdb"
    quoted = str(archive).replace("'", "''")
    with tenzza.connect(str(ref_db), mode="auto", device=device, read_only=True, cpu_threads=2) as w:
        w.execute(f"COPY z TO '{quoted}' (FORMAT tenzza)")
    return ref_db, archive


def _make_consumer(ref_db: Path, archive: Path, case_dir: Path) -> Path:
    case_dir.mkdir(parents=True, exist_ok=True)
    db, tzdb = case_dir / "z.db", case_dir / "z.tzdb"
    shutil.copyfile(ref_db, db)
    shutil.copyfile(archive, tzdb)
    db_st, tz_st = os.stat(db), os.stat(tzdb)
    if tz_st.st_mtime_ns < db_st.st_mtime_ns:
        os.utime(tzdb, ns=(db_st.st_atime_ns, db_st.st_mtime_ns + 1000))
    return db


def _run_native_parity(gpu, cpu, sql: str, ev0: int, ctx: str, *, sort_key: bool = False) -> None:
    expected = cpu.execute(sql).fetchall()
    prev_native = int(tenzza.status(gpu)["native_query_executions"])
    actual = gpu.execute(sql).fetchall()
    if sort_key:
        expected = sorted(expected, key=lambda row: row[0])
        actual = sorted(actual, key=lambda row: row[0])
    st, ss = tenzza.status(gpu), tenzza.storage_stats(gpu)
    assert st["selected_engine"] == "tenzza", (ctx, st)
    assert int(st["native_query_executions"]) > prev_native, (ctx, prev_native, st)
    assert int(st["cpu_fallback_executions"]) == 0, (ctx, st)
    assert not _HOST_ROWS_RE.search(st["support_message"] or ""), (ctx, st)
    assert ss["storage_backend"] == "tzdb" and int(ss["eviction_count"]) == ev0, (ctx, ev0, ss)
    assert actual == expected, (ctx, len(actual), len(expected), actual[:8], expected[:8])
    assert [tuple(type(v) for v in row) for row in actual] == [
        tuple(type(v) for v in row) for row in expected
    ], (ctx, actual[:5], expected[:5])


def _assert_same_error(gpu, cpu, sql: str, expected_exc, ctx: str) -> None:
    with pytest.raises(expected_exc):
        cpu.execute(sql).fetchall()
    with pytest.raises(expected_exc):
        gpu.execute(sql).fetchall()
    st = tenzza.status(gpu)
    assert not _HOST_ROWS_RE.search(st["support_message"] or ""), (ctx, st)


@pytest.mark.parametrize("disabled", [False, True])
def test_reproducer_257_rows_native_zero_host_leak(tmp_path, monkeypatch, source_cache, disabled):
    device = _gpu_device()
    _skip_on_apple_metal(device)
    root, cache = source_cache
    key = ("repro_257",)
    if key not in cache:
        create_sql = (
            "CREATE TABLE z AS "
            "SELECT i, "
            "CASE i%5 WHEN 0 THEN 'year' WHEN 1 THEN 'day' "
            "WHEN 2 THEN 'month' WHEN 3 THEN 'week' END AS u, "
            "CASE WHEN i%11<>0 THEN DATE '1990-12-31' + i::INT END AS d, "
            "TIMESTAMP '1999-11-01 10:23:31' + INTERVAL '1 hour' * i AS t "
            "FROM range(257) r(i)"
        )
        cache[key] = _build_tzdb_source(root, "repro_257", create_sql, device)
    ref_db, archive = cache[key]

    monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", "1" if disabled else "0")
    monkeypatch.setenv("TENZZA_ASSERT_ZERO_UNEXPECTED_HOST_SCALAR", "1")
    db = _make_consumer(ref_db, archive, tmp_path / f"repro_ds{int(disabled)}")

    queries = [
        ("dp_date", "SELECT i, date_part(u, d) FROM z"),
        ("dp_ts", "SELECT i, date_part(u, t) FROM z"),
        ("dd_date", "SELECT i, date_diff(u, d, t::DATE) FROM z"),
        ("dd_ts", "SELECT i, date_diff(u, t, t) FROM z"),
        ("ds_date", "SELECT i, date_sub(u, d, t::DATE) FROM z"),
        ("ds_ts", "SELECT i, date_sub(u, t, t) FROM z"),
        (
            "all_five_and_aliases",
            "SELECT i, date_part(u, d), date_part(u, t), "
            "date_diff(u, d, t::DATE), date_diff(u, t, t), date_sub(u, d, t::DATE), "
            "datepart(u, d), datepart(u, t), datediff(u, d, t::DATE), datediff(u, t, t), "
            "datesub(u, d, t::DATE), datesub(u, t, t) FROM z",
        ),
        (
            "compound_arith",
            "SELECT i, 1 + date_part(u, d) + date_diff(u, d, t::DATE) - date_sub(u, d, t::DATE) "
            "FROM z",
        ),
    ]
    with duckdb.connect(str(ref_db), read_only=True, config={"threads": 2}) as cpu, tenzza.connect(
        str(db), mode="gpu", device=device, require_native=True, read_only=True, cpu_threads=2
    ) as gpu:
        gpu.execute("SELECT sum(hash(i)) FROM z").fetchall()
        ev0 = int(tenzza.storage_stats(gpu)["eviction_count"])
        for tag, sql in queries:
            _run_native_parity(gpu, cpu, sql, ev0, f"repro/{tag}/ds={int(disabled)}", sort_key=True)


@pytest.mark.parametrize("disabled", [False, True])
def test_units_aliases_case_iso_bc_inf_nulls(tmp_path, monkeypatch, source_cache, disabled):
    device = _gpu_device()
    _skip_on_apple_metal(device)
    root, cache = source_cache
    key = ("units_matrix",)
    if key not in cache:
        dp_units = [
            "year", "years", "y", "yr", "yrs", "YEAR", "YrS",
            "month", "months", "mon", "mons", "MoNtH",
            "day", "days", "d", "dayofmonth", "DaYoFmOnTh",
            "decade", "decades", "dec", "decs", "DECADE",
            "century", "centuries", "cent", "c", "CeNtUrY",
            "millennium", "millennia", "millenniums", "millenium", "mil", "mils", "MiLlEnNiUm",
            "quarter", "quarters", "QuArTeR",
            "week", "weeks", "w", "weekofyear", "WeEkOfYeAr",
            "dow", "dayofweek", "weekday", "WeEkDaY",
            "isodow", "IsOdOw",
            "doy", "dayofyear", "DaYoFyEaR",
            "isoyear", "IsOyEaR",
            "yearweek", "YeArWeEk",
            "hour", "hours", "h", "hr", "hrs", "HoUr",
            "minute", "minutes", "m", "min", "mins", "MiNuTe",
            "second", "seconds", "s", "sec", "secs", "SeCoNd",
            "millisecond", "milliseconds", "ms", "msec", "msecs", "msecond", "mseconds", "MsEc",
            "microsecond", "microseconds", "us", "usec", "usecs", "usecond", "useconds", "UsEc",
            "era", "ERA",
        ]
        ts_only_dp_units = ["timezone", "TIMEZONE", "timezone_hour", "TiMeZoNe_HoUr", "timezone_minute", "TiMeZoNe_MiNuTe"]
        diff_extra_units = ["epoch", "EPOCH", "julian", "JULIAN", "jd", "JD"]
        diff_units = [u for u in dp_units if u.lower() != "era"] + diff_extra_units

        date_pairs = [
            ("DATE '2019-12-29'", "DATE '2020-01-01'"),
            ("DATE '2019-12-30'", "DATE '2020-12-31'"),
            ("DATE '2020-12-31'", "DATE '2021-01-01'"),
            ("DATE '2021-01-03'", "DATE '2021-01-04'"),
            ("DATE '1969-12-31'", "DATE '1970-01-01'"),
            ("DATE '1999-12-31'", "DATE '2000-01-01'"),
            ("DATE '0001-01-01 (BC)'", "DATE '0001-01-01'"),
            ("DATE '0001-12-31 (BC)'", "DATE '0001-01-01'"),
            ("DATE '0002-12-31 (BC)'", "DATE '0001-01-01 (BC)'"),
            ("DATE '0005-02-29 (BC)'", "DATE '0100-01-01 (BC)'"),
            ("DATE '0101-01-01 (BC)'", "DATE '1000-01-01 (BC)'"),
            ("DATE '2020-01-31'", "DATE '2020-02-29'"),
            ("DATE '2020-02-29'", "DATE '2020-01-31'"),
            ("DATE '2020-02-29'", "DATE '2020-03-31'"),
            ("DATE '2020-03-31'", "DATE '2020-02-28'"),
            ("DATE '2024-01-07'", "DATE '2024-01-08'"),
            ("DATE '2024-01-01'", "DATE '2024-01-08'"),
            ("DATE '1970-01-01' - 106751991", "DATE '1970-01-01'"),
            ("DATE '1970-01-01'", "DATE '1970-01-01' + 106751991"),
        ]
        ts_pairs = [
            ("TIMESTAMP '2020-01-31 12:00:00.123456'", "TIMESTAMP '2020-02-29 11:00:00.654321'"),
            ("TIMESTAMP '2020-01-31 12:00:00.123456'", "TIMESTAMP '2020-02-29 12:00:00.123456'"),
            ("TIMESTAMP '2020-02-29 11:00:00.000001'", "TIMESTAMP '2020-01-31 12:00:00.000000'"),
            ("TIMESTAMP '2019-03-28 12:00:00'", "TIMESTAMP '2019-02-28 13:00:00'"),
            ("TIMESTAMP '2019-03-28 12:00:00'", "TIMESTAMP '2019-02-28 11:00:00'"),
            ("TIMESTAMP '1969-12-31 23:59:59.999999'", "TIMESTAMP '1970-01-01 00:00:00.000001'"),
            ("TIMESTAMP '1970-01-01 00:00:00.000001'", "TIMESTAMP '1969-12-31 23:59:59.999999'"),
            ("(DATE '0001-01-01 (BC)' + TIME '03:04:05.678901')", "TIMESTAMP '0001-01-01 03:04:05.678900'"),
            ("TIMESTAMP '2024-01-01 23:00:00'", "TIMESTAMP '2024-01-08 01:00:00'"),
            ("TIMESTAMP '2024-01-08 01:00:00'", "TIMESTAMP '2024-01-01 23:00:00'"),
            # Exact first full finite day (-290308-12-22 00:00:00) and last finite day (294247-01-10) boundaries
            ("make_timestamp(-9223372022400000000)", "TIMESTAMP '1970-01-01 00:00:00'"),
            ("TIMESTAMP '1970-01-01 00:00:00'", "make_timestamp(-9223372022400000000)"),
            ("make_timestamp(9223372022400000000)", "make_timestamp(9223372036854775806)"),
            ("make_timestamp(9223372036854775806)", "make_timestamp(9223372036854775000)"),
            ("make_timestamp(9223372022399999999)", "make_timestamp(9223372036854775806)"),
            ("make_timestamp(9223372036854775806 - 31 * 86400000000)", "make_timestamp(9223372036854775806)"),
            ("make_timestamp(9223372036854775806 - 31 * 86400000000 + 1)", "make_timestamp(9223372036854775806)"),
        ]

        rows_sql = []
        rid = 0
        for idx in range(max(len(dp_units), len(diff_units), len(date_pairs))):
            u_dp = dp_units[idx % len(dp_units)]
            u_ts_dp = (dp_units + ts_only_dp_units)[idx % (len(dp_units) + len(ts_only_dp_units))]
            u_diff = diff_units[idx % len(diff_units)]
            d1, d2 = date_pairs[idx % len(date_pairs)]
            t1, t2 = ts_pairs[idx % len(ts_pairs)]
            rows_sql.append(
                f"({rid}, '{u_dp}', '{u_ts_dp}', '{u_diff}', {d1}, {d2}, {t1}, {t2})"
            )
            rid += 1

        # NULL and +/-infinity rows paired with invalid/unimplemented units MUST return NULL without error.
        special_rows = [
            ("NULL", "NULL", "NULL", "DATE '2020-01-01'", "DATE '2020-02-01'", "TIMESTAMP '2020-01-01 00:00:00'", "TIMESTAMP '2020-02-01 00:00:00'"),
            ("'invalid'", "'epoch'", "'era'", "NULL", "NULL", "NULL", "NULL"),
            ("'year'", "'timezone'", "'era'", "DATE '2020-01-01'", "NULL", "TIMESTAMP '2020-01-01 00:00:00'", "NULL"),
            ("'invalid'", "'epoch'", "'era'", "DATE 'infinity'", "DATE '-infinity'", "TIMESTAMP 'infinity'", "TIMESTAMP '-infinity'"),
            ("'year'", "'timezone'", "'era'", "DATE '2020-01-01'", "DATE 'infinity'", "TIMESTAMP '2020-01-01 00:00:00'", "TIMESTAMP 'infinity'"),
            ("'week'", "'yearweek'", "'era'", "DATE '2020-01-01'", "DATE '-infinity'", "TIMESTAMP '2020-01-01 00:00:00'", "TIMESTAMP '-infinity'"),
            ("'day'", "'day'", "'invalid'", "DATE 'infinity'", "DATE '1970-01-01' - 2147483646", "TIMESTAMP '-infinity'", "TIMESTAMP 'infinity'"),
        ]
        for s in special_rows:
            rows_sql.append(f"({rid}, {s[0]}, {s[1]}, {s[2]}, {s[3]}, {s[4]}, {s[5]}, {s[6]})")
            rid += 1

        create_sql = (
            "CREATE TABLE z AS SELECT * FROM (VALUES "
            + ", ".join(rows_sql)
            + ") AS v(i, u_dp, u_ts_dp, u_diff, d1, d2, t1, t2)"
        )
        cache[key] = _build_tzdb_source(root, "units_matrix", create_sql, device)
    ref_db, archive = cache[key]

    monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", "1" if disabled else "0")
    monkeypatch.setenv("TENZZA_ASSERT_ZERO_UNEXPECTED_HOST_SCALAR", "1")
    db = _make_consumer(ref_db, archive, tmp_path / f"matrix_ds{int(disabled)}")

    queries = [
        ("dp_date", "SELECT i, date_part(u_dp, d1), date_part(u_dp, d2) FROM z"),
        ("dp_ts", "SELECT i, date_part(u_ts_dp, t1), date_part(u_ts_dp, t2) FROM z"),
        ("dd_date", "SELECT i, date_diff(u_diff, d1, d2) FROM z"),
        ("dd_ts", "SELECT i, date_diff(u_diff, t1, t2) FROM z"),
        ("ds_date", "SELECT i, date_sub(u_diff, d1, d2) FROM z"),
        ("ds_ts", "SELECT i, date_sub(u_diff, t1, t2) FROM z"),
    ]
    with duckdb.connect(str(ref_db), read_only=True, config={"threads": 2}) as cpu, tenzza.connect(
        str(db), mode="gpu", device=device, require_native=True, read_only=True, cpu_threads=2
    ) as gpu:
        gpu.execute("SELECT sum(hash(i)) FROM z").fetchall()
        ev0 = int(tenzza.storage_stats(gpu)["eviction_count"])
        for tag, sql in queries:
            _run_native_parity(gpu, cpu, sql, ev0, f"matrix/{tag}/ds={int(disabled)}", sort_key=True)


def test_errors_precedence_and_try(tmp_path, monkeypatch, source_cache):
    device = _gpu_device()
    _skip_on_apple_metal(device)
    root, cache = source_cache
    key = ("errors_and_try",)
    if key not in cache:
        # Replicate each template case 4100 times (> 4096 tiny-TZDB threshold)
        # with distinct ids in physical (rep, k) order so every filtered query
        # executes natively on GPU without tiny host materialization.
        create_sql = """
        CREATE TABLE z AS
        WITH templates(k, u, d1, d2, t1, t2) AS (VALUES
            (0,  'year',               DATE '2020-01-01',                DATE '2021-01-01',                TIMESTAMP '2020-01-01 00:00:00', TIMESTAMP '2021-01-01 00:00:00'),
            (1,  'invalid',            DATE '2020-01-01',                DATE '2021-01-01',                TIMESTAMP '2020-01-01 00:00:00', TIMESTAMP '2021-01-01 00:00:00'),
            (2,  '',                   DATE '2020-01-01',                DATE '2021-01-01',                TIMESTAMP '2020-01-01 00:00:00', TIMESTAMP '2021-01-01 00:00:00'),
            (3,  ' year ',             DATE '2020-01-01',                DATE '2021-01-01',                TIMESTAMP '2020-01-01 00:00:00', TIMESTAMP '2021-01-01 00:00:00'),
            (4,  'q',                  DATE '2020-01-01',                DATE '2021-01-01',                TIMESTAMP '2020-01-01 00:00:00', TIMESTAMP '2021-01-01 00:00:00'),
            (5,  'very_long_invalid_unit_name', DATE '2020-01-01',       DATE '2021-01-01',                TIMESTAMP '2020-01-01 00:00:00', TIMESTAMP '2021-01-01 00:00:00'),
            (6,  'epoch',              DATE '2020-01-01',                DATE '2021-01-01',                TIMESTAMP '2020-01-01 00:00:00', TIMESTAMP '2021-01-01 00:00:00'),
            (7,  'julian',             DATE '2020-01-01',                DATE '2021-01-01',                TIMESTAMP '2020-01-01 00:00:00', TIMESTAMP '2021-01-01 00:00:00'),
            (8,  'timezone',           DATE '2020-01-01',                DATE '2021-01-01',                TIMESTAMP '2020-01-01 00:00:00', TIMESTAMP '2021-01-01 00:00:00'),
            (9,  'era',                DATE '2020-01-01',                DATE '2021-01-01',                TIMESTAMP '2020-01-01 00:00:00', TIMESTAMP '2021-01-01 00:00:00'),
            (10, 'week',               DATE '1970-01-01' - 2147483646,   DATE '2020-01-01',                TIMESTAMP '2020-01-01 00:00:00', TIMESTAMP '2021-01-01 00:00:00'),
            (11, 'day',                DATE '1970-01-01' - 106751992,    DATE '1970-01-01',                TIMESTAMP '1970-01-01 00:00:00' - INTERVAL '106751991 days', TIMESTAMP '1970-01-01 00:00:00' + INTERVAL '106751991 days'),
            (12, 'microsecond',        DATE '1970-01-01' - 106751992,    DATE '1970-01-01',                TIMESTAMP '1970-01-01 00:00:00' - INTERVAL '106751991 days', TIMESTAMP '1970-01-01 00:00:00' + INTERVAL '106751991 days'),
            (13, 'month',              DATE '2020-01-01',                DATE '2021-01-01',                TIMESTAMP '2020-01-01 00:00:00', TIMESTAMP '2021-01-01 00:00:00'),
            -- First partial finite TIMESTAMP day (-290308-12-21): DATE_SUB month-family throws ConversionException (both orders)
            (14, 'month',              DATE '2020-01-01',                DATE '2021-01-01',                make_timestamp(-9223372036854775806), make_timestamp(-9223372036854775000)),
            (15, 'quarter',            DATE '2020-01-01',                DATE '2021-01-01',                make_timestamp(-9223372036854775806), make_timestamp(-9223372036854775000)),
            (16, 'year',               DATE '2020-01-01',                DATE '2021-01-01',                make_timestamp(-9223372036854775806), make_timestamp(-9223372036854775000)),
            (17, 'decade',             DATE '2020-01-01',                DATE '2021-01-01',                make_timestamp(-9223372036854775806), make_timestamp(-9223372036854775000)),
            (18, 'century',            DATE '2020-01-01',                DATE '2021-01-01',                make_timestamp(-9223372036854775806), make_timestamp(-9223372036854775000)),
            (19, 'millennium',         DATE '2020-01-01',                DATE '2021-01-01',                make_timestamp(-9223372036854775806), make_timestamp(-9223372036854775000)),
            (20, 'isoyear',            DATE '2020-01-01',                DATE '2021-01-01',                make_timestamp(-9223372022400000001), make_timestamp(-9223372022400000000)),
            -- Non-month units on first partial day + month/year on first full day and last day boundaries (succeed without UB)
            (21, 'hour',               DATE '2020-01-01',                DATE '2021-01-01',                make_timestamp(-9223372036854775806), make_timestamp(-9223372036854775000)),
            (22, 'microsecond',        DATE '2020-01-01',                DATE '2021-01-01',                make_timestamp(-9223372036854775806), make_timestamp(-9223372022400000001)),
            (23, 'month',              DATE '2020-01-01',                DATE '2021-01-01',                make_timestamp(-9223372022400000000), TIMESTAMP '1970-01-01 00:00:00'),
            (24, 'month',              DATE '2020-01-01',                DATE '2021-01-01',                make_timestamp(9223372022400000000),  make_timestamp(9223372036854775806)),
            (25, 'year',               DATE '2020-01-01',                DATE '2021-01-01',                make_timestamp(9223372022399999999),  make_timestamp(9223372036854775806))
        )
        SELECT (r.rep * 26 + t.k)::INTEGER AS id, t.k::INTEGER AS k, t.u, t.d1, t.d2, t.t1, t.t2
        FROM templates t
        CROSS JOIN range(4100) r(rep)
        ORDER BY r.rep, t.k
        """
        cache[key] = _build_tzdb_source(root, "errors_and_try", create_sql, device)
    ref_db, archive = cache[key]

    monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", "0")
    monkeypatch.setenv("TENZZA_ASSERT_ZERO_UNEXPECTED_HOST_SCALAR", "1")
    db = _make_consumer(ref_db, archive, tmp_path / "errors_try")

    with duckdb.connect(str(ref_db), read_only=True, config={"threads": 2}) as cpu, tenzza.connect(
        str(db), mode="gpu", device=device, require_native=True, read_only=True, cpu_threads=2
    ) as gpu:
        gpu.execute("SELECT sum(hash(id)) FROM z").fetchall()
        ev0 = int(tenzza.storage_stats(gpu)["eviction_count"])

        # Strict ConversionException cases
        for idx in (1, 2, 3, 4, 5):
            _assert_same_error(gpu, cpu, f"SELECT date_part(u, d1) FROM z WHERE k = {idx}", duckdb.ConversionException, f"dp_bad_{idx}")
            _assert_same_error(gpu, cpu, f"SELECT date_diff(u, d1, d2) FROM z WHERE k = {idx}", duckdb.ConversionException, f"dd_bad_{idx}")
            _assert_same_error(gpu, cpu, f"SELECT date_sub(u, d1, d2) FROM z WHERE k = {idx}", duckdb.ConversionException, f"ds_bad_{idx}")
        _assert_same_error(gpu, cpu, "SELECT date_part(u, d1) FROM z WHERE k = 10", duckdb.ConversionException, "dp_bc_min_week")
        _assert_same_error(gpu, cpu, "SELECT date_sub(u, d1, d2) FROM z WHERE k = 11", duckdb.ConversionException, "ds_date_out_of_ts")
        _assert_same_error(gpu, cpu, "SELECT date_diff(u, d1, d2) FROM z WHERE k = 12", duckdb.ConversionException, "dd_date_us_out_of_ts")

        # First partial finite TIMESTAMP day DATE_SUB throws ConversionException for month-family in BOTH orders
        for idx in (14, 15, 16, 17, 18, 19, 20):
            _assert_same_error(gpu, cpu, f"SELECT date_sub(u, t1, t2) FROM z WHERE k = {idx}", duckdb.ConversionException, f"ds_min_day_fwd_{idx}")
            _assert_same_error(gpu, cpu, f"SELECT date_sub(u, t2, t1) FROM z WHERE k = {idx}", duckdb.ConversionException, f"ds_min_day_rev_{idx}")

        # Strict NotImplementedException cases
        for idx in (6, 7, 8):
            _assert_same_error(gpu, cpu, f"SELECT date_part(u, d1) FROM z WHERE k = {idx}", duckdb.NotImplementedException, f"dp_date_unimpl_{idx}")
        for idx in (6, 7):
            _assert_same_error(gpu, cpu, f"SELECT date_part(u, t1) FROM z WHERE k = {idx}", duckdb.NotImplementedException, f"dp_ts_unimpl_{idx}")
        for idx in (8, 9):
            _assert_same_error(gpu, cpu, f"SELECT date_diff(u, d1, d2) FROM z WHERE k = {idx}", duckdb.NotImplementedException, f"dd_date_unimpl_{idx}")
            _assert_same_error(gpu, cpu, f"SELECT date_sub(u, t1, t2) FROM z WHERE k = {idx}", duckdb.NotImplementedException, f"ds_ts_unimpl_{idx}")

        # Strict OutOfRangeException (INT64 subtraction overflow)
        _assert_same_error(gpu, cpu, "SELECT date_sub(u, t1, t2) FROM z WHERE k = 11", duckdb.OutOfRangeException, "ds_ts_ovf")
        _assert_same_error(gpu, cpu, "SELECT date_diff(u, t1, t2) FROM z WHERE k = 12", duckdb.OutOfRangeException, "dd_ts_us_ovf")

        # Ordered first-error precedence: invalid before epoch -> Conversion; epoch before invalid -> NotImplemented
        _assert_same_error(gpu, cpu, "SELECT date_part(u, d1) FROM z WHERE k IN (1, 6)", duckdb.ConversionException, "order_inv_first")
        _assert_same_error(
            gpu,
            cpu,
            "SELECT date_part(CASE WHEN k = 1 THEN 'epoch' ELSE 'invalid' END, d1) FROM z WHERE k IN (1, 6)",
            duckdb.NotImplementedException,
            "order_unimpl_first",
        )

        # Boundary TIMESTAMP parity: DATE_PART / DATE_DIFF on first partial day + safe DATE_SUB on first/last day boundaries
        _run_native_parity(
            gpu,
            cpu,
            "SELECT id, date_part(u, t1), date_part(u, t2), date_diff(u, t1, t2), date_diff(u, t2, t1) "
            "FROM z WHERE k IN (14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25)",
            ev0,
            "boundary_dp_dd",
            sort_key=True,
        )
        _run_native_parity(
            gpu,
            cpu,
            "SELECT id, date_part(CASE id % 5 WHEN 0 THEN 'hour' WHEN 1 THEN 'minute' "
            "WHEN 2 THEN 'second' WHEN 3 THEN 'millisecond' ELSE 'microsecond' END, t1) "
            "FROM z WHERE k = 21",
            ev0,
            "boundary_min_day_tod_dp",
            sort_key=True,
        )
        _run_native_parity(
            gpu,
            cpu,
            "SELECT id, date_sub(u, t1, t2), date_sub(u, t2, t1) FROM z WHERE k IN (21, 22, 23, 24, 25)",
            ev0,
            "boundary_ds_safe_both_ends",
            sort_key=True,
        )

        # TRY(...) catches Conversion & OutOfRange as NULL, but propagates NotImplemented
        _run_native_parity(gpu, cpu, "SELECT id, TRY(date_part(u, d1)) FROM z WHERE k IN (0, 1, 2, 3, 4, 5, 10, 13)", ev0, "try_dp_catch", sort_key=True)
        _run_native_parity(gpu, cpu, "SELECT id, TRY(1 + date_part(u, d1)) FROM z WHERE k IN (0, 1, 5, 10, 13)", ev0, "try_dp_compound", sort_key=True)
        _run_native_parity(gpu, cpu, "SELECT id, TRY(date_diff(u, t1, t2)) FROM z WHERE k IN (0, 1, 12, 13)", ev0, "try_dd_ts_ovf", sort_key=True)
        _run_native_parity(gpu, cpu, "SELECT id, TRY(date_sub(u, d1, d2)) FROM z WHERE k IN (0, 1, 11, 13)", ev0, "try_ds_date_range", sort_key=True)
        _run_native_parity(gpu, cpu, "SELECT id, TRY(date_sub(u, t1, t2)) FROM z WHERE k IN (0, 1, 11, 13)", ev0, "try_ds_ts_ovf", sort_key=True)
        _run_native_parity(
            gpu,
            cpu,
            "SELECT id, TRY(date_sub(u, t1, t2)), TRY(date_sub(u, t2, t1)) "
            "FROM z WHERE k IN (0, 14, 15, 16, 17, 18, 19, 20, 23, 24, 25)",
            ev0,
            "try_ds_min_day_catch",
            sort_key=True,
        )
        _assert_same_error(gpu, cpu, "SELECT TRY(date_part(u, d1)) FROM z WHERE k IN (0, 1, 6)", duckdb.NotImplementedException, "try_dp_unimpl_propagates")
        _assert_same_error(gpu, cpu, "SELECT TRY(1 + date_part(u, d1)) FROM z WHERE k IN (0, 1, 6)", duckdb.NotImplementedException, "try_dp_compound_unimpl")
        _assert_same_error(gpu, cpu, "SELECT TRY(date_diff(u, d1, d2)) FROM z WHERE k IN (0, 1, 9)", duckdb.NotImplementedException, "try_dd_unimpl_propagates")


@pytest.mark.parametrize("disabled", [False, True])
def test_eager_lazy_masks_and_literal_paths(tmp_path, monkeypatch, source_cache, disabled):
    device = _gpu_device()
    _skip_on_apple_metal(device)
    root, cache = source_cache
    key = ("eager_lazy_masks",)
    if key not in cache:
        # Keep the masked surviving slice (> 4096 rows) above the tiny-TZDB host
        # materialization threshold so all masked projections run natively on GPU.
        create_sql = (
            "CREATE TABLE z AS "
            "SELECT i::INTEGER AS i, "
            "CASE WHEN i < 4200 THEN CASE i%4 WHEN 0 THEN 'year' WHEN 1 THEN 'month' "
            "WHEN 2 THEN 'day' ELSE 'week' END "
            "WHEN i < 8400 THEN 'invalid' ELSE 'epoch' END AS u, "
            "CASE WHEN i < 4200 THEN CASE i%3 WHEN 0 THEN 'day' WHEN 1 THEN 'month' ELSE 'year' END "
            "WHEN i < 8400 THEN 'invalid' ELSE 'era' END AS u_diff, "
            "CASE WHEN i >= 4200 THEN 999::BIGINT END AS fallback_val, "
            "DATE '2020-01-01' + (i % 3000)::INT AS d1, "
            "DATE '2021-06-15' + (i % 3000)::INT AS d2, "
            "TIMESTAMP '2020-01-01 05:15:30' + INTERVAL '1 hour' * (i % 3000) AS t1, "
            "TIMESTAMP '2021-06-15 17:45:00' + INTERVAL '1 hour' * (i % 3000) AS t2 "
            "FROM range(12500) r(i)"
        )
        cache[key] = _build_tzdb_source(root, "eager_lazy_masks", create_sql, device)
    ref_db, archive = cache[key]

    monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", "1" if disabled else "0")
    monkeypatch.setenv("TENZZA_ASSERT_ZERO_UNEXPECTED_HOST_SCALAR", "1")
    db = _make_consumer(ref_db, archive, tmp_path / f"eager_lazy_ds{int(disabled)}")

    lazy_and_literal_queries = [
        ("where_lazy_dp", "SELECT i FROM z WHERE i < 4200 AND date_part(u, d1) > 0"),
        ("where_lazy_dd", "SELECT i FROM z WHERE i < 4200 AND date_diff(u_diff, d1, d2) >= 0"),
        ("where_lazy_ds", "SELECT i FROM z WHERE i < 4200 AND date_sub(u_diff, d1, d2) >= 0"),
        ("where_proj_mask", "SELECT i, date_part(u, d1), date_diff(u_diff, d1, d2), date_sub(u_diff, t1, t2) FROM z WHERE i < 4200"),
        ("case_lazy", "SELECT i, CASE WHEN i < 4200 THEN date_part(u, d1) ELSE -1 END FROM z"),
        ("coalesce_lazy", "SELECT i, COALESCE(fallback_val, date_part(u, d1)) FROM z"),
        ("literal_paths", "SELECT i, date_part('year', d1), date_part('epoch', t1), date_diff('day', d1, d2), date_sub('month', t1, t2), date_part(NULL, d1) FROM z"),
        ("date_trunc_dyn_preserved", "SELECT i, date_trunc(u, t1) FROM z WHERE i < 4200"),
    ]
    eager_error_queries = [
        ("proj_eager_and", "SELECT (i < 4200 AND date_part(u, d1) > 0) FROM z"),
        ("agg_filter_eager_and", "SELECT count(*) FILTER (WHERE i < 4200 AND date_part(u, d1) > 0) FROM z"),
    ]
    with duckdb.connect(str(ref_db), read_only=True, config={"threads": 2}) as cpu, tenzza.connect(
        str(db), mode="gpu", device=device, require_native=True, read_only=True, cpu_threads=2
    ) as gpu:
        gpu.execute("SELECT sum(hash(i)) FROM z").fetchall()
        ev0 = int(tenzza.storage_stats(gpu)["eviction_count"])
        for tag, sql in lazy_and_literal_queries:
            _run_native_parity(gpu, cpu, sql, ev0, f"lazy/{tag}/ds={int(disabled)}", sort_key=True)
        for tag, sql in eager_error_queries:
            _assert_same_error(gpu, cpu, sql, duckdb.ConversionException, f"eager/{tag}/ds={int(disabled)}")


def test_unsupported_dynamic_temporal_types_rejected_cleanly(tmp_path, monkeypatch, source_cache):
    device = _gpu_device()
    root, cache = source_cache
    key = ("unsupported_dyn_types",)
    if key not in cache:
        # TIME/TIMETZ/INTERVAL are unsupported by TZDB COPY; keep checkpointed plain DuckDB.
        create_sql = (
            "CREATE TABLE z AS "
            "SELECT i, "
            "CASE i%2 WHEN 0 THEN 'hour' ELSE 'minute' END AS u, "
            "TIME '01:02:03' + INTERVAL '1 minute' * i AS tm, "
            "TIMETZ '01:02:03+02:00' AS tmz, "
            "TIMESTAMPTZ '2020-01-01 00:00:00+00' + INTERVAL '1 hour' * i AS tstz, "
            "INTERVAL '1 day' * (i + 1) AS iv "
            "FROM range(32) r(i)"
        )
        cache[key] = _build_duckdb_source(root, "unsupported_dyn_types", create_sql)
    ref_db = cache[key]

    monkeypatch.setenv("TENZZA_ASSERT_ZERO_UNEXPECTED_HOST_SCALAR", "1")
    db = tmp_path / "unsupported_dyn" / "z.db"
    db.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(ref_db, db)

    unsupported_sqls = [
        ("dp_time", "SELECT i, date_part(u, tm) FROM z"),
        ("dp_timetz", "SELECT i, date_part(u, tmz) FROM z"),
        ("dp_tstz", "SELECT i, date_part(u, tstz) FROM z"),
        ("dp_interval", "SELECT i, date_part(u, iv) FROM z"),
        ("dd_time", "SELECT i, date_diff(u, tm, tm) FROM z"),
        ("dd_tstz", "SELECT i, date_diff(u, tstz, tstz) FROM z"),
        ("ds_time", "SELECT i, date_sub(u, tm, tm) FROM z"),
        ("ds_tstz", "SELECT i, date_sub(u, tstz, tstz) FROM z"),
    ]
    with duckdb.connect(str(ref_db), read_only=True, config={"threads": 2}) as cpu:
        with tenzza.connect(
            str(db), mode="gpu", device=device, require_native=True, read_only=True, cpu_threads=2
        ) as strict_gpu:
            for tag, sql in unsupported_sqls:
                with pytest.raises(duckdb.NotImplementedException):
                    strict_gpu.execute(sql).fetchall()

        with tenzza.connect(
            str(db), mode="auto", device=device, read_only=True, cpu_threads=2
        ) as auto_gpu:
            for tag, sql in unsupported_sqls:
                expected = sorted(cpu.execute(sql).fetchall(), key=lambda row: row[0])
                actual = sorted(auto_gpu.execute(sql).fetchall(), key=lambda row: row[0])
                st = tenzza.status(auto_gpu)
                assert actual == expected, (tag, actual[:5], expected[:5])
                assert st["selected_engine"] == "duckdb", (tag, st)
                assert not _HOST_ROWS_RE.search(st["support_message"] or ""), (tag, st)


def test_compressed_varchar_units_and_broadcast(tmp_path, monkeypatch, source_cache):
    device = _gpu_device()
    _skip_on_apple_metal(device)
    root, cache = source_cache
    key = ("compressed_4600",)
    if key not in cache:
        create_sql = (
            "CREATE TABLE z AS "
            "SELECT i, "
            "CASE WHEN i < 4200 THEN "
            "  CASE i%6 WHEN 0 THEN 'year' WHEN 1 THEN 'quarter' WHEN 2 THEN 'month' "
            "  WHEN 3 THEN 'week' WHEN 4 THEN 'dayofyear' ELSE 'microsecond' END "
            "ELSE 'invalid_long_unit_name_' || i::VARCHAR END AS u, "
            "DATE '2000-01-01' + (i % 5000)::INT AS d, "
            "(TIMESTAMP '2000-01-01 00:00:00' + INTERVAL '37 seconds' * i)::TIMESTAMP_S AS ts_s, "
            "(TIMESTAMP '2000-01-01 00:00:00' + INTERVAL '13 milliseconds' * i)::TIMESTAMP_MS AS ts_ms, "
            "(TIMESTAMP '2000-01-01 00:00:00' + INTERVAL '17 microseconds' * i)::TIMESTAMP_NS AS ts_ns "
            "FROM range(4600) r(i)"
        )
        cache[key] = _build_tzdb_source(root, "compressed_4600", create_sql, device)
    ref_db, archive = cache[key]

    monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", "0")
    monkeypatch.setenv("TENZZA_ASSERT_ZERO_UNEXPECTED_HOST_SCALAR", "1")
    db = _make_consumer(ref_db, archive, tmp_path / "compressed_4600")

    queries = [
        ("masked_comp_dp", "SELECT sum(date_part(u, d)) FROM z WHERE i < 4200"),
        ("broadcast_const_date", "SELECT sum(date_part(u, DATE '2024-02-29')) FROM z WHERE i < 4200"),
        ("computed_unit_expr", "SELECT sum(date_part(CASE WHEN i%2=0 THEN 'year' ELSE 'month' END, d)) FROM z"),
        ("ts_res_auto_cast", "SELECT sum(date_part(u, ts_s) + date_part(u, ts_ms) + date_part(u, ts_ns)) FROM z WHERE i < 4200"),
        ("try_long_invalid_fsst", "SELECT count(TRY(date_part(u, d))), sum(TRY(date_part(u, d))) FROM z"),
    ]
    with duckdb.connect(str(ref_db), read_only=True, config={"threads": 2}) as cpu, tenzza.connect(
        str(db), mode="gpu", device=device, require_native=True, read_only=True, cpu_threads=2
    ) as gpu:
        col_types = {r[0]: r[1] for r in cpu.execute("DESCRIBE z").fetchall()}
        assert col_types["ts_s"] == "TIMESTAMP_S", col_types
        assert col_types["ts_ms"] == "TIMESTAMP_MS", col_types
        assert col_types["ts_ns"] == "TIMESTAMP_NS", col_types
        gpu.execute("SELECT sum(hash(i)) FROM z").fetchall()
        ev0 = int(tenzza.storage_stats(gpu)["eviction_count"])
        for tag, sql in queries:
            _run_native_parity(gpu, cpu, sql, ev0, f"comp/{tag}")


@pytest.mark.parametrize("disabled", [False, True])
def test_extreme_timestamp_boundaries_inf_null_invalid_and_try(
    tmp_path, monkeypatch, source_cache, disabled
):
    """Explicit boundary regressions for earliest finite non-whole-day TIMESTAMP
    (-9223372036854775806 us, INT64_MIN + 2), latest finite TIMESTAMP
    (9223372036854775806 us, INT64_MAX - 1), INT64_MIN diff boundary vs overflow,
    +/-infinity sentinels, NULL units, and invalid/unimplemented units (strict vs TRY).
    """
    device = _gpu_device()
    _skip_on_apple_metal(device)
    root, cache = source_cache
    key = ("extreme_ts_boundaries",)
    if key not in cache:
        # 16 template rows replicated 4100x (65,600 rows total; > 4096 per k slice)
        # so every filtered slice executes natively on GPU without tiny-TZDB host fallback.
        create_sql = """
        CREATE TABLE z AS
        WITH templates(k, u, t1, t2) AS (VALUES
            -- Earliest finite non-whole-day (-9223372036854775806) vs latest finite (9223372036854775806)
            (0,  'year',        make_timestamp(-9223372036854775806), make_timestamp(9223372036854775806)),
            -- Earliest finite vs first full day (-9223372022400000000) and epoch
            (1,  'day',         make_timestamp(-9223372036854775806), make_timestamp(-9223372022400000000)),
            (2,  'hour',        make_timestamp(-9223372036854775806), TIMESTAMP '1970-01-01 00:00:00'),
            -- Exact INT64_MIN difference boundary (succeeds) vs INT64_MIN - 1 overflow (OutOfRange)
            (3,  'microsecond', make_timestamp(2),                    make_timestamp(-9223372036854775806)),
            (4,  'microsecond', make_timestamp(3),                    make_timestamp(-9223372036854775806)),
            (5,  'day',         make_timestamp(3),                    make_timestamp(-9223372036854775806)),
            -- Self-pair on earliest finite partial day (date_sub month throws Conversion)
            (6,  'month',       make_timestamp(-9223372036854775806), make_timestamp(-9223372036854775806)),
            -- First full day vs latest finite (date_sub month-family succeeds in both orders)
            (7,  'month',       make_timestamp(-9223372022400000000), make_timestamp(9223372036854775806)),
            -- NULL unit paired with earliest finite, latest finite, and +/-infinity
            (8,  NULL,          make_timestamp(-9223372036854775806), make_timestamp(9223372036854775806)),
            (9,  NULL,          TIMESTAMP '-infinity',                TIMESTAMP 'infinity'),
            -- +/-infinity paired with valid, invalid, and unimplemented units -> NULL (no error)
            (10, 'invalid',     TIMESTAMP '-infinity',                make_timestamp(-9223372036854775806)),
            (11, 'epoch',       TIMESTAMP 'infinity',                 make_timestamp(9223372036854775806)),
            (12, 'era',         make_timestamp(-9223372036854775806), TIMESTAMP 'infinity'),
            -- Invalid and unimplemented units on earliest/latest finite timestamps (strict vs TRY)
            (13, 'invalid',     make_timestamp(-9223372036854775806), make_timestamp(9223372036854775806)),
            (14, ' year ',      make_timestamp(9223372036854775806),  make_timestamp(-9223372022400000000)),
            (15, 'epoch',       make_timestamp(-9223372036854775806), make_timestamp(-9223372036854775000))
        )
        SELECT (r.rep * 16 + t.k)::INTEGER AS id, t.k::INTEGER AS k, t.u, t.t1, t.t2
        FROM templates t
        CROSS JOIN range(4100) r(rep)
        ORDER BY r.rep, t.k
        """
        cache[key] = _build_tzdb_source(root, "extreme_ts_boundaries", create_sql, device)
    ref_db, archive = cache[key]

    monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", "1" if disabled else "0")
    monkeypatch.setenv("TENZZA_ASSERT_ZERO_UNEXPECTED_HOST_SCALAR", "1")
    db = _make_consumer(ref_db, archive, tmp_path / f"extreme_ts_ds{int(disabled)}")

    all_dp_unit_expr = (
        "CASE id % 22 "
        "WHEN 0 THEN 'year' WHEN 1 THEN 'month' WHEN 2 THEN 'day' WHEN 3 THEN 'decade' "
        "WHEN 4 THEN 'century' WHEN 5 THEN 'millennium' WHEN 6 THEN 'quarter' "
        "WHEN 7 THEN 'week' WHEN 8 THEN 'dow' WHEN 9 THEN 'isodow' WHEN 10 THEN 'doy' "
        "WHEN 11 THEN 'isoyear' WHEN 12 THEN 'yearweek' WHEN 13 THEN 'hour' "
        "WHEN 14 THEN 'minute' WHEN 15 THEN 'second' WHEN 16 THEN 'millisecond' "
        "WHEN 17 THEN 'microsecond' WHEN 18 THEN 'era' WHEN 19 THEN 'timezone' "
        "WHEN 20 THEN 'timezone_hour' ELSE 'timezone_minute' END"
    )
    all_dd_unit_expr = (
        "CASE id % 19 "
        "WHEN 0 THEN 'year' WHEN 1 THEN 'month' WHEN 2 THEN 'quarter' WHEN 3 THEN 'decade' "
        "WHEN 4 THEN 'century' WHEN 5 THEN 'millennium' WHEN 6 THEN 'isoyear' "
        "WHEN 7 THEN 'week' WHEN 8 THEN 'yearweek' WHEN 9 THEN 'day' WHEN 10 THEN 'dow' "
        "WHEN 11 THEN 'isodow' WHEN 12 THEN 'doy' WHEN 13 THEN 'julian' WHEN 14 THEN 'hour' "
        "WHEN 15 THEN 'minute' WHEN 16 THEN 'second' WHEN 17 THEN 'epoch' "
        "ELSE 'millisecond' END"
    )
    sub_month_unit_expr = (
        "CASE id % 7 "
        "WHEN 0 THEN 'week' WHEN 1 THEN 'day' WHEN 2 THEN 'hour' WHEN 3 THEN 'minute' "
        "WHEN 4 THEN 'second' WHEN 5 THEN 'millisecond' ELSE 'microsecond' END"
    )
    month_family_unit_expr = (
        "CASE id % 7 "
        "WHEN 0 THEN 'month' WHEN 1 THEN 'quarter' WHEN 2 THEN 'year' WHEN 3 THEN 'isoyear' "
        "WHEN 4 THEN 'decade' WHEN 5 THEN 'century' ELSE 'millennium' END"
    )

    with duckdb.connect(str(ref_db), read_only=True, config={"threads": 2}) as cpu, tenzza.connect(
        str(db), mode="gpu", device=device, require_native=True, read_only=True, cpu_threads=2
    ) as gpu:
        gpu.execute("SELECT sum(hash(id)) FROM z").fetchall()
        ev0 = int(tenzza.storage_stats(gpu)["eviction_count"])
        sfx = f"/ds={int(disabled)}"

        # 1. All 22 valid TIMESTAMP date_part units on earliest finite (-9223372036854775806) & latest finite (9223372036854775806)
        _run_native_parity(
            gpu,
            cpu,
            f"SELECT id, date_part({all_dp_unit_expr}, t1), date_part({all_dp_unit_expr}, t2) "
            "FROM z WHERE k = 0",
            ev0,
            "ext_dp_all22_min_max" + sfx,
            sort_key=True,
        )

        # 2. All 19 non-overflow date_diff units between earliest finite & latest finite (both orders)
        _run_native_parity(
            gpu,
            cpu,
            f"SELECT id, date_diff({all_dd_unit_expr}, t1, t2), date_diff({all_dd_unit_expr}, t2, t1) "
            "FROM z WHERE k = 0",
            ev0,
            "ext_dd_all19_min_max" + sfx,
            sort_key=True,
        )

        # 3. Sub-month date_sub on earliest finite vs first full day & epoch (both orders) + exact INT64_MIN diff
        _run_native_parity(
            gpu,
            cpu,
            f"SELECT id, date_sub({sub_month_unit_expr}, t1, t2), date_sub({sub_month_unit_expr}, t2, t1) "
            "FROM z WHERE k IN (1, 2)",
            ev0,
            "ext_ds_submonth_min_fin" + sfx,
            sort_key=True,
        )
        _run_native_parity(
            gpu,
            cpu,
            "SELECT id, date_diff(u, t1, t2), date_sub(u, t1, t2), "
            "date_diff(CASE id % 3 WHEN 0 THEN 'millisecond' WHEN 1 THEN 'second' ELSE 'day' END, t1, t2), "
            "date_sub(CASE id % 3 WHEN 0 THEN 'millisecond' WHEN 1 THEN 'second' ELSE 'day' END, t1, t2) "
            "FROM z WHERE k = 3",
            ev0,
            "ext_exact_int64_min_diff" + sfx,
            sort_key=True,
        )

        # 4. Month-family date_sub across full safe span (-9223372022400000000 .. 9223372036854775806) in both orders
        _run_native_parity(
            gpu,
            cpu,
            f"SELECT id, date_sub({month_family_unit_expr}, t1, t2), "
            f"date_sub({month_family_unit_expr}, t2, t1) FROM z WHERE k = 7",
            ev0,
            "ext_ds_month_family_full_span" + sfx,
            sort_key=True,
        )

        # 5. NULL units and +/-infinity sentinels (even paired with invalid/unimplemented units) -> NULL without error
        _run_native_parity(
            gpu,
            cpu,
            "SELECT id, date_part(u, t1), date_diff(u, t1, t2), date_sub(u, t1, t2) "
            "FROM z WHERE k IN (8, 9, 10, 11)",
            ev0,
            "ext_null_and_inf_safe" + sfx,
            sort_key=True,
        )
        _run_native_parity(
            gpu,
            cpu,
            "SELECT id, date_diff(u, t1, t2), date_sub(u, t1, t2) FROM z WHERE k = 12",
            ev0,
            "ext_inf_rhs_era_null" + sfx,
            sort_key=True,
        )

        # 6. Dynamic date_trunc on first full day (-9223372022400000000), latest finite (9223372036854775806), +/-inf, NULL unit
        _run_native_parity(
            gpu,
            cpu,
            "SELECT id, "
            "epoch_us(date_trunc(CASE id % 6 WHEN 0 THEN 'day' WHEN 1 THEN 'week' WHEN 2 THEN 'hour' "
            "WHEN 3 THEN 'minute' WHEN 4 THEN 'second' ELSE 'microsecond' END, t1)), "
            "epoch_us(date_trunc(CASE id % 9 WHEN 0 THEN 'year' WHEN 1 THEN 'quarter' WHEN 2 THEN 'month' "
            "WHEN 3 THEN 'week' WHEN 4 THEN 'day' WHEN 5 THEN 'hour' WHEN 6 THEN 'minute' "
            "WHEN 7 THEN 'second' ELSE 'microsecond' END, t2)) "
            "FROM z WHERE k = 7",
            ev0,
            "ext_dyn_date_trunc_min_full_max_fin" + sfx,
            sort_key=True,
        )
        _run_native_parity(
            gpu,
            cpu,
            "SELECT id, epoch_us(date_trunc(u, t2)) FROM z WHERE k IN (8, 9)",
            ev0,
            "ext_dyn_date_trunc_null_unit" + sfx,
            sort_key=True,
        )

        # 7. Strict error parity on overflow, earliest-partial-day date_sub, invalid units, and unimplemented units
        _assert_same_error(gpu, cpu, "SELECT date_diff(u, t1, t2) FROM z WHERE k = 4", duckdb.OutOfRangeException, "ext_dd_int64_min_minus1" + sfx)
        _assert_same_error(gpu, cpu, "SELECT date_sub(u, t1, t2) FROM z WHERE k = 4", duckdb.OutOfRangeException, "ext_ds_us_int64_min_minus1" + sfx)
        _assert_same_error(gpu, cpu, "SELECT date_sub(u, t1, t2) FROM z WHERE k = 5", duckdb.OutOfRangeException, "ext_ds_day_int64_min_minus1" + sfx)
        _assert_same_error(gpu, cpu, "SELECT date_sub(u, t1, t2) FROM z WHERE k = 6", duckdb.ConversionException, "ext_ds_self_min_fin_month" + sfx)
        _assert_same_error(gpu, cpu, "SELECT date_part(u, t1) FROM z WHERE k = 13", duckdb.ConversionException, "ext_dp_min_fin_invalid" + sfx)
        _assert_same_error(gpu, cpu, "SELECT date_part(u, t1) FROM z WHERE k = 14", duckdb.ConversionException, "ext_dp_max_fin_ws_invalid" + sfx)
        _assert_same_error(gpu, cpu, "SELECT date_diff(u, t1, t2) FROM z WHERE k = 13", duckdb.ConversionException, "ext_dd_min_max_invalid" + sfx)
        _assert_same_error(gpu, cpu, "SELECT date_sub(u, t1, t2) FROM z WHERE k = 13", duckdb.ConversionException, "ext_ds_min_max_invalid" + sfx)
        _assert_same_error(gpu, cpu, "SELECT epoch_us(date_trunc(u, t2)) FROM z WHERE k = 13", duckdb.ConversionException, "ext_dt_max_fin_invalid" + sfx)
        _assert_same_error(gpu, cpu, "SELECT date_part(u, t1) FROM z WHERE k = 15", duckdb.NotImplementedException, "ext_dp_min_fin_epoch_unimpl" + sfx)
        _assert_same_error(gpu, cpu, "SELECT TRY(date_part(u, t1)) FROM z WHERE k = 15", duckdb.NotImplementedException, "ext_try_dp_min_fin_epoch_propagates" + sfx)

        # 8. TRY(...) catches Conversion & OutOfRange as NULL across mixed valid/invalid/boundary/inf/NULL rows
        _run_native_parity(
            gpu,
            cpu,
            "SELECT id, TRY(date_part(u, t1)), TRY(date_diff(u, t1, t2)), TRY(date_sub(u, t1, t2)) "
            "FROM z WHERE k IN (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14)",
            ev0,
            "ext_try_mixed_boundaries" + sfx,
            sort_key=True,
        )
        _run_native_parity(
            gpu,
            cpu,
            "SELECT id, epoch_us(TRY(date_trunc(CASE WHEN id = 7 THEN 'invalid' ELSE 'day' END, t2))) "
            "FROM z WHERE k = 7",
            ev0,
            "ext_try_dyn_date_trunc_invalid" + sfx,
            sort_key=True,
        )


@pytest.mark.parametrize("disable_spec", [False, True])
def test_tstz_extract_non_gregorian_calendar_and_near_extremes_parity(
    tmp_path: Path, disable_spec: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regressions for TIMESTAMPTZ EXTRACT fallback:
    1. Non-Gregorian Calendar (e.g. buddhist in UTC) must fall back to DuckDB ICU (year=2567, not 2024).
    2. Near-+/-INT64_MAX finite TIMESTAMPTZ in fixed zones (Etc/GMT-5) must not throw OutOfRangeException,
       both unmasked and masked in CASE WHEN / WHERE, while masked-out extreme rows keep host_scalar_rows == 0.
    3. Finite + DST + +/-infinity + NULL TIMESTAMPTZ stay host_scalar_rows == 0 across UTC/Etc/IANA zones.
    """
    device = _gpu_device()
    monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", "1" if disable_spec else "0")
    monkeypatch.delenv("TENZZA_ASSERT_ZERO_UNEXPECTED_HOST_SCALAR", raising=False)

    db_path = tmp_path / f"tstz_cal_ext_ds{int(disable_spec)}.db"
    with duckdb.connect(str(db_path), config={"threads": 2}) as init:
        init.execute("SET TimeZone = 'UTC'")
        init.execute("CREATE TABLE tstz_edge (id INTEGER, ts TIMESTAMPTZ)")
        init.execute(
            """
            INSERT INTO tstz_edge VALUES
              (1, TIMESTAMPTZ '2024-03-10 06:30:00+00'),
              (2, TIMESTAMPTZ '2024-11-03 05:30:00+00'),
              (3, TIMESTAMPTZ 'infinity'),
              (4, TIMESTAMPTZ '-infinity'),
              (5, NULL),
              (9, TIMESTAMPTZ '294247-01-10 03:00:00+00'),
              (10, TIMESTAMPTZ '-290308-12-22 00:00:00+00')
            """
        )
        init.execute("CHECKPOINT")

    def _run_pair(tz: str, cal: str, sql: str, *, require_zero_hsr: bool = False):
        with duckdb.connect(str(db_path), read_only=True, config={"threads": 2}) as cpu:
            cpu.execute(f"SET TimeZone = '{tz}'")
            cpu.execute(f"SET Calendar = '{cal}'")
            expected = cpu.execute(sql).fetchall()
        with tenzza.connect(
            str(db_path), mode="gpu", device=device, read_only=True, require_native=True, cpu_threads=2
        ) as gpu:
            gpu.execute(f"SET tenzza_disable_specializations = {str(disable_spec).lower()}")
            gpu.execute(f"SET TimeZone = '{tz}'")
            gpu.execute(f"SET Calendar = '{cal}'")
            actual = gpu.execute(sql).fetchall()
            st = tenzza.status(gpu)
            assert actual == expected, (tz, cal, disable_spec, sql, actual, expected)
            assert st["selected_engine"] == "tenzza", (tz, cal, st)
            assert int(st["cpu_fallback_executions"]) == 0, (tz, cal, st)
            if require_zero_hsr:
                assert not _HOST_ROWS_RE.search(st["support_message"] or ""), (tz, cal, sql, st)
        return actual

    # 1. P0: Buddhist calendar in UTC must match DuckDB ICU (year 2567, not 2024).
    buddhist_rows = _run_pair(
        "UTC",
        "buddhist",
        "SELECT id, EXTRACT('year' FROM ts), EXTRACT('month' FROM ts), EXTRACT('day' FROM ts), "
        "EXTRACT('hour' FROM ts), EXTRACT('epoch' FROM ts) FROM tstz_edge WHERE id <= 5 ORDER BY id",
    )
    assert buddhist_rows[1][1] == 2567, buddhist_rows

    # 2. P1: Near-+/-INT64_MAX finite TIMESTAMPTZ in Etc/GMT-5 must not throw (unmasked & CASE WHEN).
    ext_rows = _run_pair(
        "Etc/GMT-5",
        "gregorian",
        "SELECT id, EXTRACT('year' FROM ts), EXTRACT('hour' FROM ts), EXTRACT('epoch' FROM ts) "
        "FROM tstz_edge ORDER BY id",
    )
    assert ext_rows[5][1] == 294247, ext_rows
    case_rows = _run_pair(
        "Etc/GMT-5",
        "gregorian",
        "SELECT id, CASE WHEN id < 9 THEN EXTRACT('year' FROM ts) ELSE -1 END "
        "FROM tstz_edge ORDER BY id",
    )
    assert case_rows[5] == (9, -1) and case_rows[6] == (10, -1), case_rows

    # 3. Masked-out near-extreme rows via pushed and non-pushed WHERE must stay 100% GPU with host_scalar_rows == 0.
    for pred in ("id < 9", "(id % 100) < 9"):
        _run_pair(
            "Etc/GMT-5",
            "gregorian",
            f"SELECT id, EXTRACT('year' FROM ts), EXTRACT('hour' FROM ts) "
            f"FROM tstz_edge WHERE {pred} ORDER BY id",
            require_zero_hsr=True,
        )

    # 4. Standard finite + DST + +/-infinity + NULL stay host_scalar_rows == 0 across UTC/Etc/IANA zones.
    for tz in ("UTC", "Etc/GMT+5", "America/New_York", "Asia/Shanghai", "Australia/Sydney"):
        _run_pair(
            tz,
            "gregorian",
            "SELECT id, EXTRACT('year' FROM ts), EXTRACT('hour' FROM ts), EXTRACT('month' FROM ts), "
            "EXTRACT('day' FROM ts), EXTRACT('dow' FROM ts), EXTRACT('doy' FROM ts), EXTRACT('epoch' FROM ts) "
            "FROM tstz_edge WHERE id <= 5 ORDER BY id",
            require_zero_hsr=True,
        )
