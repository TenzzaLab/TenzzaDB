# SPDX-License-Identifier: Apache-2.0
"""Live GPU parity tests for VARCHAR -> BOOL / FLOAT / DOUBLE / TIMESTAMP extremes.

Verifies direct TRY_CAST and SQL TRY(...) consumers (separate TRY(s::T IS NULL)
queries to prevent DuckDB CSE hoisting, plus GREATEST / COALESCE / CASE guards)
against a live DuckDB 1.3.0 CPU oracle in both DS0 and DS1 modes.
"""

from __future__ import annotations

import math
import os
import re
from typing import Any

import duckdb
import numpy as np
import pytest

import tenzza
from tenzza._probe import detect_gpu_device


_BOOL_CASES: tuple[str | None, ...] = (
    None,
    "true",
    "TRUE",
    "t",
    "T",
    "1",
    "yes",
    "YES",
    "y",
    "Y",
    "false",
    "FALSE",
    "f",
    "F",
    "0",
    "no",
    "NO",
    "n",
    "N",
    " true",
    "true ",
    " true ",
    "\ttrue",
    "false\n",
    " y ",
    " n ",
    " 1 ",
    " 0 ",
    "",
    " ",
    "maybe",
    "on",
    "off",
    "2",
)

_FLOAT_CASES: tuple[str | None, ...] = (
    None,
    "0",
    "-0",
    "+0",
    "0.0",
    "-0.0",
    "+0.0",
    " -0.0 ",
    "-0e0",
    "-0.0e10",
    "-1e-400",
    "1e-400",
    "-1e-46",
    "1e-46",
    "NaN",
    "nan",
    "-NaN",
    "+NaN",
    "  nan  ",
    "nan(123)",
    "-nan(abc_1)",
    "nan()",
    "inf",
    "INF",
    "-inf",
    "+inf",
    "Infinity",
    "-Infinity",
    "+INFINITY",
    " -infinity ",
    "1.5e2",
    "-2.5E-3",
    "1_000.25_5e+1",
    ".5",
    "5.",
    "1e38",
    "1e39",
    "-1e39",
    "1e308",
    "1e309",
    "-1e309",
    "5e-324",
    "-5e-324",
    "1.7976931348623157e308",
    "1.23456789012345678901234567890123456789e10",
    "",
    " ",
    "bad",
    "nan(!)",
    "1e",
    "1e+",
    ".",
    "1_e2",
    "1.5_",
    "0x10",
)

_TIMESTAMP_CASES: tuple[str | None, ...] = (
    None,
    "epoch",
    "EPOCH",
    "  epoch  ",
    "infinity",
    "INFINITY",
    "-infinity",
    " -INFINITY ",
    "1970-01-01",
    "2024-02-29T12:34:56.789",
    "2024-02-29 12:34:56.123456789",
    "2024-02-29 24:00:00",
    "2024-01-01 00:00:00Z",
    "2024-01-01 00:00:00+02",
    "2024-01-01 00:00:00-05:30",
    "2024-01-01 00:00:00+0530",
    "2024-01-01 00:00:00-04:30:15",
    "2024-01-01 00:00:00 UTC",
    "2024-01-01 00:00:00 utc",
    "2024/1/2 3:4:5",
    "0001-01-01 (BC) 00:00:00",
    "-0001-01-01 00:00:00",
    "2024-01-01 00:00:00  ",
    "294247-01-10 04:00:54.775806",
    "",
    " ",
    "bad",
    "+infinity",
    "2024-02-29  ",
    "2024-02-29t12:34:56",
    "2024-02-29 24:00:01",
    "2024-01-01 00:00:00z",
    "2023-02-29 00:00:00",
    "2024-01-01 00:00:00 America/New_York",
    "2024-01-01 12:34:56 trailing",
    "294247-01-10 04:00:54.775807",
)

_ROW_COUNT = max(len(_BOOL_CASES), len(_FLOAT_CASES), len(_TIMESTAMP_CASES))

# Separate queries for every TRY(... IS NULL) to avoid DuckDB CSE hoisting.
_SEPARATE_EXPRS: tuple[str, ...] = (
    "TRY_CAST(s_bool AS BOOLEAN)",
    "TRY_CAST(s_flt AS FLOAT)",
    "TRY_CAST(s_flt AS DOUBLE)",
    "TRY_CAST(s_ts AS TIMESTAMP)",
    "TRY(s_bool::BOOLEAN IS NULL)",
    "TRY(s_flt::FLOAT IS NULL)",
    "TRY(s_flt::DOUBLE IS NULL)",
    "TRY(s_ts::TIMESTAMP IS NULL)",
    "TRY(greatest(s_bool::BOOLEAN, FALSE))",
    "TRY(greatest(s_flt::FLOAT, 1.0::FLOAT))",
    "TRY(greatest(s_flt::DOUBLE, -1.0::DOUBLE))",
    "TRY(greatest(s_ts::TIMESTAMP, TIMESTAMP '2000-01-01 00:00:00'))",
    "TRY(coalesce(s_bool::BOOLEAN, TRUE))",
    "TRY(coalesce(s_flt::FLOAT, -0.0::FLOAT))",
    "TRY(coalesce(s_flt::DOUBLE, -0.0::DOUBLE))",
    "TRY(coalesce(s_ts::TIMESTAMP, TIMESTAMP '1970-01-01 00:00:00'))",
    "TRY(CASE WHEN i % 2 = 0 THEN s_flt::DOUBLE ELSE -0.0::DOUBLE END)",
)


def _normalize_column(arr: Any) -> list[Any]:
    """Normalize DuckDB fetchnumpy() values preserving NULL, -0.0/+0.0, NaN, and raw int64 us."""
    if isinstance(arr, np.ma.MaskedArray):
        raw = arr.data
        mask = np.broadcast_to(np.ma.getmaskarray(arr), raw.shape)
    else:
        raw = arr
        mask = np.zeros(raw.shape, dtype=bool)
    dtype = raw.dtype
    if np.issubdtype(dtype, np.datetime64):
        ints = raw.view("int64")
        return [None if bool(m) else int(v) for m, v in zip(mask, ints)]
    if np.issubdtype(dtype, np.floating):
        out: list[Any] = []
        for m, v in zip(mask, raw):
            if bool(m):
                out.append(None)
                continue
            fv = float(v)
            if math.isnan(fv):
                out.append("NaN")
            elif math.isinf(fv):
                out.append("+Inf" if fv > 0.0 else "-Inf")
            elif fv == 0.0:
                out.append("-0.0" if math.copysign(1.0, fv) < 0.0 else "+0.0")
            else:
                out.append(fv)
        return out
    if dtype == np.bool_:
        return [None if bool(m) else bool(v) for m, v in zip(mask, raw)]
    return [None if bool(m) else v.item() for m, v in zip(mask, raw)]


def _fetch_normalized(con: duckdb.DuckDBPyConnection, sql: str) -> list[tuple[int, Any]]:
    cols = con.execute(sql).fetchnumpy()
    ids = _normalize_column(cols["i"])
    vals = _normalize_column(cols["v"])
    return list(zip(ids, vals))


def _cpu_rowwise_oracle(
    cpu: duckdb.DuckDBPyConnection, table: str, expr: str, row_ids: list[int]
) -> list[tuple[int, Any]]:
    out: list[tuple[int, Any]] = []
    for rid in row_ids:
        rows = _fetch_normalized(cpu, f"SELECT i, {expr} AS v FROM {table} WHERE i = {rid}")
        assert len(rows) == 1
        out.append(rows[0])
    return out


def _assert_native_zero_host(
    gpu: duckdb.DuckDBPyConnection, sql: str
) -> list[tuple[int, Any]]:
    rows = _fetch_normalized(gpu, sql)
    status = tenzza.status(gpu)
    assert status["selected_engine"] == "tenzza", (sql, status)
    assert status["support_code"] == "SUPPORTED", (sql, status)
    assert status["cpu_fallback_executions"] == 0, (sql, status)
    assert not re.search(r"host_scalar_rows=[1-9]", status.get("support_message") or ""), (
        sql,
        status,
    )
    return rows


@pytest.fixture(scope="module")
def text_conversion_db_and_oracles(tmp_path_factory):
    db_path = str(tmp_path_factory.mktemp("text_conversion_extremes") / "extremes.duckdb")
    all_ids = list(range(_ROW_COUNT))
    filtered_ids = [i for i in all_ids if i % 5 != 4]

    rows = [
        (
            i,
            _BOOL_CASES[i % len(_BOOL_CASES)],
            _FLOAT_CASES[i % len(_FLOAT_CASES)],
            _TIMESTAMP_CASES[i % len(_TIMESTAMP_CASES)],
        )
        for i in all_ids
    ]

    with duckdb.connect(db_path, config={"threads": 2}) as cpu:
        cpu.execute("SET TimeZone='UTC'")
        cpu.execute(
            "CREATE TABLE extremes(i INTEGER, s_bool VARCHAR, s_flt VARCHAR, s_ts VARCHAR)"
        )
        cpu.executemany("INSERT INTO extremes VALUES (?, ?, ?, ?)", rows)
        cpu.execute("PRAGMA force_compression='dictionary'")
        cpu.execute(
            "CREATE TABLE extremes_dict AS "
            "SELECT r.k * ? + e.i AS i, e.s_bool, e.s_flt, e.s_ts "
            "FROM range(64) r(k) CROSS JOIN extremes e",
            [_ROW_COUNT],
        )
        cpu.execute("CHECKPOINT")

        full_expected = {
            expr: _cpu_rowwise_oracle(cpu, "extremes", expr, all_ids)
            for expr in _SEPARATE_EXPRS
        }
        filtered_expected = {
            expr: [pair for pair in full_expected[expr] if pair[0] in filtered_ids]
            for expr in _SEPARATE_EXPRS
        }

        # Verify key semantic contracts on the CPU DuckDB 1.3.0 oracle itself:
        # 1) TRY(s::T IS NULL): genuine NULL -> True, valid -> False, invalid -> None (NOT True).
        bool_is_null = dict(full_expected["TRY(s_bool::BOOLEAN IS NULL)"])
        assert bool_is_null[0] is True  # NULL
        assert bool_is_null[6] is False  # 'yes'
        assert bool_is_null[8] is False  # 'y'
        assert bool_is_null[15] is False  # 'no'
        assert bool_is_null[17] is False  # 'n'
        assert bool_is_null[21] is None  # ' true ' (no trimming -> error -> outer SQL NULL)
        assert bool_is_null[30] is None  # 'maybe'

        f64_is_null = dict(full_expected["TRY(s_flt::DOUBLE IS NULL)"])
        assert f64_is_null[0] is True  # NULL
        assert f64_is_null[5] is False  # '-0.0'
        assert f64_is_null[14] is False  # 'NaN'
        assert f64_is_null[26] is False  # 'Infinity'
        assert f64_is_null[47] is None  # 'bad'
        assert f64_is_null[48] is None  # 'nan(!)'

        ts_is_null = dict(full_expected["TRY(s_ts::TIMESTAMP IS NULL)"])
        assert ts_is_null[0] is True  # NULL
        assert ts_is_null[1] is False  # 'epoch'
        assert ts_is_null[4] is False  # 'infinity'
        assert ts_is_null[14] is False  # '2024-01-01 00:00:00-05:30'
        assert ts_is_null[26] is None  # 'bad'
        assert ts_is_null[35] is None  # overflow beyond INT64_MAX

        # 2) Direct TRY_CAST & CheckedText consumers preserve signed zero, NaN, Inf, epoch, offsets.
        f64_cast = dict(full_expected["TRY_CAST(s_flt AS DOUBLE)"])
        assert f64_cast[4] == "+0.0" and f64_cast[5] == "-0.0"
        assert f64_cast[10] == "-0.0" and f64_cast[11] == "+0.0"
        assert f64_cast[14] == "NaN" and f64_cast[26] == "+Inf" and f64_cast[27] == "-Inf"
        f32_cast = dict(full_expected["TRY_CAST(s_flt AS FLOAT)"])
        assert f32_cast[5] == "-0.0" and f32_cast[12] == "-0.0" and f32_cast[36] == "+Inf"
        bool_greatest = dict(full_expected["TRY(greatest(s_bool::BOOLEAN, FALSE))"])
        assert bool_greatest[0] is False  # NULL -> FALSE
        assert bool_greatest[6] is True  # 'yes' -> TRUE
        assert bool_greatest[21] is None  # ' true ' -> outer SQL NULL
        f64_greatest = dict(full_expected["TRY(greatest(s_flt::DOUBLE, -1.0::DOUBLE))"])
        assert f64_greatest[0] == -1.0 and f64_greatest[5] == "-0.0" and f64_greatest[47] is None
        ts_cast = dict(full_expected["TRY_CAST(s_ts AS TIMESTAMP)"])
        assert ts_cast[1] == 0  # 'epoch'
        assert ts_cast[4] == (1 << 63) - 1  # 'infinity'
        assert ts_cast[6] == -((1 << 63) - 1)  # '-infinity'
        assert ts_cast[13] < ts_cast[12] < ts_cast[14]  # +02 < Z < -05:30

    with duckdb.connect(db_path, read_only=True, config={"threads": 2}) as cpu:
        dict_count = cpu.execute(
            "SELECT count(*) FROM pragma_storage_info('extremes_dict') "
            "WHERE column_name = 's_ts' AND compression = 'Dictionary'"
        ).fetchone()[0]
        assert dict_count > 0

    return {
        "db_path": db_path,
        "full_expected": full_expected,
        "filtered_expected": filtered_expected,
    }


@pytest.mark.parametrize("disabled", [0, 1], ids=["DS0", "DS1"])
def test_text_conversion_extremes_native(
    text_conversion_db_and_oracles, monkeypatch, disabled
):
    device = os.getenv("TENZZA_TEST_DEVICE") or detect_gpu_device()
    if not device or device == "cpu":
        pytest.skip("Native GPU required")

    monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", str(disabled))
    monkeypatch.setenv("TENZZA_ASSERT_ZERO_UNEXPECTED_HOST_SCALAR", "1")

    data = text_conversion_db_and_oracles
    with tenzza.connect(
        data["db_path"],
        device=device,
        mode="gpu",
        require_native=True,
        read_only=True,
        cpu_threads=2,
    ) as gpu:
        gpu.execute("SET TimeZone='UTC'")
        gpu.execute(f"SET tenzza_disable_specializations={disabled}")

        # 1. Full and filtered flat table parity for every separate query.
        for expr in _SEPARATE_EXPRS:
            actual_full = _assert_native_zero_host(
                gpu, f"SELECT i, {expr} AS v FROM extremes ORDER BY i"
            )
            assert actual_full == data["full_expected"][expr], (expr, disabled)

            actual_filtered = _assert_native_zero_host(
                gpu, f"SELECT i, {expr} AS v FROM extremes WHERE i % 5 <> 4 ORDER BY i"
            )
            assert actual_filtered == data["filtered_expected"][expr], (expr, disabled)

        # 2. Empty active mask returns 0 rows cleanly on native GPU.
        for expr in (
            "TRY(s_bool::BOOLEAN IS NULL)",
            "TRY(s_flt::DOUBLE IS NULL)",
            "TRY(s_ts::TIMESTAMP IS NULL)",
        ):
            assert (
                _assert_native_zero_host(
                    gpu, f"SELECT i, {expr} AS v FROM extremes WHERE 1 = 0 ORDER BY i"
                )
                == []
            ), (expr, disabled)

        # 3. Dictionary-compressed resident VARCHAR store ref with filter mask.
        for expr in (
            "TRY_CAST(s_bool AS BOOLEAN)",
            "TRY_CAST(s_flt AS DOUBLE)",
            "TRY_CAST(s_ts AS TIMESTAMP)",
            "TRY(s_bool::BOOLEAN IS NULL)",
            "TRY(s_flt::DOUBLE IS NULL)",
            "TRY(s_ts::TIMESTAMP IS NULL)",
            "TRY(greatest(s_bool::BOOLEAN, FALSE))",
        ):
            expected_base = [v for _, v in data["full_expected"][expr]]
            rows = _assert_native_zero_host(
                gpu,
                f"SELECT i, {expr} AS v FROM extremes_dict WHERE i % 7 <> 3 ORDER BY i",
            )
            expected_dict = [
                (i, expected_base[i % _ROW_COUNT])
                for i in range(64 * _ROW_COUNT)
                if i % 7 != 3
            ]
            assert rows == expected_dict, (expr, disabled)
